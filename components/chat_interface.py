"""Main conversational chat interface with streaming, timestamps, copy button, and controls."""

from __future__ import annotations

import streamlit as st

from components.ui_helpers import (
    escape_html,
    format_timestamp,
    render_copy_button,
    render_ollama_setup_banner,
)
from config import DEFAULT_SYSTEM_PROMPT, EXAMPLE_PROMPTS
from database.db import ConversationRecord, MessageRecord
from services.chat_service import ChatService
from services.ollama_service import (
    LocalModelInfo,
    OllamaConnectionError,
    OllamaError,
    OllamaHealth,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
)


def _render_conversation_header(
    chat_service: ChatService,
    conversation: ConversationRecord,
    selected_model: str,
    message_count: int,
) -> None:
    """Render the top conversation toolbar with active model pill and session actions."""
    info_col, actions_col = st.columns([3.6, 2.4], vertical_alignment="center")

    with info_col:
        model_badge = (
            f'<span class="lm-pill lm-pill-model">{escape_html(selected_model)}</span>'
            if selected_model
            else '<span class="lm-pill lm-pill-offline">No model selected</span>'
        )
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                <span class="lm-page-title">{escape_html(conversation.title)}</span>
                {model_badge}
                <span style="font-size:12px; color:#6B7280;">
                    {message_count} message{"s" if message_count != 1 else ""}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with actions_col:
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        with btn_col1:
            with st.popover("Rename", width="stretch"):
                updated_title = st.text_input(
                    "Conversation title",
                    value=conversation.title,
                    key=f"hdr_rename_input_{conversation.id}",
                    max_chars=80,
                )
                if st.button(
                    "Save",
                    key=f"hdr_rename_save_{conversation.id}",
                    type="primary",
                    width="stretch",
                ):
                    try:
                        chat_service.rename_conversation(conversation.id, updated_title)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        with btn_col2:
            with st.popover("Clear", width="stretch"):
                st.caption("Remove all messages from this conversation?")
                if st.button(
                    "Confirm Clear",
                    key=f"hdr_clear_confirm_{conversation.id}",
                    type="primary",
                    width="stretch",
                    disabled=message_count == 0,
                ):
                    chat_service.clear_conversation(conversation.id)
                    st.rerun()

        with btn_col3:
            with st.popover("Delete", width="stretch"):
                st.caption("Permanently delete this conversation?")
                if st.button(
                    "Confirm Delete",
                    key=f"hdr_delete_confirm_{conversation.id}",
                    width="stretch",
                ):
                    chat_service.delete_conversation(conversation.id)
                    remaining = chat_service.list_conversations()
                    if remaining:
                        st.session_state.active_conversation_id = remaining[0].id
                    else:
                        fresh = chat_service.create_conversation(model=selected_model)
                        st.session_state.active_conversation_id = fresh.id
                    st.rerun()

    st.divider()


def _render_welcome_screen(can_chat: bool) -> None:
    """Render minimalist empty-state welcome view with clickable starter prompts."""
    st.markdown(
        """
        <div class="lm-welcome-box">
            <div class="lm-welcome-badge">Local Inference · Powered by Ollama</div>
            <h1 class="lm-welcome-title">Chat with Open-Source LLMs on Your Computer</h1>
            <p class="lm-welcome-desc">
                Select any locally installed model in the sidebar and start a conversation.
                Responses are generated directly on your machine and saved in a local SQLite database.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="text-align:center; font-size:12px; font-weight:600; '
        'text-transform:uppercase; letter-spacing:0.06em; color:#6B7280; '
        'margin-bottom:10px;">Try an example prompt</div>',
        unsafe_allow_html=True,
    )

    row1 = st.columns(2)
    row2 = st.columns(2)
    slots = [row1[0], row1[1], row2[0], row2[1]]

    for idx, example in enumerate(EXAMPLE_PROMPTS[:4]):
        with slots[idx]:
            if st.button(
                f"**{example['title']}**\n\n{example['subtitle']}",
                key=f"starter_prompt_{idx}",
                width="stretch",
                disabled=not can_chat,
            ):
                st.session_state.pending_prompt = example["prompt"]
                st.rerun()


def _render_message_card(msg: MessageRecord) -> None:
    """Render a persisted user or assistant message bubble with timestamp and copy action."""
    timestamp_label = format_timestamp(msg.created_at)

    if msg.role == "user":
        safe_content = escape_html(msg.content).replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="lm-user-card">
                <div class="lm-msg-meta">
                    <span class="lm-msg-author">
                        <span class="lm-avatar lm-avatar-user">U</span>
                        You
                    </span>
                    <span class="lm-msg-time">{escape_html(timestamp_label)}</span>
                </div>
                <div style="font-size:14.5px; line-height:1.6; color:#111827;">{safe_content}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        model_chip = (
            f'<span class="lm-pill lm-pill-model" style="padding:2px 8px; font-size:11px;">'
            f'{escape_html(msg.model)}</span>'
            if msg.model
            else ""
        )
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="lm-msg-meta">
                    <span class="lm-msg-author">
                        <span class="lm-avatar lm-avatar-assistant">AI</span>
                        Assistant {model_chip}
                    </span>
                    <span class="lm-msg-time">{escape_html(timestamp_label)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(msg.content)
            render_copy_button(msg.content, button_id=f"msg_{msg.id}", label="Copy")


def render_chat_interface(
    chat_service: ChatService,
    health: OllamaHealth,
    models: list[LocalModelInfo],
    conversation: ConversationRecord,
) -> None:
    """Render the complete chat screen including streaming response generation."""
    selected_model = st.session_state.get("selected_model", "")
    can_chat = bool(health.server_running and models and selected_model)
    messages = chat_service.get_messages(conversation.id)

    _render_conversation_header(
        chat_service=chat_service,
        conversation=conversation,
        selected_model=selected_model,
        message_count=len(messages),
    )

    if not can_chat:
        render_ollama_setup_banner(
            health=health,
            has_models=bool(models),
            retry_key="chat_retry_ollama",
        )

    # Display conversation history or welcome empty state
    if not messages:
        _render_welcome_screen(can_chat=can_chat)
    else:
        for msg in messages:
            _render_message_card(msg)

    # Consume any prompt triggered by clicking an example card
    queued_prompt = st.session_state.pop("pending_prompt", None)

    # Chat input bar
    typed_prompt = st.chat_input(
        placeholder=(
            f"Message {selected_model} locally..."
            if can_chat
            else "Start Ollama and pull a local model to begin chatting..."
        ),
        disabled=not can_chat,
    )

    user_prompt = queued_prompt if queued_prompt is not None else typed_prompt
    if user_prompt is None:
        return

    # Validate empty / whitespace-only messages
    if not user_prompt.strip():
        st.warning("Please type a non-empty message before sending.")
        return

    if not can_chat:
        st.error("Cannot send message: local Ollama runtime or model is unavailable.")
        return

    try:
        user_record = chat_service.prepare_user_message(
            conversation_id=conversation.id,
            user_text=user_prompt,
            model=selected_model,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return

    # Render the newly submitted user message immediately
    _render_message_card(user_record)

    # Stream the local LLM response live with a loading indicator
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="lm-msg-meta">
                <span class="lm-msg-author">
                    <span class="lm-avatar lm-avatar-assistant">AI</span>
                    Assistant
                    <span class="lm-pill lm-pill-model" style="padding:2px 8px; font-size:11px;">
                        {escape_html(selected_model)}
                    </span>
                </span>
                <span class="lm-msg-time">Generating locally…</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        stream_placeholder = st.empty()
        accumulated = ""

        try:
            with st.spinner(f"Waiting for local model `{selected_model}`…"):
                token_stream = chat_service.stream_assistant_reply(
                    conversation_id=conversation.id,
                    model=selected_model,
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                )
                first_chunk = next(token_stream, None)

            if first_chunk is not None:
                accumulated += first_chunk
                stream_placeholder.markdown(accumulated + " ▍")
                for token in token_stream:
                    accumulated += token
                    stream_placeholder.markdown(accumulated + " ▍")
                stream_placeholder.markdown(accumulated)
            else:
                stream_placeholder.warning(
                    f"Model `{selected_model}` returned an empty response."
                )
        except OllamaConnectionError as exc:
            stream_placeholder.error(f"**Ollama Connection Error:** {exc}")
            return
        except OllamaModelNotFoundError as exc:
            stream_placeholder.error(f"**Model Not Found:** {exc}")
            return
        except OllamaTimeoutError as exc:
            stream_placeholder.error(f"**Generation Timeout:** {exc}")
            return
        except OllamaError as exc:
            stream_placeholder.error(f"**Local Inference Error:** {exc}")
            return
        except Exception as exc:
            stream_placeholder.error(f"**Unexpected Error:** {exc}")
            return

    # Rerun cleanly so sidebar auto-title, message counter, timestamp, and copy button appear
    st.rerun()
