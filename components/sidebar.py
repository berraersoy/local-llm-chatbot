"""Sidebar component: brand header, live Ollama status, navigation, model picker, and history."""

from __future__ import annotations

import streamlit as st

from components.ui_helpers import escape_html
from config import APP_NAME, APP_SUBTITLE
from database.db import ConversationRecord
from services.chat_service import ChatService
from services.ollama_service import LocalModelInfo, OllamaHealth

NAV_CHAT = "Chat"
NAV_COMPARE = "Model Comparison"
NAV_SYSTEM = "System Status"
NAV_OPTIONS = [NAV_CHAT, NAV_COMPARE, NAV_SYSTEM]


def _on_new_chat_click(chat_service: ChatService) -> None:
    """Callback that creates a new chat and switches navigation cleanly to Chat."""
    active_model = st.session_state.get("selected_model", "")
    created = chat_service.create_conversation(model=active_model)
    st.session_state.active_conversation_id = created.id
    st.session_state.active_page = NAV_CHAT
    st.session_state.pending_prompt = None


def _on_select_conversation(
    conversation_id: str,
    conversation_model: str,
    available_model_names: list[str],
) -> None:
    """Callback that activates a stored conversation and switches navigation to Chat."""
    st.session_state.active_conversation_id = conversation_id
    st.session_state.active_page = NAV_CHAT
    if conversation_model and conversation_model in available_model_names:
        st.session_state.selected_model = conversation_model


def render_sidebar(
    chat_service: ChatService,
    health: OllamaHealth,
    models: list[LocalModelInfo],
    conversations: list[ConversationRecord],
) -> None:
    """Render the application sidebar and update navigation / conversation session state."""
    model_names = [m.name for m in models]

    with st.sidebar:
        # Brand header
        st.markdown(
            f"""
            <div class="lm-brand">
                <div class="lm-brand-icon">LM</div>
                <div>
                    <div class="lm-brand-title">{escape_html(APP_NAME)}</div>
                    <div class="lm-brand-sub">{escape_html(APP_SUBTITLE)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Compact live Ollama status badge + refresh button
        status_col, refresh_col = st.columns([4, 1])
        with status_col:
            if health.server_running and models:
                st.markdown(
                    f'<span class="lm-pill lm-pill-online">'
                    f'<span class="lm-pill-dot"></span>'
                    f'Ollama Online · {len(models)} model{"s" if len(models) != 1 else ""}'
                    f'</span>',
                    unsafe_allow_html=True,
                )
            elif health.server_running:
                st.markdown(
                    '<span class="lm-pill lm-pill-warn">'
                    '<span class="lm-pill-dot"></span>Ollama Online · 0 models</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="lm-pill lm-pill-offline">'
                    '<span class="lm-pill-dot"></span>Ollama Offline</span>',
                    unsafe_allow_html=True,
                )
        with refresh_col:
            if st.button("↻", key="sidebar_refresh_btn", help="Refresh Ollama status and models"):
                st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # Primary New Chat button
        st.button(
            "＋ New Chat",
            key="sidebar_new_chat",
            type="primary",
            width="stretch",
            on_click=_on_new_chat_click,
            args=(chat_service,),
        )

        # Navigation (bound directly to active_page so callbacks always stay in sync)
        st.markdown('<div class="lm-sidebar-label">Workspace</div>', unsafe_allow_html=True)
        if st.session_state.get("active_page") not in NAV_OPTIONS:
            st.session_state.active_page = NAV_CHAT

        st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            label_visibility="collapsed",
            key="active_page",
        )

        # Local model selector
        st.markdown('<div class="lm-sidebar-label">Local Model</div>', unsafe_allow_html=True)
        if models:
            current_model = st.session_state.get("selected_model", "")
            if current_model not in model_names:
                current_model = model_names[0]
                st.session_state.selected_model = current_model

            chosen_model = st.selectbox(
                "Select local model",
                options=model_names,
                index=model_names.index(current_model),
                label_visibility="collapsed",
                key="sidebar_model_select",
            )
            if chosen_model != st.session_state.get("selected_model"):
                st.session_state.selected_model = chosen_model
                active_id = st.session_state.get("active_conversation_id")
                if active_id:
                    chat_service.update_conversation_model(active_id, chosen_model)

            model_info = next((m for m in models if m.name == chosen_model), None)
            if model_info:
                st.caption(
                    f"{model_info.parameter_size} · {model_info.quantization_level} · "
                    f"{model_info.size_gb:.2f} GiB on disk"
                )
        else:
            st.session_state.selected_model = ""
            st.caption("No local models detected. Open System Status for setup steps.")

        st.divider()

        # Conversation history list
        st.markdown(
            f'<div class="lm-sidebar-label">Conversations ({len(conversations)})</div>',
            unsafe_allow_html=True,
        )

        if not conversations:
            st.caption("No conversations yet. Click **New Chat** to begin.")
        else:
            active_id = st.session_state.get("active_conversation_id")
            for conv in conversations:
                is_active = conv.id == active_id
                row_col, action_col = st.columns([5, 1.3], vertical_alignment="center")

                display_title = (
                    conv.title if len(conv.title) <= 28 else conv.title[:27].rstrip() + "…"
                )
                prefix = "● " if is_active else ""

                with row_col:
                    st.button(
                        f"{prefix}{display_title}",
                        key=f"select_conv_{conv.id}",
                        type="secondary" if is_active else "tertiary",
                        width="stretch",
                        help=f"{conv.title} ({conv.message_count} messages)",
                        on_click=_on_select_conversation,
                        args=(conv.id, conv.model, model_names),
                    )

                with action_col:
                    with st.popover("⋯", width="stretch"):
                        st.caption("Manage conversation")
                        new_name = st.text_input(
                            "Rename",
                            value=conv.title,
                            key=f"sb_rename_input_{conv.id}",
                            max_chars=80,
                        )
                        if st.button(
                            "Save Name",
                            key=f"sb_rename_save_{conv.id}",
                            width="stretch",
                        ):
                            try:
                                chat_service.rename_conversation(conv.id, new_name)
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

                        if st.button(
                            "Delete Chat",
                            key=f"sb_delete_{conv.id}",
                            width="stretch",
                        ):
                            chat_service.delete_conversation(conv.id)
                            if st.session_state.get("active_conversation_id") == conv.id:
                                remaining = chat_service.list_conversations()
                                if remaining:
                                    st.session_state.active_conversation_id = remaining[0].id
                                else:
                                    fresh = chat_service.create_conversation(
                                        model=st.session_state.get("selected_model", "")
                                    )
                                    st.session_state.active_conversation_id = fresh.id
                            st.rerun()
