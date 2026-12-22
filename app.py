"""Main Streamlit entry point for LocalMind — Local Open-Source LLM Chatbot."""

from __future__ import annotations

import streamlit as st

from components.chat_interface import render_chat_interface
from components.model_comparison import render_model_comparison
from components.sidebar import NAV_CHAT, NAV_COMPARE, NAV_SYSTEM, render_sidebar
from components.system_status import render_system_status
from components.ui_helpers import load_custom_css
from config import APP_NAME, APP_SUBTITLE, DB_PATH, OLLAMA_BASE_URL
from database.db import ChatDatabase
from services.chat_service import ChatService
from services.comparison_service import ComparisonService
from services.ollama_service import LocalModelInfo, OllamaError, OllamaService

st.set_page_config(
    page_title=f"{APP_NAME} · {APP_SUBTITLE}",
    page_icon="🟣",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_services() -> tuple[ChatDatabase, OllamaService, ChatService, ComparisonService]:
    """Initialize backend services once per Streamlit server process."""
    db = ChatDatabase(DB_PATH)
    ollama = OllamaService(base_url=OLLAMA_BASE_URL)
    chat_service = ChatService(db=db, ollama=ollama)
    comparison_service = ComparisonService(ollama=ollama, db=db)
    return db, ollama, chat_service, comparison_service


def _ensure_session_state(
    chat_service: ChatService,
    models: list[LocalModelInfo],
) -> None:
    """Initialize required Streamlit session state keys safely."""
    if "active_page" not in st.session_state:
        st.session_state.active_page = NAV_CHAT

    if "selected_model" not in st.session_state:
        st.session_state.selected_model = models[0].name if models else ""
    elif models and st.session_state.selected_model not in [m.name for m in models]:
        st.session_state.selected_model = models[0].name
    elif not models:
        st.session_state.selected_model = ""

    conversations = chat_service.list_conversations()
    active_id = st.session_state.get("active_conversation_id")

    if not conversations:
        created = chat_service.create_conversation(
            model=st.session_state.selected_model
        )
        st.session_state.active_conversation_id = created.id
    elif not active_id or not any(c.id == active_id for c in conversations):
        st.session_state.active_conversation_id = conversations[0].id


def main() -> None:
    load_custom_css()
    db, ollama, chat_service, comparison_service = get_services()

    health = ollama.check_health()
    models: list[LocalModelInfo] = []
    if health.server_running:
        try:
            models = ollama.list_models()
        except OllamaError:
            models = []

    _ensure_session_state(chat_service=chat_service, models=models)
    conversations = chat_service.list_conversations()

    render_sidebar(
        chat_service=chat_service,
        health=health,
        models=models,
        conversations=conversations,
    )

    active_page = st.session_state.get("active_page", NAV_CHAT)

    if active_page == NAV_COMPARE:
        render_model_comparison(
            comparison_service=comparison_service,
            health=health,
            models=models,
        )
    elif active_page == NAV_SYSTEM:
        render_system_status(
            ollama=ollama,
            db=db,
            selected_model=st.session_state.get("selected_model", ""),
        )
    else:
        active_id = st.session_state.get("active_conversation_id")
        active_conv = chat_service.get_conversation(active_id) if active_id else None
        if active_conv is None:
            active_conv = chat_service.create_conversation(
                model=st.session_state.get("selected_model", "")
            )
            st.session_state.active_conversation_id = active_conv.id

        render_chat_interface(
            chat_service=chat_service,
            health=health,
            models=models,
            conversation=active_conv,
        )


if __name__ == "__main__":
    main()
