"""Unit tests for ChatService validation, auto-titling, context building, and streaming."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from database.db import ChatDatabase
from services.chat_service import ChatService, derive_conversation_title
from services.ollama_service import OllamaConnectionError


def test_derive_conversation_title_trims_and_collapses_whitespace():
    assert derive_conversation_title("   Explain   local   LLMs  ") == "Explain local LLMs"
    long_text = "A" * 100
    titled = derive_conversation_title(long_text, max_length=20)
    assert len(titled) == 20
    assert titled.endswith("…")


def test_prepare_user_message_validates_empty_input_and_auto_titles(tmp_path):
    db = ChatDatabase(tmp_path / "chat.db")
    ollama = MagicMock()
    service = ChatService(db=db, ollama=ollama)

    conv = service.create_conversation(model="llama3.2:1b")
    with pytest.raises(ValueError):
        service.prepare_user_message(conv.id, "    ", "llama3.2:1b")

    msg = service.prepare_user_message(conv.id, "How does Ollama work?", "llama3.2:1b")
    assert msg.content == "How does Ollama work?"
    updated = service.get_conversation(conv.id)
    assert updated.title == "How does Ollama work?"


def test_stream_assistant_reply_persists_response_and_preserves_context(tmp_path):
    db = ChatDatabase(tmp_path / "chat.db")
    ollama = MagicMock()
    ollama.stream_chat.return_value = iter(["Ollama ", "runs ", "locally."])

    service = ChatService(db=db, ollama=ollama)
    conv = service.create_conversation(model="llama3.2:1b")
    service.prepare_user_message(conv.id, "First question", "llama3.2:1b")

    streamed = "".join(service.stream_assistant_reply(conv.id, "llama3.2:1b"))
    assert streamed == "Ollama runs locally."

    # Send a follow-up and verify full conversation history is sent as context
    ollama.stream_chat.return_value = iter(["Context received."])
    service.prepare_user_message(conv.id, "Follow-up question", "llama3.2:1b")
    list(service.stream_assistant_reply(conv.id, "llama3.2:1b"))

    last_context = ollama.stream_chat.call_args.kwargs["messages"]
    assert last_context == [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "Ollama runs locally."},
        {"role": "user", "content": "Follow-up question"},
    ]


def test_stream_failure_does_not_save_empty_assistant_message(tmp_path):
    db = ChatDatabase(tmp_path / "chat.db")
    ollama = MagicMock()
    ollama.stream_chat.side_effect = OllamaConnectionError("Offline")

    service = ChatService(db=db, ollama=ollama)
    conv = service.create_conversation(model="llama3.2:1b")
    service.prepare_user_message(conv.id, "Hello?", "llama3.2:1b")

    with pytest.raises(OllamaConnectionError):
        list(service.stream_assistant_reply(conv.id, "llama3.2:1b"))

    messages = service.get_messages(conv.id)
    assert len(messages) == 1
    assert messages[0].role == "user"
