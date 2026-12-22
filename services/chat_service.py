"""High-level chat orchestration combining SQLite persistence and local Ollama inference."""

from __future__ import annotations

import re
from typing import Iterator, Optional

from config import (
    DEFAULT_CONVERSATION_TITLE,
    DEFAULT_SYSTEM_PROMPT,
    MAX_CONTEXT_MESSAGES,
    MAX_TITLE_LENGTH,
)
from database.db import ChatDatabase, ConversationRecord, MessageRecord
from services.ollama_service import OllamaService


def derive_conversation_title(user_message: str, max_length: int = MAX_TITLE_LENGTH) -> str:
    """Create a readable short title from the first user prompt."""
    collapsed = re.sub(r"\s+", " ", (user_message or "").strip())
    if not collapsed:
        return DEFAULT_CONVERSATION_TITLE
    if len(collapsed) <= max_length:
        return collapsed
    return collapsed[: max_length - 1].rstrip() + "…"


class ChatService:
    """Coordinates conversation sessions, message validation, context history, and streaming."""

    def __init__(self, db: ChatDatabase, ollama: OllamaService) -> None:
        self.db = db
        self.ollama = ollama

    def create_conversation(
        self,
        model: str = "",
        title: str = DEFAULT_CONVERSATION_TITLE,
    ) -> ConversationRecord:
        return self.db.create_conversation(title=title, model=model)

    def list_conversations(self) -> list[ConversationRecord]:
        return self.db.list_conversations()

    def get_conversation(self, conversation_id: str) -> Optional[ConversationRecord]:
        return self.db.get_conversation(conversation_id)

    def rename_conversation(self, conversation_id: str, new_title: str) -> bool:
        return self.db.rename_conversation(conversation_id, new_title)

    def update_conversation_model(self, conversation_id: str, model: str) -> bool:
        return self.db.update_conversation_model(conversation_id, model)

    def delete_conversation(self, conversation_id: str) -> bool:
        return self.db.delete_conversation(conversation_id)

    def clear_conversation(self, conversation_id: str) -> int:
        return self.db.clear_conversation_messages(conversation_id)

    def get_messages(self, conversation_id: str) -> list[MessageRecord]:
        return self.db.get_messages(conversation_id)

    def build_context_messages(
        self,
        conversation_id: str,
        max_messages: int = MAX_CONTEXT_MESSAGES,
    ) -> list[dict[str, str]]:
        """Build ordered role/content context messages for Ollama `/api/chat`."""
        stored = self.db.get_messages(conversation_id)
        if max_messages > 0 and len(stored) > max_messages:
            stored = stored[-max_messages:]
        return [{"role": msg.role, "content": msg.content} for msg in stored]

    def prepare_user_message(
        self,
        conversation_id: str,
        user_text: str,
        model: str,
    ) -> MessageRecord:
        """Validate and persist a user message, auto-naming new conversations."""
        clean_text = (user_text or "").strip()
        if not clean_text:
            raise ValueError("Please enter a message before sending.")

        conversation = self.db.get_conversation(conversation_id)
        if conversation is None:
            raise ValueError("Selected conversation no longer exists.")

        existing_messages = self.db.get_messages(conversation_id)
        user_record = self.db.add_message(
            conversation_id=conversation_id,
            role="user",
            content=clean_text,
            model=model,
        )

        # Auto-title the conversation on its very first message if still untitled
        if not existing_messages and conversation.title == DEFAULT_CONVERSATION_TITLE:
            self.db.rename_conversation(
                conversation_id,
                derive_conversation_title(clean_text),
            )

        return user_record

    def stream_assistant_reply(
        self,
        conversation_id: str,
        model: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> Iterator[str]:
        """
        Stream the local LLM response for the current conversation history and persist it.

        If Ollama fails before producing content, the error propagates to the UI without
        storing an empty assistant message.
        """
        context = self.build_context_messages(conversation_id)
        chunks: list[str] = []

        for token in self.ollama.stream_chat(
            model=model,
            messages=context,
            system_prompt=system_prompt,
        ):
            chunks.append(token)
            yield token

        full_reply = "".join(chunks).strip()
        if full_reply:
            self.db.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=full_reply,
                model=model,
            )
