"""High-level conversation lifecycle and session management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.memory.chat_history_store import (
    ChatHistoryStore,
    ConversationNotFoundError,
    ConversationRecord,
    MessageRecord,
)

DEFAULT_TITLE_MAX_CHARS = 60


def _derive_title(text: str, max_chars: int = DEFAULT_TITLE_MAX_CHARS) -> str:
    """Create a readable single-line title from the first user message."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


class ConversationManager:
    """Coordinates conversation creation, resumption, listing, deletion, and persistence."""

    def __init__(
        self,
        store: ChatHistoryStore | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self._owns_store = store is None
        self.store = store or ChatHistoryStore(db_path=db_path)

    def __enter__(self) -> ConversationManager:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying ChatHistoryStore if owned by this manager."""
        if self._owns_store:
            self.store.close()

    def create_conversation(
        self,
        conversation_id: str | None = None,
        title: str | None = None,
    ) -> ConversationRecord:
        """Create a new persisted conversation session."""
        return self.store.create_conversation(conversation_id=conversation_id, title=title)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """Fetch conversation metadata by ID, or None if not found."""
        return self.store.get_conversation(conversation_id)

    def resume_conversation(self, conversation_id: str) -> ConversationRecord:
        """Load an existing conversation session or raise ConversationNotFoundError."""
        record = self.store.get_conversation(conversation_id)
        if record is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' was not found."
            )
        return record

    def get_or_create_conversation(
        self,
        conversation_id: str | None = None,
        title: str | None = None,
    ) -> ConversationRecord:
        """Resume an existing conversation or create a new one if absent."""
        if conversation_id is not None:
            existing = self.store.get_conversation(conversation_id)
            if existing is not None:
                return existing
        return self.store.create_conversation(conversation_id=conversation_id, title=title)

    def list_conversations(self, limit: int | None = None) -> list[ConversationRecord]:
        """Return stored conversations ordered by most recently updated."""
        return self.store.list_conversations(limit=limit)

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and all its messages."""
        return self.store.delete_conversation(conversation_id)

    def add_user_message(self, conversation_id: str, content: str) -> MessageRecord:
        """Save a user message to the specified conversation."""
        conv = self.resume_conversation(conversation_id)
        record = self.store.save_message(
            conversation_id=conversation_id,
            role="user",
            content=content,
        )
        if not conv.title:
            self.store.update_conversation_title(conversation_id, _derive_title(content))
        return record

    def add_assistant_message(self, conversation_id: str, content: str) -> MessageRecord:
        """Save an assistant response to the specified conversation."""
        self.resume_conversation(conversation_id)
        return self.store.save_message(
            conversation_id=conversation_id,
            role="assistant",
            content=content,
        )

    def save_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
    ) -> tuple[MessageRecord, MessageRecord]:
        """Persist a completed (user, assistant) exchange for a conversation."""
        user_record = self.add_user_message(conversation_id, user_message)
        assistant_record = self.add_assistant_message(conversation_id, assistant_message)
        return user_record, assistant_record

    def load_history(
        self,
        conversation_id: str,
        limit: int | None = None,
    ) -> list[MessageRecord]:
        """Load chronological message history for an existing conversation."""
        self.resume_conversation(conversation_id)
        return self.store.get_messages(conversation_id=conversation_id, limit=limit)
