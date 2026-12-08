"""Short-term conversation window and token-budget memory management."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

from src.memory.chat_history_store import ChatHistoryStore, MessageRecord
from src.memory.conversation_manager import ConversationManager

load_dotenv()

DEFAULT_MAX_MESSAGES = 10
DEFAULT_MAX_MEMORY_TOKENS = 1000


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically using a ~4 characters-per-token heuristic."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got '{raw}'.") from exc
    if value < 0:
        raise ValueError(f"Environment variable {name} must be non-negative, got {value}.")
    return value


def format_message(message: MessageRecord) -> str:
    """Format a single MessageRecord for prompt context."""
    speaker = "User" if message.role == "user" else "Assistant"
    return f"{speaker}: {message.content}"


def format_messages(messages: Sequence[MessageRecord]) -> str:
    """Format a sequence of MessageRecords into a readable transcript."""
    if not messages:
        return ""
    return "\n".join(format_message(msg) for msg in messages)


@dataclass(slots=True)
class MemoryContext:
    """Windowed conversation history ready for query rewriting and prompting."""

    conversation_id: str
    messages: list[MessageRecord]
    formatted_history: str
    estimated_tokens: int
    truncated: bool = False


class MemoryManager:
    """Maintains a bounded short-term window of recent conversation messages."""

    def __init__(
        self,
        conversation_manager: ConversationManager | None = None,
        store: ChatHistoryStore | None = None,
        db_path: str | Path | None = None,
        max_messages: int | None = None,
        max_tokens: int | None = None,
        max_chars: int | None = None,
    ) -> None:
        self._owns_manager = conversation_manager is None
        self.conversation_manager = conversation_manager or ConversationManager(
            store=store,
            db_path=db_path,
        )

        self.max_messages = (
            max_messages
            if max_messages is not None
            else _parse_positive_int_env("MEMORY_MAX_MESSAGES", DEFAULT_MAX_MESSAGES)
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else _parse_positive_int_env("MEMORY_MAX_TOKENS", DEFAULT_MAX_MEMORY_TOKENS)
        )
        if max_chars is not None:
            self.max_chars: int | None = max_chars
        else:
            env_chars = os.getenv("MEMORY_MAX_CHARS")
            self.max_chars = (
                _parse_positive_int_env("MEMORY_MAX_CHARS", 0)
                if env_chars is not None and env_chars.strip()
                else None
            )

        if self.max_messages < 0:
            raise ValueError("max_messages must be non-negative.")
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative.")
        if self.max_chars is not None and self.max_chars < 0:
            raise ValueError("max_chars must be non-negative.")

    def __enter__(self) -> MemoryManager:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying ConversationManager if owned by this MemoryManager."""
        if self._owns_manager:
            self.conversation_manager.close()

    def get_recent_messages(
        self,
        conversation_id: str,
        current_query: str | None = None,
        max_messages: int | None = None,
        max_tokens: int | None = None,
        max_chars: int | None = None,
    ) -> list[MessageRecord]:
        """Return recent messages within message-window and token/char budgets.

        Excludes a trailing unanswered user message that matches `current_query`
        so the current question is never duplicated inside prior history.
        """
        return self.build_context(
            conversation_id=conversation_id,
            current_query=current_query,
            max_messages=max_messages,
            max_tokens=max_tokens,
            max_chars=max_chars,
        ).messages

    def build_context(
        self,
        conversation_id: str,
        current_query: str | None = None,
        max_messages: int | None = None,
        max_tokens: int | None = None,
        max_chars: int | None = None,
    ) -> MemoryContext:
        """Build a bounded MemoryContext for the given conversation."""
        effective_max_messages = self.max_messages if max_messages is None else max_messages
        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        effective_max_chars = self.max_chars if max_chars is None else max_chars

        if effective_max_messages < 0 or effective_max_tokens < 0:
            raise ValueError("max_messages and max_tokens must be non-negative.")
        if effective_max_chars is not None and effective_max_chars < 0:
            raise ValueError("max_chars must be non-negative.")

        if (
            effective_max_messages == 0
            or effective_max_tokens == 0
            or effective_max_chars == 0
        ):
            # Still verify the conversation exists for consistent session isolation.
            self.conversation_manager.resume_conversation(conversation_id)
            return MemoryContext(
                conversation_id=conversation_id,
                messages=[],
                formatted_history="",
                estimated_tokens=0,
                truncated=False,
            )

        # Fetch one extra message in case the trailing unanswered question is already saved.
        raw_history = self.conversation_manager.load_history(
            conversation_id=conversation_id,
            limit=effective_max_messages + 1,
        )

        cleaned_query = current_query.strip() if current_query else ""
        if (
            cleaned_query
            and raw_history
            and raw_history[-1].role == "user"
            and raw_history[-1].content.strip() == cleaned_query
        ):
            raw_history = raw_history[:-1]

        truncated = False
        if len(raw_history) > effective_max_messages:
            raw_history = raw_history[-effective_max_messages:]
            truncated = True

        selected_reversed: list[MessageRecord] = []
        running_tokens = 0
        running_chars = 0

        for msg in reversed(raw_history):
            formatted = format_message(msg)
            msg_tokens = estimate_tokens(formatted)
            msg_chars = len(formatted) + (1 if selected_reversed else 0)

            exceeds_tokens = running_tokens + msg_tokens > effective_max_tokens
            exceeds_chars = (
                effective_max_chars is not None
                and running_chars + msg_chars > effective_max_chars
            )

            if exceeds_tokens or exceeds_chars:
                truncated = True
                break

            selected_reversed.append(msg)
            running_tokens += msg_tokens
            running_chars += msg_chars

        selected = list(reversed(selected_reversed))
        formatted_history = format_messages(selected)
        return MemoryContext(
            conversation_id=conversation_id,
            messages=selected,
            formatted_history=formatted_history,
            estimated_tokens=estimate_tokens(formatted_history),
            truncated=truncated,
        )
