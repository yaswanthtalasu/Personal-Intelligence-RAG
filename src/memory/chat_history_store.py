"""Persistent SQLite storage for conversations and chat messages."""

from __future__ import annotations

import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_CONVERSATION_DB_PATH = "./data/conversations.db"
VALID_ROLES = ("user", "assistant")


class ConversationMemoryError(RuntimeError):
    """Base error raised by conversation memory storage or management."""


class ConversationNotFoundError(ConversationMemoryError):
    """Raised when a requested conversation ID does not exist."""


@dataclass(slots=True)
class ConversationRecord:
    """Metadata describing a stored conversation session."""

    id: str
    title: str | None
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass(slots=True)
class MessageRecord:
    """A single persisted user or assistant message in a conversation."""

    id: int
    conversation_id: str
    role: str
    content: str
    created_at: str


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string with microsecond precision."""
    return datetime.now(timezone.utc).isoformat()


def resolve_db_path(db_path: str | Path | None = None) -> str:
    """Resolve the SQLite database path from argument, env, or default."""
    if db_path is not None:
        raw = str(db_path).strip()
    else:
        raw = os.getenv("CONVERSATION_DB_PATH", DEFAULT_CONVERSATION_DB_PATH).strip()
    return raw or DEFAULT_CONVERSATION_DB_PATH


class ChatHistoryStore:
    """Manages persistent SQLite storage for conversations and messages."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_db_path(db_path)
        if self.db_path != ":memory:" and not self.db_path.startswith("file:"):
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn: sqlite3.Connection | None = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._initialize_schema()

    def __enter__(self) -> ChatHistoryStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise ConversationMemoryError("ChatHistoryStore connection is closed.")
        return self._conn

    def close(self) -> None:
        """Close the SQLite database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _initialize_schema(self) -> None:
        with self.connection:
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                );
                """
            )
            self.connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                ON messages(conversation_id, id);
                """
            )

    @staticmethod
    def generate_conversation_id() -> str:
        """Generate a unique conversation/session identifier."""
        return str(uuid.uuid4())

    def create_conversation(
        self,
        conversation_id: str | None = None,
        title: str | None = None,
    ) -> ConversationRecord:
        """Create and persist a new conversation session."""
        if conversation_id is not None:
            conv_id = conversation_id.strip()
            if not conv_id:
                raise ValueError("conversation_id must be a non-empty string.")
        else:
            conv_id = self.generate_conversation_id()

        clean_title = title.strip() if isinstance(title, str) and title.strip() else None
        now = _utc_now_iso()

        try:
            with self.connection:
                self.connection.execute(
                    """
                    INSERT INTO conversations (id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (conv_id, clean_title, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Conversation '{conv_id}' already exists.") from exc

        return ConversationRecord(
            id=conv_id,
            title=clean_title,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """Return conversation metadata and message count, or None if not found."""
        conv_id = conversation_id.strip()
        if not conv_id:
            return None

        row = self.connection.execute(
            """
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(m.id) AS message_count
            FROM conversations AS c
            LEFT JOIN messages AS m ON m.conversation_id = c.id
            WHERE c.id = ?
            GROUP BY c.id;
            """,
            (conv_id,),
        ).fetchone()

        if row is None:
            return None

        return ConversationRecord(
            id=str(row["id"]),
            title=row["title"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            message_count=int(row["message_count"]),
        )

    def conversation_exists(self, conversation_id: str) -> bool:
        """Return True if a conversation with the given ID exists."""
        conv_id = conversation_id.strip()
        if not conv_id:
            return False
        row = self.connection.execute(
            "SELECT 1 FROM conversations WHERE id = ? LIMIT 1;",
            (conv_id,),
        ).fetchone()
        return row is not None

    def list_conversations(self, limit: int | None = None) -> list[ConversationRecord]:
        """List stored conversations ordered from most recently updated to oldest."""
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer.")

        base_sql = """
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(m.id) AS message_count
            FROM conversations AS c
            LEFT JOIN messages AS m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.created_at DESC, c.rowid DESC
        """
        if limit is not None:
            rows = self.connection.execute(f"{base_sql} LIMIT ?;", (limit,)).fetchall()
        else:
            rows = self.connection.execute(f"{base_sql};").fetchall()

        return [
            ConversationRecord(
                id=str(row["id"]),
                title=row["title"],
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
                message_count=int(row["message_count"]),
            )
            for row in rows
        ]

    def update_conversation_title(self, conversation_id: str, title: str | None) -> bool:
        """Update the title of an existing conversation."""
        conv_id = conversation_id.strip()
        if not conv_id:
            return False
        clean_title = title.strip() if isinstance(title, str) and title.strip() else None
        now = _utc_now_iso()
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?;
                """,
                (clean_title, now, conv_id),
            )
        return cursor.rowcount > 0

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and all its messages. Returns True if it existed."""
        conv_id = conversation_id.strip()
        if not conv_id:
            return False

        with self.connection:
            cursor = self.connection.execute(
                "DELETE FROM conversations WHERE id = ?;",
                (conv_id,),
            )
        return cursor.rowcount > 0

    def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        created_at: str | None = None,
    ) -> MessageRecord:
        """Persist a message in an existing conversation and bump updated_at."""
        conv_id = conversation_id.strip()
        if not conv_id:
            raise ValueError("conversation_id must be a non-empty string.")

        normalized_role = role.strip().lower()
        if normalized_role not in VALID_ROLES:
            raise ValueError(
                f"Invalid message role '{role}'. Must be one of: {', '.join(VALID_ROLES)}."
            )

        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Message content must be a non-empty string.")

        if not self.conversation_exists(conv_id):
            raise ConversationNotFoundError(f"Conversation '{conv_id}' does not exist.")

        timestamp = created_at or _utc_now_iso()
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT INTO messages (conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (conv_id, normalized_role, cleaned_content, timestamp),
            )
            self.connection.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE id = ?;
                """,
                (timestamp, conv_id),
            )
            message_id = int(cursor.lastrowid)

        return MessageRecord(
            id=message_id,
            conversation_id=conv_id,
            role=normalized_role,
            content=cleaned_content,
            created_at=timestamp,
        )

    def get_messages(
        self,
        conversation_id: str,
        limit: int | None = None,
    ) -> list[MessageRecord]:
        """Load messages for a conversation in chronological order.

        When `limit` is specified, returns the most recent `limit` messages
        while preserving oldest-to-newest chronological order.
        """
        conv_id = conversation_id.strip()
        if not conv_id:
            return []
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative.")
            if limit == 0:
                return []
            rows = self.connection.execute(
                """
                SELECT id, conversation_id, role, content, created_at
                FROM (
                    SELECT id, conversation_id, role, content, created_at
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC;
                """,
                (conv_id, limit),
            ).fetchall()
        else:
            rows = self.connection.execute(
                """
                SELECT id, conversation_id, role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC;
                """,
                (conv_id,),
            ).fetchall()

        return [
            MessageRecord(
                id=int(row["id"]),
                conversation_id=str(row["conversation_id"]),
                role=str(row["role"]),
                content=str(row["content"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]
