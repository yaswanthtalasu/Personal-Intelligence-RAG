"""Follow-up question rewriting using Google Gemini and recent conversation history."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.memory.chat_history_store import MessageRecord
from src.memory.memory_manager import format_messages

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_REWRITER_MODEL = "gemini-3.5-flash-lite"
DEFAULT_ENABLE_QUERY_REWRITING = True

REWRITE_SYSTEM_PROMPT = (
    "You rewrite conversational follow-up questions into standalone search queries "
    "for document retrieval.\n"
    "Rules:\n"
    "1. Use the conversation history ONLY to resolve pronouns (it, they, this, that, etc.), "
    "ellipses, or implicit references.\n"
    "2. Preserve the user's exact intent and scope.\n"
    "3. Do NOT introduce facts, entities, or assumptions not grounded in the question or history.\n"
    "4. If the question is already self-contained and independent of the conversation history, "
    "return the exact original question unchanged.\n"
    "5. Output ONLY the standalone question text with no quotes, labels, or explanation."
)


def parse_bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable with a clear fallback."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"Environment variable {name} must be a boolean (true/false), got '{raw}'."
    )


def _normalize_history_input(history: str | Sequence[Any] | None) -> str:
    """Convert MessageRecord sequences, dict sequences, or text into a transcript string."""
    if history is None:
        return ""
    if isinstance(history, str):
        return history.strip()
    items = list(history)
    if not items:
        return ""
    if isinstance(items[0], MessageRecord):
        return format_messages(items).strip()

    lines: list[str] = []
    for item in items:
        if isinstance(item, dict):
            role = str(item.get("role", "user")).strip().lower()
            content = str(item.get("content", "")).strip()
        else:
            role = str(getattr(item, "role", "user")).strip().lower()
            content = str(getattr(item, "content", "")).strip()
        if not content:
            continue
        speaker = "User" if role == "user" else "Assistant"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines).strip()


def _clean_rewritten_output(text: str) -> str:
    """Remove accidental surrounding quotes or common label prefixes."""
    cleaned = text.strip()
    for prefix in ("Standalone question:", "Rewritten question:", "Standalone query:"):
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix) :].strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


@dataclass(slots=True)
class RewriteResult:
    """Outcome of a follow-up query rewrite attempt."""

    original_query: str
    rewritten_query: str
    was_rewritten: bool
    reason: str


class QueryRewriter:
    """Rewrites context-dependent follow-up questions into standalone retrieval queries."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        enabled: bool | None = None,
        client: Any | None = None,
    ) -> None:
        self.model_name = (
            model_name
            or os.getenv("GEMINI_REWRITER_MODEL")
            or os.getenv("GEMINI_MODEL", DEFAULT_REWRITER_MODEL)
        )
        self._api_key = api_key
        self.temperature = temperature
        self.enabled = (
            enabled
            if enabled is not None
            else parse_bool_env("ENABLE_QUERY_REWRITING", DEFAULT_ENABLE_QUERY_REWRITING)
        )
        self._client = client

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        resolved_key = (
            self._api_key if self._api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        if not resolved_key:
            return None
        self._client = genai.Client(api_key=resolved_key)
        return self._client

    def rewrite_detailed(
        self,
        query: str,
        history: str | Sequence[Any] | None = None,
    ) -> RewriteResult:
        """Rewrite `query` using `history`, returning detailed metadata and safe fallback."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        if not self.enabled:
            return RewriteResult(
                original_query=cleaned_query,
                rewritten_query=cleaned_query,
                was_rewritten=False,
                reason="disabled",
            )

        history_text = _normalize_history_input(history)
        if not history_text:
            return RewriteResult(
                original_query=cleaned_query,
                rewritten_query=cleaned_query,
                was_rewritten=False,
                reason="no_history",
            )

        try:
            client = self._get_client()
        except Exception as exc:
            logger.warning("Failed to initialize Gemini client for query rewriting: %s", exc)
            return RewriteResult(
                original_query=cleaned_query,
                rewritten_query=cleaned_query,
                was_rewritten=False,
                reason="client_init_failed",
            )

        if client is None:
            logger.warning(
                "GEMINI_API_KEY is missing; skipping query rewriting and using original query."
            )
            return RewriteResult(
                original_query=cleaned_query,
                rewritten_query=cleaned_query,
                was_rewritten=False,
                reason="missing_api_key",
            )

        user_prompt = (
            f"Conversation History:\n{history_text}\n\n"
            f"Follow-up Question: {cleaned_query}\n\n"
            "Standalone Question:"
        )
        config = types.GenerateContentConfig(
            system_instruction=REWRITE_SYSTEM_PROMPT,
            temperature=self.temperature,
        )

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
            candidate = _clean_rewritten_output(getattr(response, "text", None) or "")
        except Exception as exc:
            logger.warning(
                "Query rewriting failed (%s); falling back to original query.", exc
            )
            return RewriteResult(
                original_query=cleaned_query,
                rewritten_query=cleaned_query,
                was_rewritten=False,
                reason="rewrite_error",
            )

        if not candidate:
            logger.warning(
                "Query rewriter returned an empty response; falling back to original query."
            )
            return RewriteResult(
                original_query=cleaned_query,
                rewritten_query=cleaned_query,
                was_rewritten=False,
                reason="empty_response",
            )

        was_rewritten = candidate != cleaned_query
        return RewriteResult(
            original_query=cleaned_query,
            rewritten_query=candidate,
            was_rewritten=was_rewritten,
            reason="rewritten" if was_rewritten else "already_standalone",
        )

    def rewrite(
        self,
        query: str,
        history: str | Sequence[Any] | None = None,
    ) -> str:
        """Rewrite `query` into a standalone question, falling back to the original query."""
        return self.rewrite_detailed(query=query, history=history).rewritten_query
