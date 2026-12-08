"""Shared RAG prompt/citation helpers and local Ollama answer generation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import ollama
from dotenv import load_dotenv

load_dotenv()

DEFAULT_CHAT_MODEL = "qwen2.5:3b-instruct"
DEFAULT_OLLAMA_URL = "http://localhost:11434"

SYSTEM_PROMPT = (
    "You are a helpful personal knowledge assistant. "
    "Answer the user's question using ONLY the provided context snippets. "
    "You MUST include inline citations referencing the bracketed snippet numbers, "
    "such as [1] or [2], for every claim supported by the context. "
    "If the provided context does not contain enough information to answer the question, "
    "clearly state that the indexed documents do not contain enough information."
)

MEMORY_GROUNDING_INSTRUCTION = (
    " Conversation history is provided solely to help interpret follow-up "
    "references and must NEVER be treated as verified document evidence or cited."
)


class GenerationError(RuntimeError):
    """Raised when LLM answer generation fails."""


class RateLimitError(GenerationError):
    """Raised when an LLM API provider rejects a request due to rate/quota limits."""


@dataclass(slots=True)
class RAGResponse:
    """Final answer paired with the source chunks used to generate it."""

    query: str
    answer: str
    sources: list[dict[str, Any]]
    model: str
    conversation_id: str | None = None
    rewritten_query: str | None = None
    execution_metadata: dict[str, Any] | None = None


def _extract_context_fields(item: Any) -> tuple[str, float, dict[str, Any]]:
    """Normalize either a RetrievedChunk-like object or a plain dict."""
    if isinstance(item, dict):
        text = str(item.get("text", "")).strip()
        score = float(item.get("score", 0.0))
        metadata = dict(item.get("metadata") or {})
        return text, score, metadata

    text = str(getattr(item, "text", "")).strip()
    score = float(getattr(item, "score", 0.0))
    metadata = dict(getattr(item, "metadata", {}) or {})
    return text, score, metadata


def _format_source_label(metadata: dict[str, Any]) -> str:
    file_name = str(metadata.get("file_name") or "unknown")
    page_number = metadata.get("page_number")
    if page_number is not None:
        return f"{file_name} (page {page_number})"
    return file_name


def _format_conversation_history(
    conversation_history: str | Sequence[Any] | None,
) -> str:
    """Normalize conversation history into plain transcript text without importing memory."""
    if conversation_history is None:
        return ""
    if isinstance(conversation_history, str):
        return conversation_history.strip()

    lines: list[str] = []
    for item in conversation_history:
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


def build_system_instruction(has_conversation_history: bool = False) -> str:
    """Return the system instruction, adding memory-grounding rules when history is included."""
    if not has_conversation_history:
        return SYSTEM_PROMPT
    return f"{SYSTEM_PROMPT}{MEMORY_GROUNDING_INSTRUCTION}"


def prepare_rag_prompt(
    query: str,
    contexts: Sequence[Any],
    conversation_history: str | Sequence[Any] | None = None,
) -> tuple[str, list[dict[str, Any]], str | None]:
    """Build formatted context prompt and source metadata from retrieved chunks.

    Returns (cleaned_query, sources, user_prompt). When no usable context text
    is present, user_prompt is None so callers can return an empty-context fallback.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Query must be a non-empty string.")

    formatted_blocks: list[str] = []
    sources: list[dict[str, Any]] = []

    for item in contexts:
        text, score, metadata = _extract_context_fields(item)
        if not text:
            continue

        index = len(sources) + 1
        label = _format_source_label(metadata)
        formatted_blocks.append(f"[{index}] Source: {label}\n{text}")
        sources.append(
            {
                "index": index,
                "label": label,
                "score": score,
                "file_name": metadata.get("file_name"),
                "page_number": metadata.get("page_number"),
                "chunk_index": metadata.get("chunk_index"),
                "text": text,
            }
        )

    if not formatted_blocks:
        return cleaned_query, [], None

    context_section = "\n\n".join(formatted_blocks)
    history_text = _format_conversation_history(conversation_history)
    if history_text:
        user_prompt = (
            "Conversation History (for understanding follow-up context ONLY; "
            "NOT verified document evidence and MUST NOT be cited):\n"
            f"{history_text}\n\n"
            f"Context:\n{context_section}\n\n"
            f"Question: {cleaned_query}\n\n"
            "Answer concisely using only the Context above (never cite conversation history) "
            "and cite sources with [1], [2], etc.:"
        )
    else:
        user_prompt = (
            f"Context:\n{context_section}\n\n"
            f"Question: {cleaned_query}\n\n"
            "Answer concisely using only the context above and cite sources with [1], [2], etc.:"
        )
    return cleaned_query, sources, user_prompt


def no_context_response(query: str, model_name: str) -> RAGResponse:
    """Return a consistent fallback RAGResponse when no relevant context exists."""
    return RAGResponse(
        query=query,
        answer=(
            "I could not find relevant information in your indexed documents "
            "to answer that question."
        ),
        sources=[],
        model=model_name,
    )


class LocalOllamaGenerator:
    """Generates grounded responses locally using Ollama's chat API."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        self.model_name = model_name or os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL)
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
        self.temperature = temperature
        self._client = ollama.Client(host=self.base_url)

    def generate(
        self,
        query: str,
        contexts: Sequence[Any],
        conversation_history: str | Sequence[Any] | None = None,
    ) -> RAGResponse:
        """Generate a grounded answer from retrieved contexts."""
        cleaned_query, sources, user_prompt = prepare_rag_prompt(
            query,
            contexts,
            conversation_history=conversation_history,
        )
        if user_prompt is None:
            return no_context_response(cleaned_query, self.model_name)

        system_instruction = build_system_instruction(
            bool(_format_conversation_history(conversation_history))
        )

        try:
            result = self._client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": self.temperature},
            )
            answer_text = str(result["message"]["content"]).strip()
        except Exception as exc:
            raise GenerationError(
                f"Failed to generate answer using Ollama model '{self.model_name}' "
                f"at '{self.base_url}'. Ensure Ollama is running and the model is pulled "
                f"(`ollama pull {self.model_name}`). Original error: {exc}"
            ) from exc

        if not answer_text:
            raise GenerationError(
                f"Ollama model '{self.model_name}' returned an empty response."
            )

        return RAGResponse(
            query=cleaned_query,
            answer=answer_text,
            sources=sources,
            model=self.model_name,
        )
