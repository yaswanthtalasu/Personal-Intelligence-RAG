"""Generate grounded answers from retrieved context using a local Ollama LLM."""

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
    "Cite supporting sources inline using their bracketed number, such as [1] or [2]. "
    "If the provided context does not contain enough information to answer, "
    "state clearly that the indexed documents do not contain that information."
)


class GenerationError(RuntimeError):
    """Raised when local LLM generation via Ollama fails."""


@dataclass(slots=True)
class RAGResponse:
    """Final answer paired with the source chunks used to generate it."""

    query: str
    answer: str
    sources: list[dict[str, Any]]
    model: str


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

    def generate(self, query: str, contexts: Sequence[Any]) -> RAGResponse:
        """Generate a grounded answer from retrieved contexts."""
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
            return RAGResponse(
                query=cleaned_query,
                answer=(
                    "I could not find relevant information in your indexed documents "
                    "to answer that question."
                ),
                sources=[],
                model=self.model_name,
            )

        context_section = "\n\n".join(formatted_blocks)
        user_prompt = (
            f"Context:\n{context_section}\n\n"
            f"Question: {cleaned_query}\n\n"
            "Answer concisely and cite sources with [1], [2], etc.:"
        )

        try:
            result = self._client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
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

        return RAGResponse(
            query=cleaned_query,
            answer=answer_text,
            sources=sources,
            model=self.model_name,
        )
