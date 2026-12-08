"""Answer generation using Google Gemini (primary) or local Ollama (fallback)."""

from __future__ import annotations

import os
from typing import Protocol, Sequence

from dotenv import load_dotenv

from src.generation.gemini_generator import DEFAULT_GEMINI_MODEL, GeminiGenerator
from src.generation.generator import (
    DEFAULT_CHAT_MODEL,
    SYSTEM_PROMPT,
    GenerationError,
    LocalOllamaGenerator,
    RAGResponse,
    RateLimitError,
)

load_dotenv()

DEFAULT_GENERATION_PROVIDER = "gemini"
SUPPORTED_PROVIDERS = ("gemini", "ollama")


class AnswerGenerator(Protocol):
    """Common interface implemented by GeminiGenerator and LocalOllamaGenerator."""

    model_name: str

    def generate(
        self,
        query: str,
        contexts: Sequence[object],
        conversation_history: str | Sequence[object] | None = None,
    ) -> RAGResponse: ...


def create_generator(
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float = 0.2,
) -> AnswerGenerator:
    """Instantiate the configured generation provider ('gemini' or 'ollama')."""
    selected = (
        provider or os.getenv("GENERATION_PROVIDER", DEFAULT_GENERATION_PROVIDER)
    ).strip().lower()

    providers = {
        "gemini": lambda: GeminiGenerator(model_name=model_name, temperature=temperature),
        "ollama": lambda: LocalOllamaGenerator(model_name=model_name, temperature=temperature),
    }

    builder = providers.get(selected)
    if builder is None:
        raise ValueError(
            f"Unsupported generation provider '{selected}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    return builder()


__all__ = [
    "AnswerGenerator",
    "DEFAULT_CHAT_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_GENERATION_PROVIDER",
    "GeminiGenerator",
    "GenerationError",
    "LocalOllamaGenerator",
    "RAGResponse",
    "RateLimitError",
    "SUPPORTED_PROVIDERS",
    "SYSTEM_PROMPT",
    "create_generator",
]
