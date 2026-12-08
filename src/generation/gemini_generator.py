"""Generate grounded answers from retrieved context using Google Gemini API."""

from __future__ import annotations

import os
from typing import Any, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from src.generation.generator import (
    SYSTEM_PROMPT,
    GenerationError,
    RAGResponse,
    RateLimitError,
    _format_conversation_history,
    build_system_instruction,
    no_context_response,
    prepare_rag_prompt,
)

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class GeminiGenerator:
    """Generates grounded answers using the official Google Gen AI SDK."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
        client: Any | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.temperature = temperature

        if client is not None:
            self._client = client
            return

        resolved_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise GenerationError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your .env file "
                "or pass --provider ollama to use the local fallback model."
            )

        self._client = genai.Client(api_key=resolved_key)

    def generate(
        self,
        query: str,
        contexts: Sequence[Any],
        conversation_history: str | Sequence[Any] | None = None,
    ) -> RAGResponse:
        """Send retrieved text context, optional chat history, and question to Gemini."""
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
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.temperature,
        )

        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
        except errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            status_text = str(getattr(exc, "status", "") or "").upper()
            message_lower = str(exc).lower()
            if (
                status_code == 429
                or "RESOURCE_EXHAUSTED" in status_text
                or "rate limit" in message_lower
                or "quota" in message_lower
            ):
                raise RateLimitError(
                    f"Gemini API rate limit or quota exceeded for model '{self.model_name}'. "
                    "Wait and retry, or switch to `--provider ollama`."
                ) from exc
            raise GenerationError(
                f"Gemini API error (code={status_code}) for model '{self.model_name}': {exc}"
            ) from exc
        except Exception as exc:
            raise GenerationError(
                f"Failed to generate answer using Gemini model '{self.model_name}': {exc}"
            ) from exc

        answer_text = (getattr(response, "text", None) or "").strip()
        if not answer_text:
            raise GenerationError(
                f"Gemini model '{self.model_name}' returned an empty response."
            )

        return RAGResponse(
            query=cleaned_query,
            answer=answer_text,
            sources=sources,
            model=self.model_name,
        )
