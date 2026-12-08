"""Tests for Phase 3 Gemini integration using mocked Gemini SDK responses."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors

from main import answer_question, ingest_path
from src.database import DEFAULT_COLLECTION_NAME
from src.generation import (
    DEFAULT_GEMINI_MODEL,
    GeminiGenerator,
    GenerationError,
    LocalOllamaGenerator,
    RAGResponse,
    RateLimitError,
    create_generator,
)
from src.retrieval import RetrievedChunk


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="id-1",
            text="Project Atlas stores embeddings locally in Qdrant Local Mode.",
            score=0.91,
            metadata={"file_name": "arch.pdf", "page_number": 1, "chunk_index": 0},
        ),
        RetrievedChunk(
            chunk_id="id-2",
            text="The deployment codename for Phase 3 is Gemini-Primary-7.",
            score=0.87,
            metadata={"file_name": "release.txt", "page_number": None, "chunk_index": 0},
        ),
    ]


def test_gemini_generator_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing GEMINI_API_KEY raises a clear GenerationError."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(GenerationError, match="GEMINI_API_KEY"):
        GeminiGenerator(api_key="")


def test_gemini_generator_context_only_prompt_and_citations() -> None:
    """GeminiGenerator sends only text context + question and preserves RAGResponse citations."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Phase 3 uses codename Gemini-Primary-7 [2] with Qdrant Local Mode [1]."
    )

    generator = GeminiGenerator(model_name="gemini-3.5-flash-lite", client=mock_client)
    response = generator.generate(
        query="What is the deployment codename and storage engine?",
        contexts=_sample_chunks(),
    )

    assert isinstance(response, RAGResponse)
    assert response.model == "gemini-3.5-flash-lite"
    assert "[1]" in response.answer and "[2]" in response.answer
    assert len(response.sources) == 2
    assert response.sources[0]["label"] == "arch.pdf (page 1)"
    assert response.sources[1]["label"] == "release.txt"

    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert "Project Atlas stores embeddings locally" in call_kwargs["contents"]
    assert "Gemini-Primary-7" in call_kwargs["contents"]
    assert "What is the deployment codename and storage engine?" in call_kwargs["contents"]

    sys_instruction = call_kwargs["config"].system_instruction
    assert "ONLY the provided context" in sys_instruction
    assert "[1]" in sys_instruction
    assert "do not contain enough information" in sys_instruction


def test_gemini_generator_empty_contexts_skips_api_call() -> None:
    """Empty retrieved contexts return fallback answer without calling Gemini API."""
    mock_client = MagicMock()
    generator = GeminiGenerator(client=mock_client)

    response = generator.generate(query="What is the secret password?", contexts=[])

    mock_client.models.generate_content.assert_not_called()
    assert response.sources == []
    assert "could not find relevant information" in response.answer.lower()


def test_gemini_generator_handles_rate_limit_api_error_and_empty_response() -> None:
    """Rate limits, API errors, and blank Gemini responses raise clear exceptions."""
    # 1. Rate limit (HTTP 429)
    rate_limit_client = MagicMock()
    rate_limit_client.models.generate_content.side_effect = errors.APIError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    gen_rl = GeminiGenerator(client=rate_limit_client)
    with pytest.raises(RateLimitError, match="rate limit"):
        gen_rl.generate("Any question?", _sample_chunks())

    # 2. General API error (HTTP 500)
    api_err_client = MagicMock()
    api_err_client.models.generate_content.side_effect = errors.APIError(
        500,
        {"error": {"code": 500, "message": "Internal error", "status": "INTERNAL"}},
    )
    gen_err = GeminiGenerator(client=api_err_client)
    with pytest.raises(GenerationError, match="Gemini API error"):
        gen_err.generate("Any question?", _sample_chunks())

    # 3. Empty response text
    empty_resp_client = MagicMock()
    empty_resp_client.models.generate_content.return_value = SimpleNamespace(text="   ")
    gen_empty = GeminiGenerator(client=empty_resp_client)
    with pytest.raises(GenerationError, match="empty response"):
        gen_empty.generate("Any question?", _sample_chunks())


def test_provider_selection_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_generator selects gemini (primary) or ollama (fallback) via config."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.delenv("GENERATION_PROVIDER", raising=False)

    default_gen = create_generator()
    assert isinstance(default_gen, GeminiGenerator)
    assert default_gen.model_name == DEFAULT_GEMINI_MODEL

    monkeypatch.setenv("GENERATION_PROVIDER", "ollama")
    ollama_gen = create_generator()
    assert isinstance(ollama_gen, LocalOllamaGenerator)

    with pytest.raises(ValueError, match="Unsupported generation provider"):
        create_generator(provider="unknown-provider")


def test_end_to_end_rag_with_mocked_gemini_and_ollama_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full RAG pipeline uses Gemini by default and falls back to Ollama when enabled."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    qdrant_dir = tmp_path / "qdrant_storage"
    (docs_dir / "phase3.txt").write_text(
        "Phase 3 Primary Model: Gemini answers questions using retrieved text chunks only.",
        encoding="utf-8",
    )

    ingest_path(
        input_path=docs_dir,
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )

    # Mock genai.Client so no real API key or network call is made.
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Gemini answers questions using retrieved text chunks only [1]."
    )
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.delenv("GENERATION_PROVIDER", raising=False)
    monkeypatch.setattr("src.generation.gemini_generator.genai.Client", lambda api_key: mock_client)

    # 1. Default provider ('gemini') succeeds with mocked response.
    gemini_response = answer_question(
        question="How does Gemini answer questions in Phase 3?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        top_k=2,
    )
    assert "retrieved text chunks only [1]" in gemini_response.answer
    assert gemini_response.sources[0]["file_name"] == "phase3.txt"

    # 2. When Gemini hits a rate limit and fallback_to_ollama=True, LocalOllamaGenerator answers.
    mock_client.models.generate_content.side_effect = errors.APIError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    fallback_response = answer_question(
        question="How does Gemini answer questions in Phase 3?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        top_k=2,
        fallback_to_ollama=True,
    )
    assert fallback_response.model != DEFAULT_GEMINI_MODEL
    assert len(fallback_response.answer.strip()) > 0
    assert fallback_response.sources[0]["file_name"] == "phase3.txt"
