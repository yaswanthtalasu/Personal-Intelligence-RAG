"""Modular cross-encoder reranking for retrieved document chunks."""

from __future__ import annotations

import os
from typing import Any, Protocol, Sequence

from dotenv import load_dotenv

from src.retrieval.retriever import DEFAULT_TOP_K, RetrievedChunk

load_dotenv()

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankerError(RuntimeError):
    """Raised when loading or running a reranking model fails."""


class BaseReranker(Protocol):
    """Common interface so alternative reranking models can be swapped in easily."""

    model_name: str

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Scores (query, chunk) pairs using a local Sentence Transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float | None = None,
        model: Any | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        self.model_name = model_name or os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        self.top_k = top_k
        self.score_threshold = score_threshold
        self._model = model

    def _get_model(self) -> Any:
        """Lazily load the CrossEncoder model on first use."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import CrossEncoder

            try:
                self._model = CrossEncoder(self.model_name, local_files_only=True)
            except Exception:
                self._model = CrossEncoder(self.model_name)
        except Exception as exc:
            raise RerankerError(
                f"Failed to load cross-encoder reranker '{self.model_name}'. "
                f"Ensure `sentence-transformers` is installed and the model is accessible. "
                f"Original error: {exc}"
            ) from exc
        return self._model

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank retrieved chunks by cross-encoder relevance while preserving metadata."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        if not chunks:
            return []

        eff_top_k = top_k if top_k is not None else self.top_k
        if eff_top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        eff_threshold = (
            score_threshold if score_threshold is not None else self.score_threshold
        )

        model = self._get_model()
        pairs = [(cleaned_query, chunk.text) for chunk in chunks]

        try:
            raw_scores = model.predict(pairs)
        except Exception as exc:
            raise RerankerError(
                f"Cross-encoder inference failed for model '{self.model_name}': {exc}"
            ) from exc

        reranked: list[RetrievedChunk] = []
        for chunk, raw_score in zip(chunks, raw_scores):
            score = float(raw_score)
            if eff_threshold is not None and score < eff_threshold:
                continue
            reranked.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=score,
                    metadata=dict(chunk.metadata),
                )
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:eff_top_k]
