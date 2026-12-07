"""Sparse BM25 keyword retrieval over indexed document chunks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from rank_bm25 import BM25Okapi

from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH, QdrantVectorStore
from src.retrieval.retriever import DEFAULT_TOP_K, RetrievedChunk

_TOKEN_PATTERN = re.compile(r"\w+")


def tokenize_text(text: str) -> list[str]:
    """Lowercase word-level tokenization suitable for BM25 keyword matching."""
    return _TOKEN_PATTERN.findall(text.lower())


def _normalize_chunk(item: dict[str, Any] | RetrievedChunk) -> dict[str, Any]:
    if isinstance(item, RetrievedChunk):
        return {
            "id": item.chunk_id,
            "text": item.text,
            "metadata": dict(item.metadata),
        }
    return {
        "id": str(item.get("id") or item.get("chunk_id") or ""),
        "text": str(item.get("text", "")),
        "metadata": dict(item.get("metadata") or {}),
    }


class BM25Retriever:
    """Keyword-based sparse retriever backed by rank-bm25 and Qdrant chunk payloads."""

    def __init__(
        self,
        store: QdrantVectorStore | None = None,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        chunks: Sequence[dict[str, Any] | RetrievedChunk] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        self.top_k = top_k
        self._owns_store = store is None and chunks is None
        self.store: QdrantVectorStore | None = None
        self._chunks: list[dict[str, Any]] = []
        self._indexed_chunks: list[dict[str, Any]] = []
        self._token_sets: list[set[str]] = []
        self._bm25: BM25Okapi | None = None

        if chunks is not None:
            self._chunks = [_normalize_chunk(c) for c in chunks]
            self._rebuild_index()
        else:
            self.store = store or QdrantVectorStore(
                storage_path=storage_path,
                collection_name=collection_name,
            )
            self.refresh()

    def __enter__(self) -> BM25Retriever:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying Qdrant store if created by this retriever."""
        if self._owns_store and self.store is not None:
            self.store.close()

    def _rebuild_index(self) -> None:
        """Build BM25Okapi once across all non-empty chunks to preserve global IDF weights."""
        indexed_chunks: list[dict[str, Any]] = []
        tokenized_corpus: list[list[str]] = []
        token_sets: list[set[str]] = []

        for chunk in self._chunks:
            tokens = tokenize_text(chunk["text"])
            if not tokens:
                continue
            indexed_chunks.append(chunk)
            tokenized_corpus.append(tokens)
            token_sets.append(set(tokens))

        self._indexed_chunks = indexed_chunks
        self._token_sets = token_sets
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def refresh(self) -> None:
        """Reload all stored chunks from Qdrant and rebuild the BM25 index."""
        if self.store is not None:
            self._chunks = [_normalize_chunk(c) for c in self.store.get_all_chunks()]
            self._rebuild_index()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        file_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k BM25 keyword matches ordered by descending score."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        effective_top_k = top_k if top_k is not None else self.top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if self._bm25 is None:
            return []

        query_tokens = tokenize_text(cleaned_query)
        if not query_tokens:
            return []
        query_token_set = set(query_tokens)

        scores = self._bm25.get_scores(query_tokens)

        scored_hits: list[RetrievedChunk] = []
        for chunk, token_set, raw_score in zip(self._indexed_chunks, self._token_sets, scores):
            if file_name and chunk["metadata"].get("file_name") != file_name:
                continue

            overlap_count = len(query_token_set & token_set)
            if overlap_count == 0:
                continue

            # In tiny corpora (N <= 2) or very common terms, BM25Okapi IDF can be <= 0.
            # Keep genuine token matches using a small positive tie-breaker score.
            score = float(raw_score)
            if score <= 0.0:
                score = 1e-6 * overlap_count

            scored_hits.append(
                RetrievedChunk(
                    chunk_id=chunk["id"],
                    text=chunk["text"],
                    score=score,
                    metadata=dict(chunk["metadata"]),
                )
            )

        scored_hits.sort(key=lambda item: item.score, reverse=True)
        return scored_hits[:effective_top_k]
