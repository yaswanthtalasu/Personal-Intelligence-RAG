"""Hybrid retrieval combining dense Qdrant search and sparse BM25 via RRF."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH, QdrantVectorStore
from src.embeddings import LocalOllamaEmbedder
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.retriever import DEFAULT_TOP_K, RetrievedChunk, SemanticRetriever

DEFAULT_DENSE_TOP_K = 10
DEFAULT_SPARSE_TOP_K = 10
DEFAULT_RRF_K = 60


def _dedup_key(chunk: RetrievedChunk) -> str:
    """Return a stable deduplication key for a chunk across dense and sparse lists."""
    if chunk.chunk_id:
        return chunk.chunk_id
    return f"{chunk.file_name}::{chunk.page_number}::{chunk.metadata.get('chunk_index')}::{chunk.text}"


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    rrf_k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Merge multiple ranked chunk lists using Reciprocal Rank Fusion (RRF).

    For each list with weight w and 1-based rank r, a document's fused score
    accumulates w / (rrf_k + r). Duplicate chunks are merged while preserving
    original text and metadata.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length.")

    effective_weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)

    fused_scores: dict[str, float] = {}
    representative_chunks: dict[str, RetrievedChunk] = {}

    for weight, chunk_list in zip(effective_weights, ranked_lists):
        seen_in_list: set[str] = set()
        for rank, chunk in enumerate(chunk_list, start=1):
            key = _dedup_key(chunk)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)

            fused_scores[key] = fused_scores.get(key, 0.0) + (weight / (rrf_k + rank))
            if key not in representative_chunks:
                representative_chunks[key] = chunk

    merged = [
        RetrievedChunk(
            chunk_id=representative_chunks[key].chunk_id,
            text=representative_chunks[key].text,
            score=score,
            metadata=dict(representative_chunks[key].metadata),
        )
        for key, score in fused_scores.items()
    ]
    merged.sort(key=lambda item: item.score, reverse=True)

    if top_k is not None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        return merged[:top_k]
    return merged


class HybridRetriever:
    """Combines dense semantic search and sparse BM25 keyword search using RRF."""

    def __init__(
        self,
        embedder: LocalOllamaEmbedder | None = None,
        store: QdrantVectorStore | None = None,
        semantic_retriever: SemanticRetriever | None = None,
        bm25_retriever: BM25Retriever | None = None,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        dense_top_k: int = DEFAULT_DENSE_TOP_K,
        sparse_top_k: int = DEFAULT_SPARSE_TOP_K,
        rrf_k: int = DEFAULT_RRF_K,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float | None = None,
    ) -> None:
        if top_k <= 0 or dense_top_k <= 0 or sparse_top_k <= 0:
            raise ValueError("top_k, dense_top_k, and sparse_top_k must be positive integers.")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")

        self._owns_store = (
            store is None and semantic_retriever is None and bm25_retriever is None
        )
        shared_store = store
        if shared_store is None and (semantic_retriever is None or bm25_retriever is None):
            shared_store = QdrantVectorStore(
                storage_path=storage_path,
                collection_name=collection_name,
            )
        self._store = shared_store

        self.semantic_retriever = semantic_retriever or SemanticRetriever(
            embedder=embedder,
            store=shared_store,
            top_k=dense_top_k,
            score_threshold=score_threshold,
        )
        self.bm25_retriever = bm25_retriever or BM25Retriever(
            store=shared_store,
            top_k=sparse_top_k,
        )

        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.top_k = top_k
        self.score_threshold = score_threshold

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the shared Qdrant store if created by this retriever."""
        if self._owns_store and self._store is not None:
            self._store.close()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        score_threshold: float | None = None,
        file_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense + sparse retrieval and fuse results with RRF."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        eff_top_k = top_k if top_k is not None else self.top_k
        eff_dense_k = dense_top_k if dense_top_k is not None else self.dense_top_k
        eff_sparse_k = sparse_top_k if sparse_top_k is not None else self.sparse_top_k
        eff_threshold = (
            score_threshold if score_threshold is not None else self.score_threshold
        )

        dense_hits = self.semantic_retriever.retrieve(
            query=cleaned_query,
            top_k=eff_dense_k,
            score_threshold=eff_threshold,
            file_name=file_name,
        )
        sparse_hits = self.bm25_retriever.retrieve(
            query=cleaned_query,
            top_k=eff_sparse_k,
            file_name=file_name,
        )

        return reciprocal_rank_fusion(
            ranked_lists=[dense_hits, sparse_hits],
            rrf_k=self.rrf_k,
            weights=[self.dense_weight, self.sparse_weight],
            top_k=eff_top_k,
        )
