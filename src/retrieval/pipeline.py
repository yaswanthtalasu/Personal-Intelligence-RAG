"""Configurable retrieval pipeline supporting semantic, hybrid, and hybrid + rerank."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH, QdrantVectorStore
from src.embeddings import LocalOllamaEmbedder
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import (
    DEFAULT_DENSE_TOP_K,
    DEFAULT_RRF_K,
    DEFAULT_SPARSE_TOP_K,
    HybridRetriever,
)
from src.retrieval.reranker import (
    DEFAULT_RERANKER_MODEL,
    BaseReranker,
    CrossEncoderReranker,
    RerankerError,
)
from src.retrieval.retriever import DEFAULT_TOP_K, RetrievedChunk, SemanticRetriever

load_dotenv()
logger = logging.getLogger(__name__)

STRATEGY_SEMANTIC = "semantic"
STRATEGY_HYBRID = "hybrid"
STRATEGY_HYBRID_RERANK = "hybrid+rerank"
SUPPORTED_RETRIEVAL_STRATEGIES = (
    STRATEGY_SEMANTIC,
    STRATEGY_HYBRID,
    STRATEGY_HYBRID_RERANK,
)

_STRATEGY_ALIASES = {
    "semantic": STRATEGY_SEMANTIC,
    "hybrid": STRATEGY_HYBRID,
    "hybrid+rerank": STRATEGY_HYBRID_RERANK,
    "hybrid+reranking": STRATEGY_HYBRID_RERANK,
    "hybrid + reranking": STRATEGY_HYBRID_RERANK,
    "hybrid_rerank": STRATEGY_HYBRID_RERANK,
    "hybrid-rerank": STRATEGY_HYBRID_RERANK,
}


def normalize_strategy(strategy: str | None) -> str:
    """Normalize strategy names/aliases into one of the canonical retrieval modes."""
    raw = (strategy or os.getenv("RETRIEVAL_STRATEGY", STRATEGY_HYBRID_RERANK)).strip().lower()
    normalized = _STRATEGY_ALIASES.get(raw)
    if normalized is None:
        raise ValueError(
            f"Unsupported retrieval strategy '{raw}'. "
            f"Choose from: {', '.join(SUPPORTED_RETRIEVAL_STRATEGIES)}."
        )
    return normalized


@dataclass(slots=True)
class RetrievalConfig:
    """Configuration for dense, sparse, RRF fusion, and reranking stages."""

    strategy: str = STRATEGY_HYBRID_RERANK
    top_k: int = DEFAULT_TOP_K
    dense_top_k: int = DEFAULT_DENSE_TOP_K
    sparse_top_k: int = DEFAULT_SPARSE_TOP_K
    rrf_k: int = DEFAULT_RRF_K
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    score_threshold: float | None = None
    rerank_threshold: float | None = None
    reranker_model: str = DEFAULT_RERANKER_MODEL
    fallback_to_semantic: bool = False

    def __post_init__(self) -> None:
        self.strategy = normalize_strategy(self.strategy)
        if self.top_k <= 0 or self.dense_top_k <= 0 or self.sparse_top_k <= 0:
            raise ValueError("top_k, dense_top_k, and sparse_top_k must be positive integers.")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")


class RetrievalPipeline:
    """Unified retrieval entrypoint switching cleanly across semantic, hybrid, and reranking."""

    def __init__(
        self,
        config: RetrievalConfig | None = None,
        embedder: LocalOllamaEmbedder | None = None,
        store: QdrantVectorStore | None = None,
        reranker: BaseReranker | None = None,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.config = config or RetrievalConfig(
            strategy=os.getenv("RETRIEVAL_STRATEGY", STRATEGY_HYBRID_RERANK),
            reranker_model=os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        )
        self._owns_store = store is None
        self.store = store or QdrantVectorStore(
            storage_path=storage_path,
            collection_name=collection_name,
        )
        self.embedder = embedder or LocalOllamaEmbedder()

        self.semantic_retriever = SemanticRetriever(
            embedder=self.embedder,
            store=self.store,
            top_k=self.config.top_k,
            score_threshold=self.config.score_threshold,
        )
        self.bm25_retriever = BM25Retriever(
            store=self.store,
            top_k=self.config.sparse_top_k,
        )
        self.hybrid_retriever = HybridRetriever(
            embedder=self.embedder,
            store=self.store,
            semantic_retriever=self.semantic_retriever,
            bm25_retriever=self.bm25_retriever,
            dense_top_k=self.config.dense_top_k,
            sparse_top_k=self.config.sparse_top_k,
            rrf_k=self.config.rrf_k,
            dense_weight=self.config.dense_weight,
            sparse_weight=self.config.sparse_weight,
            top_k=self.config.top_k,
            score_threshold=self.config.score_threshold,
        )
        self.reranker: BaseReranker = reranker or CrossEncoderReranker(
            model_name=self.config.reranker_model,
            top_k=self.config.top_k,
            score_threshold=self.config.rerank_threshold,
        )

    def __enter__(self) -> RetrievalPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying Qdrant store if created by this pipeline."""
        if self._owns_store:
            self.store.close()

    def retrieve(self, query: str, file_name: str | None = None) -> list[RetrievedChunk]:
        """Execute the configured retrieval strategy and return top-K chunks."""
        strategy = self.config.strategy

        if strategy == STRATEGY_SEMANTIC:
            return self.semantic_retriever.retrieve(
                query=query,
                top_k=self.config.top_k,
                score_threshold=self.config.score_threshold,
                file_name=file_name,
            )

        try:
            if strategy == STRATEGY_HYBRID:
                return self.hybrid_retriever.retrieve(
                    query=query,
                    top_k=self.config.top_k,
                    dense_top_k=self.config.dense_top_k,
                    sparse_top_k=self.config.sparse_top_k,
                    score_threshold=self.config.score_threshold,
                    file_name=file_name,
                )

            # strategy == STRATEGY_HYBRID_RERANK
            candidate_k = max(
                self.config.top_k,
                self.config.dense_top_k,
                self.config.sparse_top_k,
            )
            candidates = self.hybrid_retriever.retrieve(
                query=query,
                top_k=candidate_k,
                dense_top_k=self.config.dense_top_k,
                sparse_top_k=self.config.sparse_top_k,
                score_threshold=self.config.score_threshold,
                file_name=file_name,
            )
            return self.reranker.rerank(
                query=query,
                chunks=candidates,
                top_k=self.config.top_k,
                score_threshold=self.config.rerank_threshold,
            )
        except RerankerError as exc:
            if not self.config.fallback_to_semantic:
                raise
            logger.warning(
                "Reranking failed (%s); falling back to semantic retrieval.",
                exc,
            )
            return self.semantic_retriever.retrieve(
                query=query,
                top_k=self.config.top_k,
                score_threshold=self.config.score_threshold,
                file_name=file_name,
            )
        except Exception as exc:
            if not self.config.fallback_to_semantic:
                raise
            logger.warning(
                "Hybrid retrieval failed (%s); falling back to semantic retrieval.",
                exc,
            )
            return self.semantic_retriever.retrieve(
                query=query,
                top_k=self.config.top_k,
                score_threshold=self.config.score_threshold,
                file_name=file_name,
            )
