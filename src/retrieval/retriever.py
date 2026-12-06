"""Retrieve relevant document chunks from Qdrant using local query embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH, QdrantVectorStore
from src.embeddings import LocalOllamaEmbedder

DEFAULT_TOP_K = 5


@dataclass(slots=True)
class RetrievedChunk:
    """Represents a single retrieved chunk with similarity score and source metadata."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]

    @property
    def file_name(self) -> str:
        return str(self.metadata.get("file_name") or "unknown")

    @property
    def page_number(self) -> int | None:
        page = self.metadata.get("page_number")
        return int(page) if page is not None else None

    @property
    def citation_label(self) -> str:
        if self.page_number is not None:
            return f"{self.file_name} (page {self.page_number})"
        return self.file_name


class SemanticRetriever:
    """Embeds user queries locally and retrieves top-k matching chunks from Qdrant."""

    def __init__(
        self,
        embedder: LocalOllamaEmbedder | None = None,
        store: QdrantVectorStore | None = None,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        self.embedder = embedder or LocalOllamaEmbedder()
        self._owns_store = store is None
        self.store = store or QdrantVectorStore(
            storage_path=storage_path,
            collection_name=collection_name,
        )
        self.top_k = top_k
        self.score_threshold = score_threshold

    def __enter__(self) -> SemanticRetriever:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying Qdrant store if created by this retriever."""
        if self._owns_store:
            self.store.close()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        file_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return matching chunks ordered by similarity score."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        effective_top_k = top_k if top_k is not None else self.top_k
        effective_threshold = (
            score_threshold if score_threshold is not None else self.score_threshold
        )

        query_vector = self.embedder.embed_text(cleaned_query)
        raw_hits = self.store.search(
            query_vector=query_vector,
            top_k=effective_top_k,
            score_threshold=effective_threshold,
            file_name=file_name,
        )

        chunks = [
            RetrievedChunk(
                chunk_id=hit["id"],
                text=hit["text"],
                score=hit["score"],
                metadata=hit["metadata"],
            )
            for hit in raw_hits
        ]
        chunks.sort(key=lambda item: item.score, reverse=True)
        return chunks
