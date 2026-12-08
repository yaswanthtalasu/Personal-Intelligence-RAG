"""Persistent vector storage using Qdrant Local Mode."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

DEFAULT_STORAGE_PATH = "./qdrant_storage"
DEFAULT_COLLECTION_NAME = "personal_knowledge"


class QdrantStoreError(RuntimeError):
    """Raised when a Qdrant storage operation fails."""


class QdrantVectorStore:
    """Manages local persistent vector storage in Qdrant."""

    def __init__(
        self,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        vector_size: int | None = None,
    ) -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client: QdrantClient | None = QdrantClient(path=str(self.storage_path))

        if vector_size is not None:
            self.ensure_collection(vector_size)

    def __enter__(self) -> QdrantVectorStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            raise QdrantStoreError("QdrantVectorStore client is closed.")
        return self._client

    def close(self) -> None:
        """Close the local Qdrant client and release storage file locks."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def collection_exists(self) -> bool:
        """Return True if the target collection exists in Qdrant."""
        return bool(self.client.collection_exists(self.collection_name))

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection if missing, or verify its vector dimension matches."""
        if vector_size <= 0:
            raise ValueError("vector_size must be a positive integer.")

        if not self.collection_exists():
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            return

        collection_info = self.client.get_collection(self.collection_name)
        vectors_config = collection_info.config.params.vectors
        existing_size = getattr(vectors_config, "size", None)
        if existing_size is not None and existing_size != vector_size:
            raise QdrantStoreError(
                f"Existing collection '{self.collection_name}' has vector size "
                f"{existing_size}, but received embeddings of size {vector_size}."
            )

    @staticmethod
    def build_point_id(metadata: dict[str, Any], fallback_index: int) -> str:
        """Create a deterministic UUID5 point ID so re-upserts do not duplicate chunks."""
        source = str(metadata.get("file_path") or metadata.get("file_name") or "unknown")
        page = metadata.get("page_number")
        chunk_idx = metadata.get("chunk_index", fallback_index)
        key = f"{source}::page={page}::chunk={chunk_idx}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))

    def is_document_indexed(self, file_path: str, file_hash: str) -> bool:
        """Return True if chunks for this exact file_path and file_hash are already stored."""
        if not self.collection_exists():
            return False

        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="file_path", match=MatchValue(value=file_path)),
                    FieldCondition(key="file_hash", match=MatchValue(value=file_hash)),
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return len(points) > 0

    def is_file_hash_indexed(self, file_hash: str) -> bool:
        """Return True if any document with the same SHA-256 content hash is indexed."""
        if not file_hash or not self.collection_exists():
            return False

        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="file_hash", match=MatchValue(value=file_hash))]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return len(points) > 0

    def list_documents(self) -> list[dict[str, Any]]:
        """Aggregate indexed document metadata and chunk counts from Qdrant."""
        chunks = self.get_all_chunks()
        grouped: dict[str, dict[str, Any]] = {}

        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            file_name = str(metadata.get("file_name") or "unknown")
            file_path = str(metadata.get("file_path") or file_name)
            entry = grouped.get(file_path)
            if entry is None:
                entry = {
                    "file_name": file_name,
                    "file_path": file_path,
                    "file_type": str(metadata.get("file_type") or "unknown"),
                    "file_hash": str(metadata.get("file_hash") or ""),
                    "chunk_count": 0,
                    "pages": set(),
                }
                grouped[file_path] = entry

            entry["chunk_count"] += 1
            page_number = metadata.get("page_number")
            if page_number is not None:
                entry["pages"].add(int(page_number))

        documents = []
        for entry in grouped.values():
            documents.append(
                {
                    "file_name": entry["file_name"],
                    "file_path": entry["file_path"],
                    "file_type": entry["file_type"],
                    "file_hash": entry["file_hash"],
                    "chunk_count": entry["chunk_count"],
                    "pages": sorted(entry["pages"]),
                }
            )
        documents.sort(key=lambda d: (d["file_name"].lower(), d["file_path"]))
        return documents

    def delete_document(self, file_path: str) -> None:
        """Delete all stored chunks belonging to a given file_path."""
        if not self.collection_exists():
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="file_path", match=MatchValue(value=file_path))]
                )
            ),
            wait=True,
        )

    def upsert_chunks(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, Any]],
        batch_size: int = 100,
    ) -> int:
        """Store chunk vectors, original text, and metadata in Qdrant."""
        if not (len(texts) == len(embeddings) == len(metadatas)):
            raise ValueError("texts, embeddings, and metadatas must have the same length.")
        if not texts:
            return 0
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.ensure_collection(len(embeddings[0]))

        points: list[PointStruct] = []
        for idx, (text, vector, metadata) in enumerate(zip(texts, embeddings, metadatas)):
            point_id = self.build_point_id(metadata, fallback_index=idx)
            payload = {
                "text": text,
                **metadata,
            }
            points.append(
                PointStruct(
                    id=point_id,
                    vector=list(vector),
                    payload=payload,
                )
            )

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )

        return len(points)

    def count_points(self) -> int:
        """Return the total number of stored points in the collection."""
        if not self.collection_exists():
            return 0
        result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        score_threshold: float | None = None,
        file_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run cosine similarity search against stored chunks in Qdrant."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not self.collection_exists():
            return []

        query_filter = None
        if file_name:
            query_filter = Filter(
                must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = str(payload.pop("text", ""))
            results.append(
                {
                    "id": str(point.id),
                    "score": float(point.score),
                    "text": text,
                    "metadata": payload,
                }
            )
        return results

    def get_all_points(self, limit: int = 1000, with_vectors: bool = True) -> list[Any]:
        """Return stored points (payload + optional vectors) for verification."""
        if not self.collection_exists():
            return []

        all_points: list[Any] = []
        offset = None
        while True:
            batch, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=min(limit, 100),
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            all_points.extend(batch)
            if next_offset is None or len(all_points) >= limit:
                break
            offset = next_offset
        return all_points[:limit]

    def get_all_chunks(self, file_name: str | None = None) -> list[dict[str, Any]]:
        """Return all stored text chunks and metadata, optionally filtered by file_name."""
        if not self.collection_exists():
            return []

        scroll_filter = None
        if file_name:
            scroll_filter = Filter(
                must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]
            )

        chunks: list[dict[str, Any]] = []
        offset = None
        while True:
            batch, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in batch:
                payload = dict(point.payload or {})
                text = str(payload.pop("text", ""))
                chunks.append(
                    {
                        "id": str(point.id),
                        "text": text,
                        "metadata": payload,
                    }
                )
            if next_offset is None:
                break
            offset = next_offset
        return chunks
