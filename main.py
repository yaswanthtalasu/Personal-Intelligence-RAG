"""Phase 1 entrypoint: ingest PDF, TXT, and DOCX documents into local Qdrant."""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

from llama_index.core.schema import Document

from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH, QdrantVectorStore
from src.embeddings import LocalOllamaEmbedder
from src.ingestion import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunker,
    DocumentLoadError,
    load_directory,
    load_document,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _group_documents_by_file(documents: list[Document]) -> dict[str, list[Document]]:
    """Group LlamaIndex Documents (e.g., multiple PDF pages) by source file_path."""
    grouped: dict[str, list[Document]] = defaultdict(list)
    for doc in documents:
        file_path = str(doc.metadata.get("file_path") or doc.metadata.get("file_name"))
        grouped[file_path].append(doc)
    return dict(grouped)


def ingest_path(
    input_path: str | Path = "data/documents",
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedder: LocalOllamaEmbedder | None = None,
) -> dict[str, int]:
    """Run the Phase 1 ingestion pipeline on a single file or a directory.

    Returns summary counts: files_processed, files_skipped, chunks_indexed.
    """
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: '{target}'")

    if target.is_file():
        try:
            documents = load_document(target)
        except DocumentLoadError as exc:
            logger.error("Failed to load '%s': %s", target, exc)
            documents = []
    else:
        documents = load_directory(target)

    if not documents:
        logger.warning("No extractable document content found at '%s'.", target)
        return {"files_processed": 0, "files_skipped": 0, "chunks_indexed": 0}

    grouped_docs = _group_documents_by_file(documents)
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    ollama_embedder = embedder or LocalOllamaEmbedder()

    files_processed = 0
    files_skipped = 0
    chunks_indexed = 0

    with QdrantVectorStore(storage_path=storage_path, collection_name=collection_name) as store:
        for file_path, file_docs in grouped_docs.items():
            file_hash = str(file_docs[0].metadata.get("file_hash", ""))
            file_name = str(file_docs[0].metadata.get("file_name", file_path))

            if file_hash and store.is_document_indexed(file_path=file_path, file_hash=file_hash):
                logger.info("Skipping unchanged document '%s' (already indexed).", file_name)
                files_skipped += 1
                continue

            chunks = chunker.chunk_documents(file_docs)
            if not chunks:
                logger.warning("No chunks generated for '%s'; skipping.", file_name)
                files_skipped += 1
                continue

            texts = [chunk.get_content() for chunk in chunks]
            metadatas = [dict(chunk.metadata) for chunk in chunks]
            vectors = ollama_embedder.embed_texts(texts)

            # Remove any stale chunks for this file_path before upserting updated chunks.
            store.delete_document(file_path=file_path)
            inserted = store.upsert_chunks(texts=texts, embeddings=vectors, metadatas=metadatas)

            logger.info("Indexed '%s': %d chunks stored in '%s'.", file_name, inserted, collection_name)
            files_processed += 1
            chunks_indexed += inserted

    return {
        "files_processed": files_processed,
        "files_skipped": files_skipped,
        "chunks_indexed": chunks_indexed,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest PDF, TXT, and DOCX documents into local Qdrant storage."
    )
    parser.add_argument(
        "--input",
        default="data/documents",
        help="Path to a document file or directory (default: data/documents).",
    )
    parser.add_argument(
        "--storage",
        default=DEFAULT_STORAGE_PATH,
        help=f"Qdrant local storage directory (default: {DEFAULT_STORAGE_PATH}).",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Qdrant collection name (default: {DEFAULT_COLLECTION_NAME}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"SentenceSplitter chunk size (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"SentenceSplitter chunk overlap (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = ingest_path(
        input_path=args.input,
        storage_path=args.storage,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    logger.info("Ingestion complete: %s", summary)
