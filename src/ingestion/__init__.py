"""Document loading and text chunking utilities for Phase 1 ingestion."""

from src.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunker,
    chunk_documents,
)
from src.ingestion.loader import (
    SUPPORTED_EXTENSIONS,
    DocumentLoadError,
    compute_file_hash,
    load_directory,
    load_document,
)

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "SUPPORTED_EXTENSIONS",
    "DocumentLoadError",
    "DocumentChunker",
    "chunk_documents",
    "compute_file_hash",
    "load_directory",
    "load_document",
]
