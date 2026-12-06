"""Split loaded documents into overlapping text chunks with preserved metadata."""

from __future__ import annotations

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, TextNode

DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 120


class DocumentChunker:
    """Wrapper around LlamaIndex SentenceSplitter with consistent chunk metadata."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk_documents(self, documents: list[Document]) -> list[TextNode]:
        """Split documents into TextNode chunks while preserving source metadata."""
        if not documents:
            return []

        nodes = self._splitter.get_nodes_from_documents(documents)
        # Keep only non-empty chunks and assign a per-document sequential chunk_index.
        per_file_counters: dict[str, int] = {}
        valid_nodes: list[TextNode] = []

        for node in nodes:
            text = node.get_content().strip()
            if not text:
                continue

            file_key = str(node.metadata.get("file_path") or node.metadata.get("file_name") or "unknown")
            chunk_index = per_file_counters.get(file_key, 0)
            per_file_counters[file_key] = chunk_index + 1

            # Ensure metadata on each node is explicitly preserved and enriched.
            node.metadata = {
                **node.metadata,
                "chunk_index": chunk_index,
            }
            valid_nodes.append(node)

        return valid_nodes


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextNode]:
    """Convenience function to chunk documents using default SentenceSplitter settings."""
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return chunker.chunk_documents(documents)
