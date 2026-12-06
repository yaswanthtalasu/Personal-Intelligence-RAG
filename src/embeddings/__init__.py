"""Local embedding generation powered by Ollama."""

from src.embeddings.embedder import EmbeddingError, LocalOllamaEmbedder

__all__ = [
    "EmbeddingError",
    "LocalOllamaEmbedder",
]
