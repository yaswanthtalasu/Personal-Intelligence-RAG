"""Generate vector embeddings locally using Ollama and nomic-embed-text."""

from __future__ import annotations

import os
from typing import Sequence

from dotenv import load_dotenv
from llama_index.embeddings.ollama import OllamaEmbedding

load_dotenv()

DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class EmbeddingError(RuntimeError):
    """Raised when local embedding generation with Ollama fails."""


class LocalOllamaEmbedder:
    """Local embedding client wrapping LlamaIndex's OllamaEmbedding."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
        self._client = OllamaEmbedding(
            model_name=self.model_name,
            base_url=self.base_url,
        )
        self._dimension: int | None = None

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single non-empty text string."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Cannot embed empty or whitespace-only text.")

        try:
            vector = self._client.get_text_embedding(cleaned)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate local embedding using Ollama model '{self.model_name}' "
                f"at '{self.base_url}'. Ensure Ollama is running and the model is pulled "
                f"(`ollama pull {self.model_name}`). Original error: {exc}"
            ) from exc

        if self._dimension is None:
            self._dimension = len(vector)
        return vector

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        """Generate embedding vectors for a sequence of texts in batches."""
        if not texts:
            return []
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            stripped = text.strip()
            if not stripped:
                raise ValueError(f"Text at index {idx} is empty or whitespace-only.")
            cleaned_texts.append(stripped)

        vectors: list[list[float]] = []
        try:
            for start in range(0, len(cleaned_texts), batch_size):
                batch = cleaned_texts[start : start + batch_size]
                batch_vectors = self._client.get_text_embedding_batch(batch)
                vectors.extend(batch_vectors)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate batch embeddings using Ollama model '{self.model_name}' "
                f"at '{self.base_url}'. Ensure Ollama is running and the model is pulled "
                f"(`ollama pull {self.model_name}`). Original error: {exc}"
            ) from exc

        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])
        return vectors

    def get_embedding_dimension(self) -> int:
        """Return the embedding vector dimension, probing once if not yet cached."""
        if self._dimension is None:
            self.embed_text("dimension probe")
        assert self._dimension is not None
        return self._dimension
