"""Reusable tool wrappers exposing retrieval, query preparation, and generation to LangGraph."""

from __future__ import annotations

import logging
from typing import Any, Sequence

from langchain_core.tools import tool

from src.generation import (
    AnswerGenerator,
    GenerationError,
    LocalOllamaGenerator,
    RAGResponse,
)
from src.memory import QueryRewriter, RewriteResult
from src.retrieval import RetrievalPipeline, RetrievedChunk

logger = logging.getLogger(__name__)

DIRECT_RESPONSE_SYSTEM_PROMPT = (
    "You are a helpful personal knowledge assistant having a general conversation. "
    "Respond politely and concisely. Do NOT fabricate document facts or cite sources "
    "like [1] or [2] because no documents were searched for this turn."
)


class DocumentSearchTool:
    """Wraps the existing RetrievalPipeline (semantic / hybrid + RRF / rerank) as a tool."""

    name = "search_documents"
    description = (
        "Search the indexed personal knowledge base using the configured retrieval strategy "
        "(semantic, hybrid BM25+RRF, or hybrid+rerank) and return ranked document chunks."
    )

    def __init__(self, pipeline: RetrievalPipeline) -> None:
        self.pipeline = pipeline

    @property
    def strategy(self) -> str:
        config = getattr(self.pipeline, "config", None)
        return str(getattr(config, "strategy", "unknown"))

    def search(
        self,
        query: str,
        file_name: str | None = None,
        candidate_multiplier: int = 1,
    ) -> list[RetrievedChunk]:
        """Execute document retrieval, optionally broadening top-k candidates on retries."""
        config = getattr(self.pipeline, "config", None)
        if config is None or candidate_multiplier <= 1:
            return self.pipeline.retrieve(query=query, file_name=file_name)

        orig_top_k = config.top_k
        orig_dense = config.dense_top_k
        orig_sparse = config.sparse_top_k
        try:
            config.top_k = orig_top_k * candidate_multiplier
            config.dense_top_k = orig_dense * candidate_multiplier
            config.sparse_top_k = orig_sparse * candidate_multiplier
            return self.pipeline.retrieve(query=query, file_name=file_name)
        finally:
            config.top_k = orig_top_k
            config.dense_top_k = orig_dense
            config.sparse_top_k = orig_sparse

    def as_langchain_tool(self) -> Any:
        """Expose this search wrapper as a LangChain/LangGraph-compatible tool."""
        search_fn = self.search

        @tool("search_documents")
        def search_documents(query: str, file_name: str | None = None) -> list[dict[str, Any]]:
            """Search indexed documents and return chunk text with citation metadata."""
            chunks = search_fn(query=query, file_name=file_name)
            return [
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "score": chunk.score,
                    "file_name": chunk.file_name,
                    "page_number": chunk.page_number,
                    "citation_label": chunk.citation_label,
                }
                for chunk in chunks
            ]

        return search_documents


class QueryPreparationTool:
    """Wraps the existing Phase 6 QueryRewriter for standalone retrieval query preparation."""

    name = "prepare_query"

    def __init__(self, rewriter: QueryRewriter | None = None) -> None:
        self.rewriter = rewriter or QueryRewriter()

    def prepare(
        self,
        query: str,
        history: str | Sequence[Any] | None = None,
    ) -> RewriteResult:
        """Rewrite follow-up queries using conversation history while preserving intent."""
        return self.rewriter.rewrite_detailed(query=query, history=history)


class AnswerGenerationTool:
    """Wraps the existing AnswerGenerator for grounded RAG and direct conversational replies."""

    name = "generate_answer"

    def __init__(
        self,
        generator: AnswerGenerator,
        fallback_to_ollama: bool = False,
    ) -> None:
        self.generator = generator
        self.fallback_to_ollama = fallback_to_ollama

    def generate_grounded(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        conversation_history: str | None = None,
    ) -> tuple[RAGResponse, bool]:
        """Run grounded answer generation with optional Ollama fallback.

        Returns (response, used_ollama_fallback).
        """
        gen_kwargs: dict[str, Any] = {"query": query, "contexts": contexts}
        if conversation_history:
            gen_kwargs["conversation_history"] = conversation_history

        try:
            return self.generator.generate(**gen_kwargs), False
        except GenerationError as exc:
            if not self.fallback_to_ollama or isinstance(self.generator, LocalOllamaGenerator):
                raise
            logger.warning(
                "Primary generator '%s' failed (%s); falling back to LocalOllamaGenerator.",
                self.generator.model_name,
                exc,
            )
            fallback_response = LocalOllamaGenerator().generate(**gen_kwargs)
            return fallback_response, True

    def generate_direct(
        self,
        query: str,
        conversation_history: str | None = None,
        llm_client: Any | None = None,
        model_name: str | None = None,
    ) -> tuple[str, str, str | None]:
        """Generate a direct conversational reply without querying document storage.

        Returns (answer_text, model_used, fallback_reason_if_any).
        """
        prompt = query.strip()
        if conversation_history:
            prompt = (
                f"Conversation History:\n{conversation_history.strip()}\n\n"
                f"User Message: {prompt}"
            )

        # Prefer Gemini client if available (or attached to GeminiGenerator).
        client = llm_client if llm_client is not None else getattr(self.generator, "_client", None)
        target_model = model_name or getattr(self.generator, "model_name", "gemini-3.5-flash-lite")

        if client is not None and hasattr(client, "models"):
            try:
                from google.genai import types

                resp = client.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=DIRECT_RESPONSE_SYSTEM_PROMPT,
                        temperature=0.3,
                    ),
                )
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    return text, target_model, None
            except Exception as exc:
                logger.warning("Direct Gemini response failed (%s); trying fallback.", exc)
                if not self.fallback_to_ollama:
                    return (
                        "Hello! I'm your Personal Intelligence RAG assistant. "
                        "Ask me a question about your indexed documents whenever you're ready.",
                        target_model,
                        f"direct_response_fallback:{type(exc).__name__}",
                    )

        # Support LocalOllamaGenerator (either primary or fallback) when no Gemini client succeeded.
        if isinstance(self.generator, LocalOllamaGenerator) or self.fallback_to_ollama:
            try:
                ollama_gen = (
                    self.generator
                    if isinstance(self.generator, LocalOllamaGenerator)
                    else LocalOllamaGenerator()
                )
                result = ollama_gen._client.chat(
                    model=ollama_gen.model_name,
                    messages=[
                        {"role": "system", "content": DIRECT_RESPONSE_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    options={"temperature": 0.3},
                )
                text = str(result["message"]["content"]).strip()
                if text:
                    return text, ollama_gen.model_name, None
            except Exception as exc:
                logger.warning("Direct Ollama response failed (%s).", exc)
                return (
                    "Hello! I'm your Personal Intelligence RAG assistant. "
                    "Ask me a question about your indexed documents whenever you're ready.",
                    getattr(self.generator, "model_name", "unknown"),
                    f"direct_response_fallback:{type(exc).__name__}",
                )

        return (
            "Hello! I'm your Personal Intelligence RAG assistant. "
            "Ask me a question about your indexed documents whenever you're ready.",
            target_model,
            "direct_response_fallback:no_llm_client",
        )
