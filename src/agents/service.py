"""AgenticRAGService orchestrating LangGraph workflow, memory, observability, and fallback."""

from __future__ import annotations

import logging
import time
from typing import Any

from src.agents.state import AgenticRAGConfig, AgenticRAGState
from src.agents.tools import (
    AnswerGenerationTool,
    DocumentSearchTool,
    QueryPreparationTool,
)
from src.agents.workflow import build_agentic_rag_graph
from src.generation import AnswerGenerator, GenerationError, RAGResponse
from src.memory import MemoryManager, QueryRewriter
from src.retrieval import RetrievalPipeline

logger = logging.getLogger(__name__)


class AgenticRAGService:
    """High-level service running the Phase 7 LangGraph workflow with memory & observability."""

    def __init__(
        self,
        pipeline: RetrievalPipeline,
        generator: AnswerGenerator,
        memory_manager: MemoryManager | None = None,
        query_rewriter: QueryRewriter | None = None,
        config: AgenticRAGConfig | None = None,
        fallback_to_ollama: bool = False,
        llm_client: Any | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.generator = generator
        self.memory_manager = memory_manager
        self.query_rewriter = query_rewriter or QueryRewriter()
        self.config = config or AgenticRAGConfig.from_env()
        self.fallback_to_ollama = fallback_to_ollama
        self.llm_client = llm_client

        self.search_tool = DocumentSearchTool(pipeline=pipeline)
        self.query_prep_tool = QueryPreparationTool(rewriter=self.query_rewriter)
        self.generation_tool = AnswerGenerationTool(
            generator=generator,
            fallback_to_ollama=fallback_to_ollama,
        )
        self.graph = build_agentic_rag_graph(
            search_tool=self.search_tool,
            query_prep_tool=self.query_prep_tool,
            generation_tool=self.generation_tool,
            config=self.config,
            llm_client=self.llm_client,
        )

    def _run_basic_fallback(
        self,
        question: str,
        file_name: str | None,
        conversation_history: str,
        history_messages: list[Any],
        error_name: str,
        start_time: float,
    ) -> tuple[str, list[dict[str, Any]], str, str | None, dict[str, Any]]:
        """Fallback to the Phase 1-6 linear RAG pipeline if graph orchestration fails."""
        rewrite_res = self.query_prep_tool.prepare(
            query=question,
            history=history_messages or conversation_history,
        )
        chunks = self.search_tool.search(
            query=rewrite_res.rewritten_query,
            file_name=file_name,
        )
        rag_response, used_ollama = self.generation_tool.generate_grounded(
            query=rewrite_res.rewritten_query,
            contexts=chunks,
            conversation_history=conversation_history or None,
        )
        fallbacks = ["basic_rag_fallback"]
        if used_ollama:
            fallbacks.append("ollama_generation_fallback")

        duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        metadata = {
            "mode": "agentic_fallback_basic",
            "executed_nodes": ["basic_fallback"],
            "retrieval_strategy": self.search_tool.strategy,
            "retrieval_attempts": 1,
            "retrieved_chunk_count": len(chunks),
            "duration_ms": duration_ms,
            "errors": [error_name],
            "fallback_decisions": fallbacks,
            "model": rag_response.model,
            "was_rewritten": rewrite_res.was_rewritten,
        }
        rewritten_out = (
            rewrite_res.rewritten_query
            if rewrite_res.rewritten_query != question
            else None
        )
        return rag_response.answer, rag_response.sources, rag_response.model, rewritten_out, metadata

    def run(
        self,
        question: str,
        conversation_id: str | None = None,
        file_name: str | None = None,
    ) -> RAGResponse:
        """Execute the agentic workflow for a query, integrating memory and observability."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must be a non-empty string.")

        start_time = time.perf_counter()
        active_conv_id: str | None = None
        conversation_history = ""
        history_messages: list[Any] = []

        if conversation_id is not None:
            if self.memory_manager is None:
                raise ValueError("memory_manager is required when conversation_id is provided.")
            conv_record = self.memory_manager.conversation_manager.get_or_create_conversation(
                conversation_id=conversation_id
            )
            active_conv_id = conv_record.id
            memory_ctx = self.memory_manager.build_context(
                conversation_id=active_conv_id,
                current_query=cleaned_question,
            )
            conversation_history = memory_ctx.formatted_history
            history_messages = list(memory_ctx.messages)

        initial_state: AgenticRAGState = {
            "original_query": cleaned_question,
            "rewritten_query": cleaned_question,
            "conversation_id": active_conv_id,
            "conversation_history": conversation_history,
            "history_messages": history_messages,
            "file_name": file_name,
            "retrieved_chunks": [],
            "retrieval_scores": [],
            "context_sufficient": False,
            "retry_count": 0,
            "max_retries": self.config.max_retries,
            "execution_metadata": {
                "mode": "agentic",
                "executed_nodes": [],
                "retrieval_strategy": self.search_tool.strategy,
                "retrieval_attempts": 0,
                "retrieved_chunk_count": 0,
                "errors": [],
                "fallback_decisions": [],
            },
        }

        recursion_limit = max(15, (self.config.max_retries * 4) + 12)
        rewritten_out: str | None = None

        try:
            final_state = self.graph.invoke(
                initial_state,
                config={"recursion_limit": recursion_limit},
            )
            duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            metadata = dict(final_state.get("execution_metadata") or {})
            metadata["mode"] = "agentic"
            metadata["duration_ms"] = duration_ms
            metadata.setdefault("retrieval_strategy", self.search_tool.strategy)
            metadata.setdefault("executed_nodes", [])
            metadata.setdefault("retrieval_attempts", 0)
            metadata.setdefault("retrieved_chunk_count", 0)
            metadata.setdefault("errors", [])
            metadata.setdefault("fallback_decisions", [])

            answer = str(final_state.get("final_answer", "")).strip()
            sources = list(final_state.get("citations") or [])
            model_used = str(
                final_state.get("model_name")
                or getattr(self.generator, "model_name", "unknown")
            )
            candidate_rewritten = str(final_state.get("rewritten_query") or "").strip()
            if candidate_rewritten and candidate_rewritten != cleaned_question:
                rewritten_out = candidate_rewritten
        except GenerationError:
            duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            logger.error(
                "AgenticRAG failed during generation | strategy=%s | duration_ms=%.2f",
                self.search_tool.strategy,
                duration_ms,
            )
            raise
        except Exception as exc:
            if not self.config.fallback_to_basic_rag:
                raise
            logger.warning(
                "AgenticRAG workflow failed (%s); falling back to basic RAG pipeline.",
                type(exc).__name__,
            )
            answer, sources, model_used, rewritten_out, metadata = self._run_basic_fallback(
                question=cleaned_question,
                file_name=file_name,
                conversation_history=conversation_history,
                history_messages=history_messages,
                error_name=f"workflow:{type(exc).__name__}",
                start_time=start_time,
            )

        logger.info(
            "AgenticRAG complete | category=%s | nodes=%s | strategy=%s | attempts=%s | chunks=%s | duration_ms=%.2f | fallbacks=%s | errors=%s",
            metadata.get("query_category", "unknown"),
            metadata.get("executed_nodes", []),
            metadata.get("retrieval_strategy", self.search_tool.strategy),
            metadata.get("retrieval_attempts", 0),
            metadata.get("retrieved_chunk_count", 0),
            metadata.get("duration_ms", 0.0),
            metadata.get("fallback_decisions", []),
            metadata.get("errors", []),
        )

        response = RAGResponse(
            query=cleaned_question,
            answer=answer,
            sources=sources,
            model=model_used,
            conversation_id=active_conv_id,
            rewritten_query=rewritten_out,
            execution_metadata=metadata,
        )

        if active_conv_id is not None and self.memory_manager is not None:
            self.memory_manager.conversation_manager.save_turn(
                conversation_id=active_conv_id,
                user_message=cleaned_question,
                assistant_message=response.answer,
            )

        return response
