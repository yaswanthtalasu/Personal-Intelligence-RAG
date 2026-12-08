"""LangGraph workflow orchestrating query classification, retrieval retries, and generation."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph

from src.agents.state import (
    AgenticRAGConfig,
    AgenticRAGState,
    ContextEvaluation,
    QueryCategory,
    QueryClassification,
)
from src.agents.tools import (
    AnswerGenerationTool,
    DocumentSearchTool,
    QueryPreparationTool,
)
from src.generation import GenerationError

logger = logging.getLogger(__name__)

DEFAULT_AGENT_MODEL = "gemini-3.5-flash-lite"

CLASSIFIER_SYSTEM_PROMPT = (
    "You classify user queries for a Personal Intelligence RAG assistant.\n"
    "Categories:\n"
    "- general_conversation: greetings, thanks, chitchat, or conversational remarks that do NOT "
    "require searching the user's indexed documents.\n"
    "- document_knowledge: single-topic factual or explanatory questions about documents.\n"
    "- multi_part_document: complex questions with multiple sub-questions, comparisons, or "
    "multiple topics requiring document retrieval.\n"
    "- follow_up: questions containing pronouns or implicit references to prior conversation turns."
)

EVALUATOR_SYSTEM_PROMPT = (
    "You evaluate whether retrieved document chunks contain sufficient factual evidence "
    "to answer the user's question.\n"
    "Be strict: if key facts required to answer the question are missing from the chunks, "
    "mark is_sufficient=false and provide a concise refined_query to broaden or focus retrieval. "
    "If the chunks contain adequate supporting information, mark is_sufficient=true and "
    "leave refined_query as null."
)

_GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you|"
    r"how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do|bye|goodbye)[!.?]*$",
    re.IGNORECASE,
)
_FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|those|these|he|she|his|her|more|elaborate)\b",
    re.IGNORECASE,
)
_MULTI_PART_PATTERN = re.compile(
    r"(\?.*\?|\b(compare|comparison|difference\s+between|both|respectively)\b)",
    re.IGNORECASE,
)


def _copy_metadata(
    state: AgenticRAGState,
    node_name: str,
) -> dict[str, Any]:
    """Return a clean copy of execution_metadata with `node_name` recorded."""
    existing = dict(state.get("execution_metadata") or {})
    executed_nodes = list(existing.get("executed_nodes") or [])
    executed_nodes.append(node_name)
    existing["executed_nodes"] = executed_nodes
    existing.setdefault("retrieval_attempts", 0)
    existing.setdefault("retrieved_chunk_count", 0)
    existing.setdefault("errors", [])
    existing.setdefault("fallback_decisions", [])
    existing["errors"] = list(existing["errors"])
    existing["fallback_decisions"] = list(existing["fallback_decisions"])
    return existing


def _resolve_gemini_client(
    explicit_client: Any | None,
    generator: Any,
) -> Any | None:
    """Reuse an injected client, generator client, or initialize from GEMINI_API_KEY."""
    if explicit_client is not None:
        return explicit_client
    gen_client = getattr(generator, "_client", None)
    if gen_client is not None and hasattr(gen_client, "models"):
        return gen_client
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def _heuristic_classify(query: str, conversation_history: str) -> QueryClassification:
    """Deterministic fallback classifier when structured LLM classification is unavailable."""
    cleaned = query.strip()
    if _GREETING_PATTERN.match(cleaned):
        return QueryClassification(
            category=QueryCategory.GENERAL_CONVERSATION,
            requires_retrieval=False,
            reasoning="Heuristic match for general conversational greeting/remark.",
        )
    if conversation_history.strip() and (
        _FOLLOW_UP_PATTERN.search(cleaned) or len(cleaned.split()) <= 6
    ):
        return QueryClassification(
            category=QueryCategory.FOLLOW_UP,
            requires_retrieval=True,
            reasoning="Heuristic match for conversational follow-up reference.",
        )
    if _MULTI_PART_PATTERN.search(cleaned):
        return QueryClassification(
            category=QueryCategory.MULTI_PART_DOCUMENT,
            requires_retrieval=True,
            reasoning="Heuristic match for multi-part or comparative question.",
        )
    return QueryClassification(
        category=QueryCategory.DOCUMENT_KNOWLEDGE,
        requires_retrieval=True,
        reasoning="Default heuristic routing to document knowledge retrieval.",
    )


def _broaden_query(query: str) -> str:
    """Strip restrictive question phrasing for a broader keyword/semantic retry."""
    cleaned = re.sub(
        r"^(what\s+is|what\s+are|where\s+is|how\s+does|explain|tell\s+me\s+about)\s+",
        "",
        query.strip(),
        flags=re.IGNORECASE,
    ).rstrip("?.").strip()
    return cleaned or query.strip()


def build_agentic_rag_graph(
    search_tool: DocumentSearchTool,
    query_prep_tool: QueryPreparationTool,
    generation_tool: AnswerGenerationTool,
    config: AgenticRAGConfig | None = None,
    llm_client: Any | None = None,
) -> Any:
    """Build and compile the Phase 7 LangGraph workflow."""
    cfg = config or AgenticRAGConfig.from_env()
    eval_model = (
        cfg.model_name
        or os.getenv("GEMINI_MODEL")
        or getattr(generation_tool.generator, "model_name", DEFAULT_AGENT_MODEL)
    )

    def classify_query(state: AgenticRAGState) -> dict[str, Any]:
        metadata = _copy_metadata(state, "classify_query")
        query = state["original_query"].strip()
        history = (state.get("conversation_history") or "").strip()

        client = _resolve_gemini_client(llm_client, generation_tool.generator)
        classification: QueryClassification | None = None

        if client is not None and hasattr(client, "models"):
            prompt = f"User Query: {query}"
            if history:
                prompt = f"Conversation History:\n{history}\n\n{prompt}"
            try:
                response = client.models.generate_content(
                    model=eval_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=CLASSIFIER_SYSTEM_PROMPT,
                        temperature=cfg.temperature,
                        response_mime_type="application/json",
                        response_json_schema=QueryClassification.model_json_schema(),
                    ),
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                classification = QueryClassification.model_validate_json(raw_text)
            except Exception as exc:
                metadata["errors"].append(f"classify_query:{type(exc).__name__}")
                metadata["fallback_decisions"].append("heuristic_query_classification")
                logger.warning(
                    "Structured query classification failed (%s); using heuristic fallback.",
                    type(exc).__name__,
                )
        else:
            metadata["fallback_decisions"].append("heuristic_query_classification")

        if classification is None:
            classification = _heuristic_classify(query, history)

        requires_retrieval = (
            False
            if classification.category == QueryCategory.GENERAL_CONVERSATION
            else True
        )
        metadata["query_category"] = classification.category.value
        metadata["requires_retrieval"] = requires_retrieval

        return {
            "query_category": classification.category.value,
            "requires_retrieval": requires_retrieval,
            "execution_metadata": metadata,
        }

    def prepare_query(state: AgenticRAGState) -> dict[str, Any]:
        metadata = _copy_metadata(state, "prepare_query")
        original = state["original_query"].strip()
        history_input = state.get("history_messages") or state.get("conversation_history") or ""

        rewrite_res = query_prep_tool.prepare(query=original, history=history_input)
        metadata["was_rewritten"] = rewrite_res.was_rewritten
        metadata["rewrite_reason"] = rewrite_res.reason

        return {
            "rewritten_query": rewrite_res.rewritten_query,
            "execution_metadata": metadata,
        }

    def retrieve(state: AgenticRAGState) -> dict[str, Any]:
        metadata = _copy_metadata(state, "retrieve")
        retry_count = int(state.get("retry_count", 0))
        base_query = (state.get("rewritten_query") or state["original_query"]).strip()
        active_query = (
            (state.get("refined_query") or "").strip() if retry_count > 0 else ""
        ) or base_query
        multiplier = 1 + (retry_count * max(1, cfg.retry_candidate_multiplier - 1))

        chunks = search_tool.search(
            query=active_query,
            file_name=state.get("file_name"),
            candidate_multiplier=multiplier,
        )
        scores = [float(c.score) for c in chunks]

        metadata["retrieval_attempts"] = int(metadata.get("retrieval_attempts", 0)) + 1
        metadata["retrieved_chunk_count"] = len(chunks)
        metadata["retrieval_strategy"] = search_tool.strategy

        return {
            "retrieved_chunks": chunks,
            "retrieval_scores": scores,
            "execution_metadata": metadata,
        }

    def evaluate_context(state: AgenticRAGState) -> dict[str, Any]:
        metadata = _copy_metadata(state, "evaluate_context")
        chunks = list(state.get("retrieved_chunks") or [])
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", cfg.max_retries))
        query = (state.get("rewritten_query") or state["original_query"]).strip()

        if not chunks:
            can_retry = retry_count < max_retries
            next_retry = retry_count + 1 if can_retry else retry_count
            next_refined = _broaden_query(query) if can_retry else None
            metadata["context_sufficient"] = False
            metadata["retry_count"] = next_retry
            if not can_retry:
                metadata["fallback_decisions"].append("max_retries_exhausted_empty_chunks")
            return {
                "context_sufficient": False,
                "sufficiency_reason": "No relevant document chunks were retrieved.",
                "can_retry": can_retry,
                "retry_count": next_retry,
                "refined_query": next_refined,
                "execution_metadata": metadata,
            }

        client = _resolve_gemini_client(llm_client, generation_tool.generator)
        evaluation: ContextEvaluation | None = None

        if client is not None and hasattr(client, "models"):
            snippet_lines = [
                f"[{idx}] {chunk.citation_label}: {chunk.text[:500]}"
                for idx, chunk in enumerate(chunks, start=1)
            ]
            eval_prompt = (
                f"Question: {query}\n\n"
                "Retrieved Chunks:\n" + "\n\n".join(snippet_lines)
            )
            try:
                response = client.models.generate_content(
                    model=eval_model,
                    contents=eval_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=EVALUATOR_SYSTEM_PROMPT,
                        temperature=cfg.temperature,
                        response_mime_type="application/json",
                        response_json_schema=ContextEvaluation.model_json_schema(),
                    ),
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                evaluation = ContextEvaluation.model_validate_json(raw_text)
            except Exception as exc:
                metadata["errors"].append(f"evaluate_context:{type(exc).__name__}")
                metadata["fallback_decisions"].append("heuristic_context_evaluation")
                logger.warning(
                    "Structured context evaluation failed (%s); assuming retrieved chunks suffice.",
                    type(exc).__name__,
                )
        else:
            metadata["fallback_decisions"].append("heuristic_context_evaluation")

        if evaluation is None:
            evaluation = ContextEvaluation(
                is_sufficient=True,
                reason="Heuristic fallback: retrieved chunks are available for grounded generation.",
                refined_query=None,
            )

        if evaluation.is_sufficient:
            metadata["context_sufficient"] = True
            metadata["retry_count"] = retry_count
            return {
                "context_sufficient": True,
                "sufficiency_reason": evaluation.reason,
                "can_retry": False,
                "retry_count": retry_count,
                "refined_query": None,
                "execution_metadata": metadata,
            }

        can_retry = retry_count < max_retries
        next_retry = retry_count + 1 if can_retry else retry_count
        next_refined = (
            ((evaluation.refined_query or "").strip() or _broaden_query(query))
            if can_retry
            else None
        )
        metadata["context_sufficient"] = False
        metadata["retry_count"] = next_retry
        if not can_retry:
            metadata["fallback_decisions"].append("max_retries_exhausted_insufficient_context")

        return {
            "context_sufficient": False,
            "sufficiency_reason": evaluation.reason,
            "can_retry": can_retry,
            "retry_count": next_retry,
            "refined_query": next_refined,
            "execution_metadata": metadata,
        }

    def generate(state: AgenticRAGState) -> dict[str, Any]:
        metadata = _copy_metadata(state, "generate")
        query_for_gen = (state.get("rewritten_query") or state["original_query"]).strip()
        chunks = list(state.get("retrieved_chunks") or [])
        history = (state.get("conversation_history") or "").strip() or None

        try:
            rag_response, used_ollama = generation_tool.generate_grounded(
                query=query_for_gen,
                contexts=chunks,
                conversation_history=history,
            )
        except GenerationError as exc:
            metadata["errors"].append(f"generate:{type(exc).__name__}")
            logger.error("Generation node failed with %s.", type(exc).__name__)
            raise

        if used_ollama:
            metadata["fallback_decisions"].append("ollama_generation_fallback")
        metadata["model"] = rag_response.model

        return {
            "final_answer": rag_response.answer,
            "citations": rag_response.sources,
            "model_name": rag_response.model,
            "execution_metadata": metadata,
        }

    def direct_response(state: AgenticRAGState) -> dict[str, Any]:
        metadata = _copy_metadata(state, "direct_response")
        history = (state.get("conversation_history") or "").strip() or None
        answer, model_used, fallback_reason = generation_tool.generate_direct(
            query=state["original_query"],
            conversation_history=history,
            llm_client=llm_client,
            model_name=eval_model,
        )
        if fallback_reason:
            metadata["fallback_decisions"].append(fallback_reason)
        metadata["model"] = model_used
        metadata["retrieval_attempts"] = 0
        metadata["retrieved_chunk_count"] = 0

        return {
            "final_answer": answer,
            "citations": [],
            "model_name": model_used,
            "execution_metadata": metadata,
        }

    def insufficient_context(state: AgenticRAGState) -> dict[str, Any]:
        metadata = _copy_metadata(state, "insufficient_context")
        metadata["fallback_decisions"].append("insufficient_context_response")
        model_used = getattr(generation_tool.generator, "model_name", eval_model)
        metadata["model"] = model_used
        return {
            "final_answer": (
                "I could not find enough relevant information in your indexed documents "
                "to answer that question accurately."
            ),
            "citations": [],
            "model_name": model_used,
            "execution_metadata": metadata,
        }

    def route_after_classify(state: AgenticRAGState) -> str:
        category = state.get("query_category")
        if category == QueryCategory.GENERAL_CONVERSATION.value or not state.get(
            "requires_retrieval", True
        ):
            return "direct_response"
        return "prepare_query"

    def route_after_evaluate(state: AgenticRAGState) -> str:
        if state.get("context_sufficient"):
            return "generate"
        if state.get("can_retry"):
            return "retrieve"
        return "insufficient_context"

    graph = StateGraph(AgenticRAGState)
    graph.add_node("classify_query", classify_query)
    graph.add_node("prepare_query", prepare_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("evaluate_context", evaluate_context)
    graph.add_node("generate", generate)
    graph.add_node("direct_response", direct_response)
    graph.add_node("insufficient_context", insufficient_context)

    graph.add_edge(START, "classify_query")
    graph.add_conditional_edges(
        "classify_query",
        route_after_classify,
        {
            "direct_response": "direct_response",
            "prepare_query": "prepare_query",
        },
    )
    graph.add_edge("prepare_query", "retrieve")
    graph.add_edge("retrieve", "evaluate_context")
    graph.add_conditional_edges(
        "evaluate_context",
        route_after_evaluate,
        {
            "generate": "generate",
            "retrieve": "retrieve",
            "insufficient_context": "insufficient_context",
        },
    )
    graph.add_edge("generate", END)
    graph.add_edge("direct_response", END)
    graph.add_edge("insufficient_context", END)

    return graph.compile()
