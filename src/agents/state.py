"""Typed LangGraph state, structured output schemas, and agentic configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.retrieval import RetrievedChunk

load_dotenv()

DEFAULT_AGENT_MAX_RETRIES = 2
DEFAULT_RAG_MODE = "basic"
SUPPORTED_RAG_MODES = ("basic", "agentic")


def _parse_non_negative_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got '{raw}'.") from exc
    if value < 0:
        raise ValueError(f"Environment variable {name} must be non-negative, got {value}.")
    return value


class QueryCategory(str, Enum):
    """Supported intent categories produced by the Query Classifier node."""

    GENERAL_CONVERSATION = "general_conversation"
    DOCUMENT_KNOWLEDGE = "document_knowledge"
    MULTI_PART_DOCUMENT = "multi_part_document"
    FOLLOW_UP = "follow_up"


class QueryClassification(BaseModel):
    """Structured output schema for query intent classification."""

    category: QueryCategory = Field(
        description=(
            "Query category: general_conversation for greetings/chitchat/general remarks "
            "not needing personal documents; document_knowledge for single-topic questions "
            "about indexed documents; multi_part_document for questions with multiple "
            "sub-questions or comparisons across documents; follow_up for context-dependent "
            "questions referencing prior conversation turns."
        )
    )
    requires_retrieval: bool = Field(
        description="True when document retrieval is required to answer accurately."
    )
    reasoning: str = Field(
        description="Brief one-sentence explanation for the classification."
    )


class ContextEvaluation(BaseModel):
    """Structured output schema for retrieved context sufficiency evaluation."""

    is_sufficient: bool = Field(
        description="True if the retrieved chunks contain enough facts to answer the query."
    )
    reason: str = Field(
        description="Short explanation of why the context is or is not sufficient."
    )
    refined_query: str | None = Field(
        default=None,
        description=(
            "If is_sufficient is False, an improved or broadened search query to try on retry; "
            "otherwise null."
        ),
    )


@dataclass(slots=True)
class AgenticRAGConfig:
    """Configuration for the Phase 7 LangGraph agentic orchestration layer."""

    max_retries: int = DEFAULT_AGENT_MAX_RETRIES
    retry_candidate_multiplier: int = 2
    model_name: str | None = None
    temperature: float = 0.0
    fallback_to_basic_rag: bool = True

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if self.retry_candidate_multiplier < 1:
            raise ValueError("retry_candidate_multiplier must be >= 1.")

    @classmethod
    def from_env(
        cls,
        max_retries: int | None = None,
        model_name: str | None = None,
        fallback_to_basic_rag: bool = True,
    ) -> AgenticRAGConfig:
        resolved_retries = (
            max_retries
            if max_retries is not None
            else _parse_non_negative_int_env("AGENT_MAX_RETRIES", DEFAULT_AGENT_MAX_RETRIES)
        )
        return cls(
            max_retries=resolved_retries,
            model_name=model_name,
            fallback_to_basic_rag=fallback_to_basic_rag,
        )


class AgenticRAGState(TypedDict, total=False):
    """Typed LangGraph workflow state carried across classification, retrieval, and generation."""

    original_query: str
    rewritten_query: str
    query_category: str
    requires_retrieval: bool
    conversation_id: str | None
    conversation_history: str
    history_messages: list[Any]
    file_name: str | None
    retrieved_chunks: list[RetrievedChunk]
    retrieval_scores: list[float]
    context_sufficient: bool
    sufficiency_reason: str
    refined_query: str | None
    can_retry: bool
    retry_count: int
    max_retries: int
    final_answer: str
    citations: list[dict[str, Any]]
    model_name: str
    execution_metadata: dict[str, Any]
