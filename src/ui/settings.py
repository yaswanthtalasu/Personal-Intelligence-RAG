"""UI configuration dataclass, validation, and Streamlit settings controls."""

from __future__ import annotations

import os
from dataclasses import dataclass

import streamlit as st
from dotenv import load_dotenv

from src.agents import DEFAULT_AGENT_MAX_RETRIES, DEFAULT_RAG_MODE, SUPPORTED_RAG_MODES
from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH
from src.generation import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GENERATION_PROVIDER,
    SUPPORTED_PROVIDERS,
)
from src.memory import (
    DEFAULT_CONVERSATION_DB_PATH,
    DEFAULT_ENABLE_QUERY_REWRITING,
    DEFAULT_MAX_MEMORY_TOKENS,
    DEFAULT_MAX_MESSAGES,
    parse_bool_env,
)
from src.retrieval import (
    DEFAULT_TOP_K,
    STRATEGY_HYBRID_RERANK,
    SUPPORTED_RETRIEVAL_STRATEGIES,
)

load_dotenv()


def _safe_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(slots=True)
class UISettings:
    """Validated user-configurable settings for retrieval, generation, agent, and memory."""

    retrieval_strategy: str = STRATEGY_HYBRID_RERANK
    top_k: int = DEFAULT_TOP_K
    use_score_threshold: bool = False
    score_threshold: float = 0.35
    provider: str = DEFAULT_GENERATION_PROVIDER
    model_name: str = DEFAULT_GEMINI_MODEL
    fallback_to_ollama: bool = False
    rag_mode: str = DEFAULT_RAG_MODE
    max_retries: int = DEFAULT_AGENT_MAX_RETRIES
    show_agent_trace: bool = True
    max_memory_messages: int = DEFAULT_MAX_MESSAGES
    max_memory_tokens: int = DEFAULT_MAX_MEMORY_TOKENS
    enable_query_rewriting: bool = DEFAULT_ENABLE_QUERY_REWRITING
    file_filter: str | None = None
    storage_path: str = DEFAULT_STORAGE_PATH
    collection_name: str = DEFAULT_COLLECTION_NAME
    memory_db_path: str = DEFAULT_CONVERSATION_DB_PATH


def load_default_settings() -> UISettings:
    """Build UISettings populated from environment variables and backend defaults."""
    provider = os.getenv("GENERATION_PROVIDER", DEFAULT_GENERATION_PROVIDER).strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        provider = DEFAULT_GENERATION_PROVIDER

    default_model = (
        os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        if provider == "gemini"
        else os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL)
    )
    strategy = os.getenv("RETRIEVAL_STRATEGY", STRATEGY_HYBRID_RERANK).strip().lower()
    if strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
        strategy = STRATEGY_HYBRID_RERANK

    rag_mode = os.getenv("RAG_MODE", DEFAULT_RAG_MODE).strip().lower()
    if rag_mode not in SUPPORTED_RAG_MODES:
        rag_mode = DEFAULT_RAG_MODE

    try:
        rewrite_enabled = parse_bool_env(
            "ENABLE_QUERY_REWRITING", DEFAULT_ENABLE_QUERY_REWRITING
        )
    except ValueError:
        rewrite_enabled = DEFAULT_ENABLE_QUERY_REWRITING

    return UISettings(
        retrieval_strategy=strategy,
        top_k=DEFAULT_TOP_K,
        provider=provider,
        model_name=default_model,
        rag_mode=rag_mode,
        max_retries=max(0, _safe_int_env("AGENT_MAX_RETRIES", DEFAULT_AGENT_MAX_RETRIES)),
        max_memory_messages=max(
            0, _safe_int_env("MEMORY_MAX_MESSAGES", DEFAULT_MAX_MESSAGES)
        ),
        max_memory_tokens=max(
            100, _safe_int_env("MEMORY_MAX_TOKENS", DEFAULT_MAX_MEMORY_TOKENS)
        ),
        enable_query_rewriting=rewrite_enabled,
        storage_path=DEFAULT_STORAGE_PATH,
        collection_name=DEFAULT_COLLECTION_NAME,
        memory_db_path=os.getenv("CONVERSATION_DB_PATH", DEFAULT_CONVERSATION_DB_PATH).strip()
        or DEFAULT_CONVERSATION_DB_PATH,
    )


def validate_settings(settings: UISettings) -> list[str]:
    """Validate UI settings against backend constraints and return any error messages."""
    errors: list[str] = []
    if settings.retrieval_strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
        errors.append(
            f"Invalid retrieval strategy '{settings.retrieval_strategy}'. "
            f"Choose from: {', '.join(SUPPORTED_RETRIEVAL_STRATEGIES)}."
        )
    if settings.top_k < 1 or settings.top_k > 25:
        errors.append("Top-K must be between 1 and 25.")
    if settings.use_score_threshold and not (0.0 <= settings.score_threshold <= 1.0):
        errors.append("Score threshold must be between 0.0 and 1.0.")
    if settings.provider not in SUPPORTED_PROVIDERS:
        errors.append(
            f"Invalid provider '{settings.provider}'. "
            f"Choose from: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    if not settings.model_name.strip():
        errors.append("Model name cannot be empty.")
    if settings.rag_mode not in SUPPORTED_RAG_MODES:
        errors.append(
            f"Invalid RAG mode '{settings.rag_mode}'. "
            f"Choose from: {', '.join(SUPPORTED_RAG_MODES)}."
        )
    if settings.max_retries < 0 or settings.max_retries > 5:
        errors.append("Agent max retries must be between 0 and 5.")
    if settings.max_memory_messages < 0 or settings.max_memory_messages > 50:
        errors.append("Max memory messages must be between 0 and 50.")
    if settings.max_memory_tokens < 100 or settings.max_memory_tokens > 16000:
        errors.append("Max memory tokens must be between 100 and 16000.")
    return errors


def render_settings_panel(
    current: UISettings,
    available_files: list[str] | None = None,
) -> UISettings:
    """Render sidebar settings controls for mode, retrieval, model, and memory."""
    with st.expander("Agent & RAG Mode", expanded=True):
        rag_mode = st.radio(
            "Orchestration Mode",
            options=list(SUPPORTED_RAG_MODES),
            index=list(SUPPORTED_RAG_MODES).index(
                current.rag_mode if current.rag_mode in SUPPORTED_RAG_MODES else DEFAULT_RAG_MODE
            ),
            format_func=lambda m: "Agentic RAG (LangGraph)" if m == "agentic" else "Basic RAG (Linear)",
            key="ui_rag_mode",
            help="Basic RAG runs linear retrieval + generation. Agentic RAG classifies, evaluates sufficiency, and retries if needed.",
        )
        max_retries = current.max_retries
        show_agent_trace = current.show_agent_trace
        if rag_mode == "agentic":
            max_retries = int(
                st.number_input(
                    "Max Retrieval Retries",
                    min_value=0,
                    max_value=5,
                    value=int(current.max_retries),
                    step=1,
                    key="ui_max_retries",
                )
            )
            show_agent_trace = st.checkbox(
                "Show Agent Execution Info",
                value=current.show_agent_trace,
                key="ui_show_agent_trace",
            )

    with st.expander("Retrieval Settings", expanded=False):
        retrieval_strategy = st.selectbox(
            "Retrieval Strategy",
            options=list(SUPPORTED_RETRIEVAL_STRATEGIES),
            index=list(SUPPORTED_RETRIEVAL_STRATEGIES).index(
                current.retrieval_strategy
                if current.retrieval_strategy in SUPPORTED_RETRIEVAL_STRATEGIES
                else STRATEGY_HYBRID_RERANK
            ),
            key="ui_retrieval_strategy",
        )
        top_k = int(
            st.slider(
                "Top-K Chunks",
                min_value=1,
                max_value=15,
                value=min(15, max(1, int(current.top_k))),
                key="ui_top_k",
            )
        )
        use_score_threshold = st.checkbox(
            "Apply Dense Score Threshold",
            value=current.use_score_threshold,
            key="ui_use_score_threshold",
        )
        score_threshold = float(current.score_threshold)
        if use_score_threshold:
            score_threshold = float(
                st.slider(
                    "Minimum Cosine Score",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(current.score_threshold),
                    step=0.05,
                    key="ui_score_threshold",
                )
            )

        file_options = ["All Indexed Documents"] + sorted(set(available_files or []))
        current_file_label = (
            current.file_filter
            if current.file_filter and current.file_filter in file_options
            else "All Indexed Documents"
        )
        selected_file = st.selectbox(
            "Filter by Document",
            options=file_options,
            index=file_options.index(current_file_label),
            key="ui_file_filter",
        )
        file_filter = None if selected_file == "All Indexed Documents" else selected_file

    with st.expander("Model & Provider", expanded=False):
        provider = st.selectbox(
            "Generation Provider",
            options=list(SUPPORTED_PROVIDERS),
            index=list(SUPPORTED_PROVIDERS).index(
                current.provider if current.provider in SUPPORTED_PROVIDERS else DEFAULT_GENERATION_PROVIDER
            ),
            key="ui_provider",
        )
        suggested_default = (
            os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
            if provider == "gemini"
            else os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL)
        )
        model_default = (
            current.model_name
            if current.provider == provider and current.model_name.strip()
            else suggested_default
        )
        model_name = st.text_input(
            "Model Name",
            value=model_default,
            key=f"ui_model_name_{provider}",
        ).strip()
        fallback_to_ollama = st.checkbox(
            "Fallback to Local Ollama on Gemini Error",
            value=current.fallback_to_ollama,
            key="ui_fallback_ollama",
            disabled=(provider == "ollama"),
        )

    with st.expander("Memory Settings", expanded=False):
        max_memory_messages = int(
            st.slider(
                "Max History Messages",
                min_value=0,
                max_value=30,
                value=min(30, max(0, int(current.max_memory_messages))),
                step=2,
                key="ui_max_memory_messages",
            )
        )
        max_memory_tokens = int(
            st.slider(
                "Max Memory Tokens",
                min_value=200,
                max_value=4000,
                value=min(4000, max(200, int(current.max_memory_tokens))),
                step=100,
                key="ui_max_memory_tokens",
            )
        )
        enable_query_rewriting = st.checkbox(
            "Enable Follow-up Query Rewriting",
            value=current.enable_query_rewriting,
            key="ui_enable_query_rewriting",
        )

    return UISettings(
        retrieval_strategy=retrieval_strategy,
        top_k=top_k,
        use_score_threshold=use_score_threshold,
        score_threshold=score_threshold,
        provider=provider,
        model_name=model_name or suggested_default,
        fallback_to_ollama=fallback_to_ollama if provider != "ollama" else False,
        rag_mode=rag_mode,
        max_retries=max_retries,
        show_agent_trace=show_agent_trace,
        max_memory_messages=max_memory_messages,
        max_memory_tokens=max_memory_tokens,
        enable_query_rewriting=enable_query_rewriting,
        file_filter=file_filter,
        storage_path=current.storage_path,
        collection_name=current.collection_name,
        memory_db_path=current.memory_db_path,
    )
