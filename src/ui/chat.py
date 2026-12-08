"""Reusable Streamlit main chat interface with welcome state, bubbles, and citations."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ui.backend_bridge import (
    create_conversation,
    delete_conversation,
    load_conversation_messages,
    run_rag_query,
    sanitize_error_message,
)
from src.ui.citations import render_agent_execution, render_citations
from src.ui.settings import UISettings, validate_settings


def _render_welcome_screen(settings: UISettings, doc_count: int) -> None:
    """Render a clean onboarding view when the active conversation has no messages."""
    mode_label = "Agentic RAG (LangGraph)" if settings.rag_mode == "agentic" else "Basic RAG"
    st.info(
        f"**Welcome to Personal Intelligence RAG**\n\n"
        f"- **Mode:** {mode_label} · **Strategy:** `{settings.retrieval_strategy}` · "
        f"**Model:** `{settings.model_name}` ({settings.provider})\n"
        f"- **Indexed Documents:** {doc_count}\n\n"
        "Upload PDF, TXT, or DOCX documents in the sidebar, or ask a question below to get "
        "grounded answers with verifiable source citations."
    )


def render_chat_interface(
    settings: UISettings,
    active_conversation_id: str | None,
    indexed_docs: list[dict[str, Any]],
    reranker: Any | None = None,
) -> None:
    """Render the main chat timeline, clear button, citations, and chat input."""
    header_col, action_col = st.columns([4, 1])
    mode_badge = "Agentic RAG" if settings.rag_mode == "agentic" else "Basic RAG"
    short_id = active_conversation_id[:8] if active_conversation_id else "New Session"
    header_col.markdown(f"### Chat · `{mode_badge}` · `{short_id}`")

    if action_col.button(
        "Clear Chat",
        key="btn_clear_conversation",
        use_container_width=True,
        disabled=active_conversation_id is None,
    ):
        if active_conversation_id is not None:
            try:
                delete_conversation(active_conversation_id, db_path=settings.memory_db_path)
                turn_meta = st.session_state.get("turn_metadata", {})
                turn_meta.pop(active_conversation_id, None)
                replacement = create_conversation(db_path=settings.memory_db_path)
                st.session_state["active_conversation_id"] = replacement.id
                st.rerun()
            except Exception as exc:
                st.error(f"Could not clear conversation: {sanitize_error_message(exc)}")

    messages = []
    if active_conversation_id is not None:
        try:
            messages = load_conversation_messages(
                conversation_id=active_conversation_id,
                db_path=settings.memory_db_path,
            )
        except Exception:
            st.session_state["active_conversation_id"] = None
            active_conversation_id = None
            messages = []

    turn_metadata_store: dict[str, dict[int, dict[str, Any]]] = st.session_state.setdefault(
        "turn_metadata", {}
    )
    conv_turn_meta = turn_metadata_store.get(active_conversation_id or "", {})

    if not messages:
        _render_welcome_screen(settings, doc_count=len(indexed_docs))
    else:
        assistant_turn_idx = 0
        for idx, msg in enumerate(messages):
            with st.chat_message(msg.role):
                st.markdown(msg.content)
                if msg.role == "assistant":
                    meta = conv_turn_meta.get(assistant_turn_idx) or conv_turn_meta.get(idx)
                    if meta:
                        if meta.get("rewritten_query"):
                            st.caption(f"Rewritten search query: *{meta['rewritten_query']}*")
                        render_citations(
                            meta.get("sources") or [],
                            key_prefix=f"hist_{idx}",
                        )
                        if settings.rag_mode == "agentic" and settings.show_agent_trace:
                            render_agent_execution(meta.get("execution_metadata"))
                    assistant_turn_idx += 1

    prompt = st.chat_input("Ask a question about your documents...", key="ui_chat_input")
    if not prompt or not prompt.strip():
        return

    validation_errors = validate_settings(settings)
    if validation_errors:
        st.error("Please fix configuration errors in the sidebar: " + " ".join(validation_errors))
        return

    cleaned_prompt = prompt.strip()
    if active_conversation_id is None:
        try:
            created = create_conversation(db_path=settings.memory_db_path)
            active_conversation_id = created.id
            st.session_state["active_conversation_id"] = active_conversation_id
        except Exception as exc:
            st.error(f"Failed to start conversation: {sanitize_error_message(exc)}")
            return

    with st.chat_message("user"):
        st.markdown(cleaned_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer..."):
            try:
                response = run_rag_query(
                    question=cleaned_prompt,
                    storage_path=settings.storage_path,
                    collection_name=settings.collection_name,
                    retrieval_strategy=settings.retrieval_strategy,
                    top_k=settings.top_k,
                    score_threshold=(
                        settings.score_threshold if settings.use_score_threshold else None
                    ),
                    file_name=settings.file_filter,
                    provider=settings.provider,
                    model_name=settings.model_name,
                    fallback_to_ollama=settings.fallback_to_ollama,
                    conversation_id=active_conversation_id,
                    memory_db_path=settings.memory_db_path,
                    enable_query_rewriting=settings.enable_query_rewriting,
                    max_memory_messages=settings.max_memory_messages,
                    max_memory_tokens=settings.max_memory_tokens,
                    rag_mode=settings.rag_mode,
                    max_retries=settings.max_retries,
                    reranker=reranker,
                )
            except Exception as exc:
                st.error(f"Generation error: {sanitize_error_message(exc)}")
                return

        st.markdown(response.answer)
        if response.rewritten_query:
            st.caption(f"Rewritten search query: *{response.rewritten_query}*")
        render_citations(response.sources, key_prefix="latest")
        if settings.rag_mode == "agentic" and settings.show_agent_trace:
            render_agent_execution(response.execution_metadata)

        # Persist UI metadata (citations & execution trace) for this session turn.
        assistant_ordinal = sum(1 for m in messages if m.role == "assistant")
        conv_meta = turn_metadata_store.setdefault(active_conversation_id, {})
        conv_meta[assistant_ordinal] = {
            "sources": response.sources,
            "rewritten_query": response.rewritten_query,
            "execution_metadata": response.execution_metadata,
        }
        st.rerun()
