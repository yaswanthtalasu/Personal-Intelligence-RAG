"""Reusable Streamlit components for displaying source citations and agent execution info."""

from __future__ import annotations

from typing import Any, Sequence

import streamlit as st


def render_citations(
    sources: Sequence[dict[str, Any]],
    key_prefix: str = "",
) -> None:
    """Render expandable source citations with filename, page number, score, and snippet."""
    if not sources:
        return

    st.caption(f"Sources ({len(sources)})")
    for pos, src in enumerate(sources):
        index = src.get("index", pos + 1)
        file_name = str(src.get("file_name") or src.get("label") or "unknown")
        page_number = src.get("page_number")
        score = float(src.get("score", 0.0))
        snippet = str(src.get("text") or "").strip()

        location = f"{file_name} — Page {page_number}" if page_number is not None else file_name
        header = f"[{index}] {location} (score: {score:.4f})"

        with st.expander(header, expanded=False):
            meta_parts = [f"**File:** `{file_name}`"]
            if page_number is not None:
                meta_parts.append(f"**Page:** {page_number}")
            meta_parts.append(f"**Score:** `{score:.4f}`")
            st.markdown(" | ".join(meta_parts))
            if snippet:
                st.markdown(f"> {snippet}")
            else:
                st.caption("No snippet preview available.")


def render_agent_execution(execution_metadata: dict[str, Any] | None) -> None:
    """Render operational LangGraph execution details without exposing private reasoning."""
    if not execution_metadata:
        return

    category = str(execution_metadata.get("query_category") or "n/a")
    nodes = execution_metadata.get("executed_nodes") or []
    attempts = int(execution_metadata.get("retrieval_attempts", 0))
    chunk_count = int(execution_metadata.get("retrieved_chunk_count", 0))
    strategy = str(execution_metadata.get("retrieval_strategy") or "n/a")
    duration_ms = execution_metadata.get("duration_ms")
    context_sufficient = execution_metadata.get("context_sufficient")
    fallbacks = execution_metadata.get("fallback_decisions") or []

    if context_sufficient is True:
        eval_status = "Sufficient"
    elif context_sufficient is False:
        eval_status = "Insufficient"
    else:
        eval_status = "Skipped (Direct Response)" if attempts == 0 else "N/A"

    with st.expander("Agent Execution Details", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Query Class", category)
        col2.metric("Retrieval Attempts", attempts)
        col3.metric("Retrieved Chunks", chunk_count)
        col4.metric("Context Eval", eval_status)

        details = [f"**Strategy:** `{strategy}`"]
        if nodes:
            details.append("**Workflow:** " + " → ".join(f"`{n}`" for n in nodes))
        if duration_ms is not None:
            details.append(f"**Duration:** `{duration_ms} ms`")
        if fallbacks:
            details.append(
                "**Fallbacks:** " + ", ".join(f"`{f}`" for f in fallbacks)
            )
        st.markdown("  \n".join(details))
