"""Reusable Streamlit sidebar containing branding, conversations, docs, and settings."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ui.backend_bridge import (
    DEFAULT_UPLOAD_DIR,
    create_conversation,
    delete_conversation,
    list_conversations,
    sanitize_error_message,
)
from src.ui.documents import render_document_manager
from src.ui.settings import UISettings, render_settings_panel, validate_settings


def render_sidebar(
    settings: UISettings,
    active_conversation_id: str | None,
    upload_dir: str = DEFAULT_UPLOAD_DIR,
) -> tuple[UISettings, str | None, list[dict[str, Any]]]:
    """Render sidebar navigation, conversations, document manager, and settings.

    Returns (updated_settings, active_conversation_id, indexed_documents).
    """
    with st.sidebar:
        st.markdown("## 🧠 Personal Intelligence RAG")
        st.caption("Local Qdrant · Hybrid Rerank · Gemini · LangGraph")

        if st.button(
            "➕ New Conversation",
            key="btn_new_conversation",
            use_container_width=True,
            type="primary",
        ):
            try:
                created = create_conversation(db_path=settings.memory_db_path)
                active_conversation_id = created.id
                st.session_state["active_conversation_id"] = created.id
                st.rerun()
            except Exception as exc:
                st.error(f"Could not create conversation: {sanitize_error_message(exc)}")

        st.markdown("### Conversations")
        try:
            conversations = list_conversations(db_path=settings.memory_db_path)
        except Exception as exc:
            st.error(f"Failed to load conversations: {sanitize_error_message(exc)}")
            conversations = []

        if not conversations:
            st.caption("No saved conversations yet.")
        else:
            for conv in conversations:
                is_active = conv.id == active_conversation_id
                title = conv.title or f"Session {conv.id[:8]}"
                display_title = f"▶ {title}" if is_active else title
                col_sel, col_del = st.columns([4, 1])

                if col_sel.button(
                    f"{display_title} ({conv.message_count})",
                    key=f"btn_select_conv_{conv.id}",
                    use_container_width=True,
                ):
                    st.session_state["active_conversation_id"] = conv.id
                    active_conversation_id = conv.id
                    st.rerun()

                if col_del.button(
                    "✕",
                    key=f"btn_delete_conv_{conv.id}",
                    help="Delete conversation",
                ):
                    try:
                        delete_conversation(conv.id, db_path=settings.memory_db_path)
                        turn_meta = st.session_state.get("turn_metadata", {})
                        turn_meta.pop(conv.id, None)
                        if is_active:
                            st.session_state["active_conversation_id"] = None
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {sanitize_error_message(exc)}")

        st.markdown("---")
        indexed_docs = render_document_manager(
            storage_path=settings.storage_path,
            collection_name=settings.collection_name,
            upload_dir=upload_dir,
        )

        st.markdown("---")
        available_files = [str(doc["file_name"]) for doc in indexed_docs]
        updated_settings = render_settings_panel(settings, available_files=available_files)
        st.session_state["ui_settings"] = updated_settings

        validation_errors = validate_settings(updated_settings)
        for err in validation_errors:
            st.warning(err)

        return updated_settings, active_conversation_id, indexed_docs
