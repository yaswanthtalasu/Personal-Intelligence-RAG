"""Top-level Streamlit application coordinator."""

from __future__ import annotations

import streamlit as st

from src.ui.backend_bridge import DEFAULT_UPLOAD_DIR, list_conversations
from src.ui.chat import render_chat_interface
from src.ui.settings import UISettings, load_default_settings
from src.ui.sidebar import render_sidebar


def _ensure_initial_state() -> tuple[UISettings, str | None]:
    """Initialize Streamlit session_state defaults and resume most recent session if present."""
    if "ui_settings" not in st.session_state:
        st.session_state["ui_settings"] = load_default_settings()
    settings: UISettings = st.session_state["ui_settings"]

    if "active_conversation_id" not in st.session_state:
        try:
            existing = list_conversations(db_path=settings.memory_db_path)
            st.session_state["active_conversation_id"] = existing[0].id if existing else None
        except Exception:
            st.session_state["active_conversation_id"] = None

    return settings, st.session_state.get("active_conversation_id")


def run_app(upload_dir: str = DEFAULT_UPLOAD_DIR) -> None:
    """Render the complete Personal Intelligence RAG Streamlit interface."""
    settings, active_conv_id = _ensure_initial_state()

    updated_settings, active_conv_id, indexed_docs = render_sidebar(
        settings=settings,
        active_conversation_id=active_conv_id,
        upload_dir=upload_dir,
    )
    render_chat_interface(
        settings=updated_settings,
        active_conversation_id=active_conv_id,
        indexed_docs=indexed_docs,
    )
