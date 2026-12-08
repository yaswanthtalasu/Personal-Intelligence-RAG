"""Streamlit frontend package for Personal Intelligence RAG."""

from src.ui.app import run_app
from src.ui.backend_bridge import (
    create_conversation,
    delete_conversation,
    delete_indexed_document,
    ingest_uploaded_files,
    list_conversations,
    list_indexed_documents,
    load_conversation_messages,
    run_rag_query,
    sanitize_error_message,
)
from src.ui.chat import render_chat_interface
from src.ui.citations import render_agent_execution, render_citations
from src.ui.documents import render_document_manager
from src.ui.settings import UISettings, load_default_settings, render_settings_panel, validate_settings
from src.ui.sidebar import render_sidebar

__all__ = [
    "UISettings",
    "create_conversation",
    "delete_conversation",
    "delete_indexed_document",
    "ingest_uploaded_files",
    "list_conversations",
    "list_indexed_documents",
    "load_conversation_messages",
    "load_default_settings",
    "render_agent_execution",
    "render_chat_interface",
    "render_citations",
    "render_document_manager",
    "render_settings_panel",
    "render_sidebar",
    "run_app",
    "run_rag_query",
    "sanitize_error_message",
    "validate_settings",
]
