"""Unit and AppTest integration tests for Phase 9: Streamlit Frontend."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from src.database import DEFAULT_COLLECTION_NAME, QdrantVectorStore
from src.generation import GenerationError, RAGResponse
from src.memory import ConversationManager
from src.ui.backend_bridge import (
    delete_indexed_document,
    ingest_uploaded_files,
    list_indexed_documents,
    sanitize_error_message,
)
from src.ui.settings import UISettings, validate_settings

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _configure_isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    qdrant_dir = tmp_path / "qdrant_storage"
    db_path = tmp_path / "conversations.db"
    monkeypatch.setenv("CONVERSATION_DB_PATH", str(db_path))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeSecretKey12345678901234567890")
    monkeypatch.setattr("src.ui.settings.DEFAULT_STORAGE_PATH", str(qdrant_dir))
    monkeypatch.setattr("src.ui.backend_bridge.DEFAULT_STORAGE_PATH", str(qdrant_dir))
    return qdrant_dir, db_path


def test_app_startup_renders_welcome_and_sidebar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Application starts cleanly, renders welcome screen, sidebar branding, and settings."""
    _configure_isolated_env(monkeypatch, tmp_path)

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    assert not at.exception
    assert any("Personal Intelligence RAG" in md.value for md in at.sidebar.markdown)
    assert any("Welcome to Personal Intelligence RAG" in info.value for info in at.info)
    assert len(at.chat_input) == 1


def test_document_upload_ingestion_duplicate_prevention_and_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uploaded TXT/DOCX/PDF files ingest cleanly, prevent duplicates, and delete from Qdrant."""
    qdrant_dir = tmp_path / "qdrant"
    upload_dir = tmp_path / "uploads"

    mock_embedder = MagicMock()
    mock_embedder.embed_texts.side_effect = lambda texts: [[0.5, 0.5, 0.0] for _ in texts]
    monkeypatch.setattr(
        "main.LocalOllamaEmbedder",
        lambda: mock_embedder,
    )

    fake_txt = SimpleNamespace(
        name="notes.txt",
        getvalue=lambda: b"Personal Intelligence RAG indexes local documents into Qdrant.",
    )
    fake_bad = SimpleNamespace(
        name="malware.exe",
        getvalue=lambda: b"MZ...",
    )

    progress_events: list[tuple[int, int, str]] = []
    first_results = ingest_uploaded_files(
        uploaded_files=[fake_txt, fake_bad],
        upload_dir=upload_dir,
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        progress_callback=lambda c, t, n: progress_events.append((c, t, n)),
    )
    assert len(progress_events) == 2
    assert first_results[0]["status"] == "indexed"
    assert first_results[0]["chunks_indexed"] >= 1
    assert first_results[1]["status"] == "error"
    assert "Unsupported file type" in first_results[1]["message"]

    # Duplicate content under a different filename must be skipped.
    duplicate_txt = SimpleNamespace(
        name="notes_copy.txt",
        getvalue=lambda: b"Personal Intelligence RAG indexes local documents into Qdrant.",
    )
    dup_results = ingest_uploaded_files(
        uploaded_files=[duplicate_txt],
        upload_dir=upload_dir,
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )
    assert dup_results[0]["status"] == "skipped"
    assert "duplicate" in dup_results[0]["message"].lower()

    # Verify Qdrant listing and deletion cleanup.
    docs = list_indexed_documents(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME)
    assert len(docs) == 1
    assert docs[0]["file_name"] == "notes.txt"
    assert docs[0]["file_type"] == "txt"
    assert docs[0]["chunk_count"] >= 1

    delete_indexed_document(
        file_path=docs[0]["file_path"],
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )
    assert list_indexed_documents(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) == []


def test_chat_basic_and_agentic_modes_with_citations_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat supports Basic & Agentic modes, citations, markdown/code, and SQLite persistence."""
    qdrant_dir, db_path = _configure_isolated_env(monkeypatch, tmp_path)

    def fake_answer_question(**kwargs) -> RAGResponse:
        conv_id = kwargs["conversation_id"]
        question = kwargs["question"]
        rag_mode = kwargs.get("rag_mode", "basic")
        answer = (
            f"[{rag_mode}] Answer for: {question} [1]\n\n"
            "```python\nprint('grounded')\n```"
        )
        with ConversationManager(db_path=kwargs["memory_db_path"]) as mgr:
            mgr.get_or_create_conversation(conv_id)
            mgr.save_turn(conv_id, question, answer)

        exec_meta = (
            {
                "query_category": "document_knowledge",
                "executed_nodes": ["classify_query", "prepare_query", "retrieve", "evaluate_context", "generate"],
                "retrieval_strategy": kwargs.get("retrieval_strategy", "hybrid+rerank"),
                "retrieval_attempts": 1,
                "retrieved_chunk_count": 1,
                "context_sufficient": True,
                "duration_ms": 42.5,
                "fallback_decisions": [],
            }
            if rag_mode == "agentic"
            else None
        )
        return RAGResponse(
            query=question,
            answer=answer,
            sources=[
                {
                    "index": 1,
                    "label": "arch.pdf (page 2)",
                    "score": 0.9412,
                    "file_name": "arch.pdf",
                    "page_number": 2,
                    "chunk_index": 0,
                    "text": "Qdrant Local Mode stores vectors on disk.",
                }
            ],
            model="gemini-3.5-flash-lite",
            conversation_id=conv_id,
            rewritten_query=None,
            execution_metadata=exec_meta,
        )

    monkeypatch.setattr("src.ui.backend_bridge.answer_question", fake_answer_question)

    # 1. Start app in Basic mode and submit a question.
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    at.sidebar.radio(key="ui_rag_mode").set_value("basic").run(timeout=15)
    at.chat_input[0].set_value("How are vectors stored?").run(timeout=15)

    assert not at.exception
    assert len(at.chat_message) == 2
    assert "[basic] Answer for: How are vectors stored? [1]" in at.chat_message[1].markdown[0].value

    # Verify expandable source citation details (filename, page, score, snippet).
    citation_expanders = [e for e in at.expander if "arch.pdf" in e.label]
    assert len(citation_expanders) == 1
    assert "Page 2" in citation_expanders[0].label
    assert "0.9412" in citation_expanders[0].label
    assert any("Qdrant Local Mode stores vectors on disk." in m.value for m in citation_expanders[0].markdown)

    # 2. Switch to Agentic RAG mode and submit another question.
    at.sidebar.radio(key="ui_rag_mode").set_value("agentic").run(timeout=15)
    at.chat_input[0].set_value("What is the architecture?").run(timeout=15)

    assert not at.exception
    assert len(at.chat_message) == 4
    agent_expanders = [e for e in at.expander if e.label == "Agent Execution Details"]
    assert len(agent_expanders) == 1
    assert any(m.value == "document_knowledge" for m in agent_expanders[0].metric)

    # 3. Simulate app restart by loading a fresh AppTest against the same SQLite DB.
    restarted = AppTest.from_file(APP_PATH)
    restarted.run(timeout=15)
    assert not restarted.exception
    assert len(restarted.chat_message) == 4
    assert "How are vectors stored?" in restarted.chat_message[0].markdown[0].value

    # 4. Clear Chat resets the active session cleanly.
    restarted.button(key="btn_clear_conversation").click().run(timeout=15)
    assert not restarted.exception
    assert len(restarted.chat_message) == 0


def test_sidebar_document_deletion_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UI deletes indexed documents via Qdrant and shows sanitized errors on API failure."""
    qdrant_dir, _ = _configure_isolated_env(monkeypatch, tmp_path)

    with QdrantVectorStore(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
        store.upsert_chunks(
            texts=["Indexed sample text for UI deletion test."],
            embeddings=[[1.0, 0.0, 0.0]],
            metadatas=[
                {
                    "file_name": "sample_ui.txt",
                    "file_path": str((tmp_path / "sample_ui.txt").resolve()),
                    "file_type": "txt",
                    "file_hash": "abc12345def",
                    "page_number": None,
                    "chunk_index": 0,
                }
            ],
        )

    def failing_answer(**kwargs) -> RAGResponse:
        raise GenerationError("Gemini failed using key AIzaFakeSecretKey12345678901234567890")

    monkeypatch.setattr("src.ui.backend_bridge.answer_question", failing_answer)

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception

    # Document appears in sidebar and deletes cleanly.
    del_buttons = [b for b in at.sidebar.button if b.key and b.key.startswith("btn_delete_doc_")]
    assert len(del_buttons) == 1
    del_buttons[0].click().run(timeout=15)
    assert list_indexed_documents(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) == []

    # Error handling redacts API keys in UI error messages.
    at.chat_input[0].set_value("Trigger error").run(timeout=15)
    assert not at.exception
    assert len(at.error) >= 1
    assert "[REDACTED_KEY]" in at.error[0].value
    assert "AIzaFakeSecretKey" not in at.error[0].value


def test_ui_settings_validation_and_error_sanitization() -> None:
    """validate_settings flags invalid inputs and sanitize_error_message redacts keys."""
    bad_settings = UISettings(
        retrieval_strategy="invalid",
        top_k=0,
        use_score_threshold=True,
        score_threshold=1.5,
        provider="unknown",
        model_name="   ",
        rag_mode="wrong",
        max_retries=10,
        max_memory_messages=-1,
        max_memory_tokens=10,
    )
    errors = validate_settings(bad_settings)
    assert len(errors) == 9
    assert "[REDACTED_KEY]" in sanitize_error_message(
        RuntimeError("Bad key AIzaABCDEFGHIJKLMNOPQRSTUVWXYZ12345")
    )
