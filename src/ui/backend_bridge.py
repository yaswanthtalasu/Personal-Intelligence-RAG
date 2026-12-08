"""Thin adapter layer connecting Streamlit UI components to existing backend services."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Callable, Sequence

from main import answer_question, ingest_path
from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH, QdrantVectorStore
from src.generation import RAGResponse
from src.ingestion.loader import SUPPORTED_EXTENSIONS
from src.memory import ConversationManager, ConversationRecord, MessageRecord

DEFAULT_UPLOAD_DIR = "./data/documents"

_SECRET_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,})")


def sanitize_error_message(exc: Exception) -> str:
    """Return a user-safe error string with API keys or secret tokens redacted."""
    raw = str(exc).strip() or type(exc).__name__
    return _SECRET_PATTERN.sub("[REDACTED_KEY]", raw)


def list_indexed_documents(
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """List indexed documents and aggregated metadata from Qdrant."""
    with QdrantVectorStore(storage_path=storage_path, collection_name=collection_name) as store:
        return store.list_documents()


def count_indexed_chunks(
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """Return the total number of chunks currently stored in Qdrant."""
    with QdrantVectorStore(storage_path=storage_path, collection_name=collection_name) as store:
        return store.count_points()


def delete_indexed_document(
    file_path: str,
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Delete all vector chunks belonging to `file_path` from Qdrant."""
    with QdrantVectorStore(storage_path=storage_path, collection_name=collection_name) as store:
        store.delete_document(file_path=file_path)


def ingest_uploaded_files(
    uploaded_files: Sequence[Any],
    upload_dir: str | Path = DEFAULT_UPLOAD_DIR,
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Save and ingest uploaded PDF/TXT/DOCX files while preventing duplicate indexing."""
    target_dir = Path(upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    total = len(uploaded_files)

    for idx, uploaded in enumerate(uploaded_files, start=1):
        safe_name = Path(str(getattr(uploaded, "name", f"document_{idx}"))).name
        if progress_callback is not None:
            progress_callback(idx, total, safe_name)

        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            results.append(
                {
                    "file_name": safe_name,
                    "status": "error",
                    "chunks_indexed": 0,
                    "message": f"Unsupported file type '{suffix}'. Supported: PDF, TXT, DOCX.",
                }
            )
            continue

        try:
            if hasattr(uploaded, "getvalue"):
                raw_bytes = bytes(uploaded.getvalue())
            else:
                raw_bytes = bytes(uploaded.read())

            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            with QdrantVectorStore(
                storage_path=storage_path,
                collection_name=collection_name,
            ) as store:
                already_indexed = store.is_file_hash_indexed(file_hash)

            if already_indexed:
                results.append(
                    {
                        "file_name": safe_name,
                        "status": "skipped",
                        "chunks_indexed": 0,
                        "message": "Skipped duplicate file (identical content already indexed).",
                    }
                )
                continue

            dest_path = target_dir / safe_name
            dest_path.write_bytes(raw_bytes)

            summary = ingest_path(
                input_path=dest_path,
                storage_path=storage_path,
                collection_name=collection_name,
            )
            if summary.get("files_processed", 0) > 0:
                results.append(
                    {
                        "file_name": safe_name,
                        "status": "indexed",
                        "chunks_indexed": int(summary.get("chunks_indexed", 0)),
                        "message": f"Indexed {summary.get('chunks_indexed', 0)} chunks.",
                    }
                )
            elif summary.get("files_skipped", 0) > 0:
                results.append(
                    {
                        "file_name": safe_name,
                        "status": "skipped",
                        "chunks_indexed": 0,
                        "message": "Skipped (already indexed or empty content).",
                    }
                )
            else:
                results.append(
                    {
                        "file_name": safe_name,
                        "status": "error",
                        "chunks_indexed": 0,
                        "message": "No extractable text found in document.",
                    }
                )
        except Exception as exc:
            results.append(
                {
                    "file_name": safe_name,
                    "status": "error",
                    "chunks_indexed": 0,
                    "message": sanitize_error_message(exc),
                }
            )

    return results


def list_conversations(db_path: str | Path | None = None) -> list[ConversationRecord]:
    """Return stored conversations from SQLite ordered by most recently updated."""
    with ConversationManager(db_path=db_path) as manager:
        return manager.list_conversations()


def create_conversation(
    db_path: str | Path | None = None,
    title: str | None = None,
) -> ConversationRecord:
    """Create and persist a new conversation session in SQLite."""
    with ConversationManager(db_path=db_path) as manager:
        return manager.create_conversation(title=title)


def load_conversation_messages(
    conversation_id: str,
    db_path: str | Path | None = None,
) -> list[MessageRecord]:
    """Load chronological messages for an existing conversation."""
    with ConversationManager(db_path=db_path) as manager:
        return manager.load_history(conversation_id=conversation_id)


def delete_conversation(
    conversation_id: str,
    db_path: str | Path | None = None,
) -> bool:
    """Delete a conversation and all its messages from SQLite."""
    with ConversationManager(db_path=db_path) as manager:
        return manager.delete_conversation(conversation_id=conversation_id)


def run_rag_query(
    question: str,
    *,
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    retrieval_strategy: str | None = None,
    top_k: int = 5,
    score_threshold: float | None = None,
    file_name: str | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    fallback_to_ollama: bool = False,
    conversation_id: str | None = None,
    memory_db_path: str | Path | None = None,
    enable_query_rewriting: bool | None = None,
    max_memory_messages: int | None = None,
    max_memory_tokens: int | None = None,
    rag_mode: str | None = None,
    max_retries: int | None = None,
    reranker: Any | None = None,
) -> RAGResponse:
    """Execute Basic or Agentic RAG via the existing `main.answer_question` entrypoint."""
    return answer_question(
        question=question,
        storage_path=storage_path,
        collection_name=collection_name,
        top_k=top_k,
        score_threshold=score_threshold,
        file_name=file_name,
        provider=provider,
        model_name=model_name,
        fallback_to_ollama=fallback_to_ollama,
        retrieval_strategy=retrieval_strategy,
        reranker=reranker,
        conversation_id=conversation_id,
        memory_db_path=memory_db_path,
        enable_query_rewriting=enable_query_rewriting,
        max_memory_messages=max_memory_messages,
        max_memory_tokens=max_memory_tokens,
        rag_mode=rag_mode,
        max_retries=max_retries,
    )
