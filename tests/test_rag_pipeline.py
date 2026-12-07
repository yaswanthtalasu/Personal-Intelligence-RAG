"""End-to-end tests for Phase 2 retrieval and local Ollama RAG generation."""

from __future__ import annotations

from pathlib import Path

import docx
import pymupdf
import pytest

from main import answer_question, ingest_path
from src.database import DEFAULT_COLLECTION_NAME
from src.generation import LocalOllamaGenerator
from src.retrieval import SemanticRetriever


def _seed_sample_documents(docs_dir: Path) -> None:
    """Create a PDF, TXT, and DOCX with distinct facts for retrieval & Q&A tests."""
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "Project Atlas uses Qdrant Local Mode stored in ./qdrant_storage "
        "with cosine distance and collection name personal_knowledge.",
    )
    page2 = pdf.new_page()
    page2.insert_text(
        (72, 72),
        "The internal deployment codename for Phase 2 is Aurora-Local-42.",
    )
    pdf.save(str(docs_dir / "architecture.pdf"))
    pdf.close()

    (docs_dir / "notes.txt").write_text(
        "Weekly Meeting Note: The backup schedule runs every Sunday at 02:00 AM.",
        encoding="utf-8",
    )

    doc = docx.Document()
    doc.add_paragraph(
        "Onboarding Guide: Embeddings are generated locally by Ollama nomic-embed-text."
    )
    doc.save(str(docs_dir / "onboarding.docx"))


def test_retriever_handles_empty_collection_and_invalid_query(tmp_path: Path) -> None:
    """Retriever returns [] when collection does not exist and rejects blank queries."""
    empty_qdrant = tmp_path / "empty_qdrant"
    with SemanticRetriever(
        storage_path=empty_qdrant,
        collection_name=DEFAULT_COLLECTION_NAME,
    ) as retriever:
        assert retriever.retrieve("What is the architecture?") == []
        with pytest.raises(ValueError):
            retriever.retrieve("   ")


def test_generator_fallback_when_no_context() -> None:
    """Generator returns a clear fallback response when no contexts are provided."""
    generator = LocalOllamaGenerator()
    response = generator.generate(query="What is the secret code?", contexts=[])
    assert response.sources == []
    assert "could not find relevant information" in response.answer.lower()


def test_end_to_end_retrieval_and_grounded_generation(tmp_path: Path) -> None:
    """Ingest sample files, verify filtered retrieval, and answer a question locally."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    qdrant_dir = tmp_path / "qdrant_storage"
    _seed_sample_documents(docs_dir)

    ingest_summary = ingest_path(
        input_path=docs_dir,
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )
    assert ingest_summary["files_processed"] == 3

    # Verify SemanticRetriever ordering and file_name filtering.
    with SemanticRetriever(
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        top_k=3,
    ) as retriever:
        hits = retriever.retrieve("What is the internal deployment codename for Phase 2?")
        assert len(hits) >= 1
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)
        assert any("Aurora-Local-42" in h.text for h in hits)

        txt_only_hits = retriever.retrieve("backup schedule", file_name="notes.txt")
        assert len(txt_only_hits) == 1
        assert txt_only_hits[0].file_name == "notes.txt"
        assert "02:00 AM" in txt_only_hits[0].text

    # Verify full Phase 2 Ollama RAG answer generation with citations.
    response = answer_question(
        question="What is the internal deployment codename for Phase 2?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        top_k=3,
        provider="ollama",
    )
    assert "Aurora-Local-42" in response.answer
    assert len(response.sources) >= 1
    assert any(src["file_name"] == "architecture.pdf" for src in response.sources)
