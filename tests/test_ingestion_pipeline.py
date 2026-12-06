"""End-to-end indexing and persistence tests for the Phase 1 ingestion pipeline."""

from __future__ import annotations

from pathlib import Path

import docx
import pymupdf
import pytest

from main import ingest_path
from src.database import DEFAULT_COLLECTION_NAME, QdrantVectorStore
from src.ingestion import DocumentChunker, DocumentLoadError, load_document


def _create_sample_pdf(path: Path) -> Path:
    """Create a 2-page PDF file for testing page-number preservation."""
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "Page One: Personal Intelligence RAG stores local knowledge privately.\n"
        "PyMuPDF extracts text page by page while preserving page numbers.",
    )
    page2 = pdf.new_page()
    page2.insert_text(
        (72, 72),
        "Page Two: Ollama generates local vector embeddings with nomic-embed-text.\n"
        "Qdrant Local Mode persists vectors on disk without any external server.",
    )
    pdf.save(str(path))
    pdf.close()
    return path


def _create_sample_txt(path: Path) -> Path:
    """Create a sample TXT file."""
    content = (
        "Personal Knowledge Notes\n"
        "SentenceSplitter divides documents into overlapping chunks of size 700 "
        "with an overlap of 120 characters or tokens so context across boundaries is kept.\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def _create_sample_docx(path: Path) -> Path:
    """Create a sample DOCX file with paragraphs and a table."""
    document = docx.Document()
    document.add_heading("Project Architecture", level=1)
    document.add_paragraph(
        "This DOCX document verifies python-docx text extraction in Phase 1."
    )
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Component"
    table.cell(0, 1).text = "Technology"
    table.cell(1, 0).text = "Vector DB"
    table.cell(1, 1).text = "Qdrant Local Mode"
    document.save(str(path))
    return path


def test_empty_and_corrupt_files_handled(tmp_path: Path) -> None:
    """Empty files return no documents, and corrupt files raise DocumentLoadError."""
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\t ", encoding="utf-8")
    assert load_document(empty_txt) == []

    zero_byte_pdf = tmp_path / "zero.pdf"
    zero_byte_pdf.write_bytes(b"")
    assert load_document(zero_byte_pdf) == []

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not-a-valid-pdf-stream")
    with pytest.raises(DocumentLoadError):
        load_document(corrupt_pdf)


def test_sentence_splitter_preserves_metadata_across_chunks(tmp_path: Path) -> None:
    """Verify SentenceSplitter (700/120) splits long text and preserves metadata."""
    long_txt = tmp_path / "long_notes.txt"
    sentence = "Personal Intelligence RAG keeps all embeddings and vector storage local. "
    long_txt.write_text(sentence * 120, encoding="utf-8")

    docs = load_document(long_txt)
    assert len(docs) == 1

    chunker = DocumentChunker(chunk_size=700, chunk_overlap=120)
    chunks = chunker.chunk_documents(docs)
    assert len(chunks) > 1

    for expected_idx, chunk in enumerate(chunks):
        assert chunk.metadata["file_name"] == "long_notes.txt"
        assert chunk.metadata["file_type"] == "txt"
        assert chunk.metadata["page_number"] is None
        assert chunk.metadata["chunk_index"] == expected_idx
        assert len(chunk.get_content()) > 0


def test_ingest_pdf_txt_docx_and_verify_persistence(tmp_path: Path) -> None:
    """Index 1 PDF, 1 TXT, and 1 DOCX, check deduplication, and verify Qdrant persistence."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    qdrant_dir = tmp_path / "qdrant_storage"

    _create_sample_pdf(docs_dir / "sample.pdf")
    _create_sample_txt(docs_dir / "sample.txt")
    _create_sample_docx(docs_dir / "sample.docx")

    # 1. First ingestion run: all 3 files should be processed and indexed.
    first_run = ingest_path(
        input_path=docs_dir,
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )
    assert first_run["files_processed"] == 3
    assert first_run["files_skipped"] == 0
    assert first_run["chunks_indexed"] >= 4  # 2 PDF pages + 1 TXT + 1 DOCX

    # 2. Reprocess the same directory: unchanged files must be skipped (no duplicates).
    second_run = ingest_path(
        input_path=docs_dir,
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )
    assert second_run["files_processed"] == 0
    assert second_run["files_skipped"] == 3
    assert second_run["chunks_indexed"] == 0

    # 3. Reopen Qdrant Local Mode from disk and verify stored vectors, text, and metadata.
    with QdrantVectorStore(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
        assert store.collection_exists()
        total_points = store.count_points()
        assert total_points == first_run["chunks_indexed"]

        points = store.get_all_points(with_vectors=True)
        assert len(points) == total_points

        file_names = {point.payload["file_name"] for point in points}
        assert file_names == {"sample.pdf", "sample.txt", "sample.docx"}

        pdf_pages = {
            point.payload["page_number"]
            for point in points
            if point.payload["file_name"] == "sample.pdf"
        }
        assert pdf_pages == {1, 2}

        for point in points:
            assert isinstance(point.payload["text"], str) and point.payload["text"].strip()
            assert point.payload["file_type"] in {"pdf", "txt", "docx"}
            assert "chunk_index" in point.payload
            assert isinstance(point.vector, list) and len(point.vector) == 768

    # 4. Modify TXT file and reprocess: only the modified file should update, with no stale chunks.
    txt_file = docs_dir / "sample.txt"
    txt_file.write_text("Updated TXT content for replacement verification.", encoding="utf-8")
    third_run = ingest_path(
        input_path=docs_dir,
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
    )
    assert third_run["files_processed"] == 1
    assert third_run["files_skipped"] == 2

    with QdrantVectorStore(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
        txt_points = [
            p for p in store.get_all_points(with_vectors=False)
            if p.payload["file_name"] == "sample.txt"
        ]
        assert len(txt_points) == 1
        assert "Updated TXT content" in txt_points[0].payload["text"]
