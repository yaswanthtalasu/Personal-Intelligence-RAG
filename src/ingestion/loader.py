"""Load PDF, TXT, and DOCX documents while preserving source metadata."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import docx
import pymupdf
from llama_index.core.schema import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


class DocumentLoadError(Exception):
    """Raised when a supported document cannot be read or parsed."""


def compute_file_hash(file_path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file for duplicate detection."""
    path = Path(file_path)
    hasher = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _build_metadata(
    path: Path,
    file_type: str,
    file_hash: str,
    page_number: int | None = None,
) -> dict:
    """Create a consistent metadata dictionary for every loaded Document."""
    return {
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "file_type": file_type,
        "file_hash": file_hash,
        "page_number": page_number,
    }


def _load_pdf(path: Path, file_hash: str) -> list[Document]:
    """Extract text page by page from a PDF using PyMuPDF."""
    documents: list[Document] = []
    try:
        with pymupdf.open(str(path)) as pdf:
            for page_index, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if not text:
                    continue
                documents.append(
                    Document(
                        text=text,
                        metadata=_build_metadata(
                            path=path,
                            file_type="pdf",
                            file_hash=file_hash,
                            page_number=page_index,
                        ),
                    )
                )
    except Exception as exc:
        raise DocumentLoadError(f"Failed to extract text from PDF '{path}': {exc}") from exc

    if not documents:
        logger.warning("PDF file '%s' contains no extractable text; skipping.", path)
    return documents


def _load_txt(path: Path, file_hash: str) -> list[Document]:
    """Extract text from a plain-text file with UTF-8/fallback decoding."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"Failed to read TXT file '{path}': {exc}") from exc

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise DocumentLoadError(f"Failed to decode TXT file '{path}' with supported encodings.")

    if not text:
        logger.warning("TXT file '%s' is empty; skipping.", path)
        return []

    return [
        Document(
            text=text,
            metadata=_build_metadata(
                path=path,
                file_type="txt",
                file_hash=file_hash,
                page_number=None,
            ),
        )
    ]


def _load_docx(path: Path, file_hash: str) -> list[Document]:
    """Extract paragraph and table text from a DOCX file using python-docx."""
    try:
        doc = docx.Document(str(path))
        parts: list[str] = []

        for paragraph in doc.paragraphs:
            content = paragraph.text.strip()
            if content:
                parts.append(content)

        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    parts.append(" | ".join(row_cells))

        text = "\n".join(parts).strip()
    except Exception as exc:
        raise DocumentLoadError(f"Failed to extract text from DOCX '{path}': {exc}") from exc

    if not text:
        logger.warning("DOCX file '%s' contains no extractable text; skipping.", path)
        return []

    return [
        Document(
            text=text,
            metadata=_build_metadata(
                path=path,
                file_type="docx",
                file_hash=file_hash,
                page_number=None,
            ),
        )
    ]


def load_document(file_path: str | Path) -> list[Document]:
    """Load a single PDF, TXT, or DOCX file into LlamaIndex Document objects."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: '{path}'")
    if not path.is_file():
        raise ValueError(f"Path is not a file: '{path}'")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{extension}' for '{path}'. "
            f"Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if path.stat().st_size == 0:
        logger.warning("File '%s' is 0 bytes (empty); skipping.", path)
        return []

    file_hash = compute_file_hash(path)

    if extension == ".pdf":
        return _load_pdf(path, file_hash)
    if extension == ".txt":
        return _load_txt(path, file_hash)
    return _load_docx(path, file_hash)


def load_directory(directory_path: str | Path, recursive: bool = True) -> list[Document]:
    """Load all supported documents from a directory, skipping unreadable files."""
    directory = Path(directory_path)
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: '{directory}'")
    if not directory.is_dir():
        raise ValueError(f"Path is not a directory: '{directory}'")

    pattern = "**/*" if recursive else "*"
    candidate_files = sorted(
        p for p in directory.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    all_documents: list[Document] = []
    for file_path in candidate_files:
        try:
            docs = load_document(file_path)
            all_documents.extend(docs)
        except DocumentLoadError as exc:
            logger.error("Skipping '%s': %s", file_path, exc)

    return all_documents
