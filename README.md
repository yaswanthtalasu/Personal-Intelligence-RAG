# Personal Intelligence RAG — Phase 1: Document Ingestion & Indexing

Phase 1 implements a local, modular document ingestion pipeline that loads PDF, TXT, and DOCX files, splits them into overlapping chunks with preserved metadata, generates local embeddings using Ollama (`nomic-embed-text`), and persists vectors in Qdrant Local Mode (`./qdrant_storage`).

## Running the Ingestion Pipeline

```powershell
.\venv\Scripts\python.exe main.py --input data/documents
```

## Running the Indexing & Persistence Test

```powershell
.\venv\Scripts\python.exe -m pytest -v tests/test_ingestion_pipeline.py
```
