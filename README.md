# Personal Intelligence RAG

A fully local, modular Retrieval-Augmented Generation (RAG) system built with Python 3.11, LlamaIndex, Ollama, and Qdrant Local Mode.

- **Phase 1**: Document Ingestion & Persistent Indexing (`.pdf`, `.txt`, `.docx`)
- **Phase 2**: Semantic Retrieval & Local Grounded Answer Generation with Source Citations

## Project Structure

```text
Personal-Intelligence-RAG/
├── data/
│   ├── documents/               # Drop PDF, TXT, and DOCX files here
│   └── processed/
├── qdrant_storage/              # Persistent Qdrant Local Mode storage
├── src/
│   ├── ingestion/
│   │   ├── loader.py            # PDF (PyMuPDF), TXT, and DOCX (python-docx) loaders
│   │   └── chunker.py           # LlamaIndex SentenceSplitter (size=700, overlap=120)
│   ├── embeddings/
│   │   └── embedder.py          # Local Ollama embedding client (nomic-embed-text)
│   ├── database/
│   │   └── qdrant_store.py      # Qdrant Local Mode storage, deduplication & vector search
│   ├── retrieval/
│   │   └── retriever.py         # Semantic query embedding & top-k chunk retrieval
│   └── generation/
│       └── generator.py         # Grounded local LLM answering via Ollama (qwen2.5:3b-instruct)
├── tests/
│   ├── test_ingestion_pipeline.py
│   └── test_rag_pipeline.py
├── main.py                      # Unified CLI for ingestion, single-shot Q&A, and chat
└── requirements.txt
```

## Workflow Overview

### Phase 1: Document Ingestion & Indexing
1. **Load (`src/ingestion/loader.py`)**: Extracts text from `.pdf` (page-by-page via `pymupdf`), `.txt`, and `.docx` (paragraphs & tables via `python-docx`), preserving `file_name`, `file_path`, `file_type`, `file_hash`, and `page_number`.
2. **Chunk (`src/ingestion/chunker.py`)**: Splits documents using LlamaIndex `SentenceSplitter` (`chunk_size=700`, `chunk_overlap=120`) while preserving metadata and assigning `chunk_index`.
3. **Embed (`src/embeddings/embedder.py`)**: Generates 768-dim embeddings locally with Ollama (`nomic-embed-text`).
4. **Store (`src/database/qdrant_store.py`)**: Persists vectors, chunk text, and metadata in `./qdrant_storage` under collection `personal_knowledge` with hash-based deduplication and deterministic UUID5 point IDs.

### Phase 2: Retrieval & Grounded Generation
1. **Retrieve (`src/retrieval/retriever.py`)**: Embeds the user's question locally with `nomic-embed-text`, runs cosine similarity search in Qdrant (`query_points`), and returns ranked `RetrievedChunk` results with optional `file_name` filtering and `score_threshold`.
2. **Generate (`src/generation/generator.py`)**: Sends retrieved snippets with numbered source labels (`[1]`, `[2]`, ...) to a local Ollama chat model (`qwen2.5:3b-instruct`), returning a grounded answer and structured `sources` metadata.

## Setup

1. Activate the virtual environment and install dependencies:
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Ensure Ollama is running locally and both models are pulled:
   ```powershell
   ollama pull nomic-embed-text
   ollama pull qwen2.5:3b-instruct
   ```
3. (Optional) Configure `.env`:
   ```env
   OLLAMA_BASE_URL=http://localhost:11434
   EMBED_MODEL=nomic-embed-text
   CHAT_MODEL=qwen2.5:3b-instruct
   ```

## Usage

### 1. Ingest Documents (Phase 1)
Place `.pdf`, `.txt`, or `.docx` files inside `data/documents/` and run:
```powershell
.\venv\Scripts\python.exe main.py --input data/documents
```

### 2. Ask a Single Question (Phase 2)
```powershell
.\venv\Scripts\python.exe main.py --query "Summarize the key architecture decisions"
```
Optional retrieval flags: `--top-k 5`, `--score-threshold 0.4`, `--file notes.pdf`, `--model qwen2.5:3b-instruct`.

### 3. Interactive Terminal Chat (Phase 2)
```powershell
.\venv\Scripts\python.exe main.py --chat
```

### 4. Ingest and Query Together
```powershell
.\venv\Scripts\python.exe main.py --input data/documents --query "What is in my notes?"
```

## Running Tests

Run the full Phase 1 + Phase 2 test suite:
```powershell
.\venv\Scripts\python.exe -m pytest -v
```
