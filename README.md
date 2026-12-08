# Personal Intelligence RAG

A modular Retrieval-Augmented Generation (RAG) system combining local document processing, local embeddings (`nomic-embed-text`), Qdrant Local Mode persistence, **Hybrid Search (Dense + BM25 + RRF)**, **Cross-Encoder Reranking**, and **Google Gemini** as the primary answer-generation model (with local **Ollama** as an optional fallback).

- **Phase 1**: Document Ingestion & Persistent Indexing (`.pdf`, `.txt`, `.docx`)
- **Phase 2**: Semantic Retrieval & Local Grounded Answer Generation with Source Citations
- **Phase 3**: Google Gemini API Integration (`google-genai`) with `gemini` / `ollama` provider selection
- **Phase 4 & 5**: Hybrid Search (Dense Qdrant + Sparse BM25 + Reciprocal Rank Fusion) & Cross-Encoder Reranking + Retrieval Evaluation
- **Phase 6**: Persistent Conversation Memory (SQLite), Short-Term Windowing, and Gemini Follow-up Query Rewriting

## Project Structure

```text
Personal-Intelligence-RAG/
├── data/
│   ├── documents/                 # Drop PDF, TXT, and DOCX files here
│   ├── processed/
│   └── conversations.db           # Persistent SQLite chat history (created at runtime)
├── qdrant_storage/                # Persistent Qdrant Local Mode storage
├── src/
│   ├── ingestion/
│   │   ├── loader.py              # PDF (PyMuPDF), TXT, and DOCX (python-docx) loaders
│   │   └── chunker.py             # LlamaIndex SentenceSplitter (size=700, overlap=120)
│   ├── embeddings/
│   │   └── embedder.py            # Local Ollama embedding client (nomic-embed-text)
│   ├── database/
│   │   └── qdrant_store.py        # Qdrant Local Mode storage, deduplication & vector search
│   ├── memory/
│   │   ├── chat_history_store.py  # SQLite conversations & messages persistence
│   │   ├── conversation_manager.py# Session creation, resumption, listing & deletion
│   │   ├── memory_manager.py      # Configurable message-window & token-budget history
│   │   ├── query_rewriter.py      # Gemini follow-up query rewriter with safe fallback
│   │   └── __init__.py
│   ├── retrieval/
│   │   ├── retriever.py           # SemanticRetriever (dense Qdrant cosine search)
│   │   ├── bm25_retriever.py      # BM25Retriever (sparse rank-bm25 keyword search)
│   │   ├── hybrid_retriever.py    # HybridRetriever + Reciprocal Rank Fusion (RRF)
│   │   ├── reranker.py            # Modular CrossEncoderReranker (ms-marco-MiniLM-L-6-v2)
│   │   ├── pipeline.py            # RetrievalPipeline & RetrievalConfig
│   │   └── evaluation.py          # Recall@K, MRR, latency benchmark & report
│   └── generation/
│       ├── generator.py           # Shared prompt/citation formatting & LocalOllamaGenerator
│       ├── gemini_generator.py    # Primary GeminiGenerator using google-genai SDK
│       └── __init__.py            # Provider factory (create_generator)
├── tests/
│   ├── test_ingestion_pipeline.py
│   ├── test_rag_pipeline.py
│   ├── test_gemini_generation.py
│   └── test_hybrid_rerank.py
├── .env.example                   # Environment template (copy to .env)
├── main.py                        # Unified CLI for ingestion, Q&A, and interactive chat
├── pytest.ini
└── requirements.txt
```

## Hybrid Retrieval & Reranking Architecture

```text
User Query
   ├──► SemanticRetriever (Ollama nomic-embed-text + Qdrant cosine search, top dense_top_k)
   └──► BM25Retriever     (rank-bm25 BM25Okapi over Qdrant chunk payloads, top sparse_top_k)
             │
             ▼
   Reciprocal Rank Fusion (RRF, k=60, deduplicated by chunk_id)
             │
             ▼
   CrossEncoderReranker (cross-encoder/ms-marco-MiniLM-L-6-v2, top_k final chunks)
             │
             ▼
   GeminiGenerator / LocalOllamaGenerator (context-only prompt + [1], [2] citations)
```

### How Each Component Works

1. **Dense Retrieval (`SemanticRetriever`)**: Embeds the query locally using Ollama `nomic-embed-text` and searches Qdrant using cosine similarity (`query_points`). Captures semantic meaning and paraphrased queries.
2. **Sparse Keyword Retrieval (`BM25Retriever`)**: Uses `rank-bm25` (`BM25Okapi`) over lowercased word tokens (`\w+`) indexed from Qdrant chunk payloads, preserving exact metadata and `file_name` filtering. Excels at exact error codes, identifiers, acronyms, and rare proper nouns.
3. **Reciprocal Rank Fusion (`reciprocal_rank_fusion`)**: Merges dense and sparse candidate lists without needing score normalization/calibration using:
   $$\text{RRF}(d) = \sum_{l} \frac{w_l}{\text{rrf\_k} + \text{rank}_l(d)}$$
   Duplicate chunks appearing in both lists are deduplicated by `chunk_id` while accumulating scores from both retrievers and preserving original text and metadata.
4. **Cross-Encoder Reranking (`CrossEncoderReranker`)**: Scores `(query, chunk_text)` pairs jointly using Sentence Transformers (`cross-encoder/ms-marco-MiniLM-L-6-v2`), filters by optional `--rerank-threshold`, sorts by relevance score, and returns the final `--top-k` chunks with preserved `file_name`, `page_number`, and `citation_label`. Supports clean fallback to `semantic` retrieval if configured.

## Conversation Memory Architecture (Phase 6)

```text
User Question (+ optional conversation_id)
   │
   ▼
MemoryManager ──► ChatHistoryStore (SQLite: conversations & messages tables)
   │               (loads recent window within MEMORY_MAX_MESSAGES / MEMORY_MAX_TOKENS,
   │                excluding the current unanswered question)
   ▼
QueryRewriter (Gemini)
   │  Resolves follow-up pronouns/ellipses into a standalone search query;
   │  skips when history is empty/disabled and falls back safely on errors
   ▼
RetrievalPipeline (Dense + BM25 + RRF + Cross-Encoder Rerank)
   │
   ▼
GeminiGenerator / LocalOllamaGenerator
   │  Receives retrieved Context (verified evidence) + Conversation History
   │  (follow-up context only — never cited or treated as verified evidence)
   ▼
RAGResponse (+ inline [1], [2] citations) ──► ConversationManager.save_turn()
```

### Memory Components

- **SQLite Storage (`src/memory/chat_history_store.py`)**: Persists `conversations` (`id`, `title`, `created_at`, `updated_at`) and `messages` (`id`, `conversation_id`, `role`, `content`, `created_at`) using parameterized SQL queries and `ON DELETE CASCADE` foreign keys. Chat history is stored strictly in SQLite—never in Qdrant.
- **Session Management (`src/memory/conversation_manager.py`)**: Creates unique conversation IDs, resumes existing sessions across application restarts, lists sessions ordered by most recently updated, auto-derives session titles from the first question, and deletes conversations cleanly.
- **Short-Term Memory Window (`src/memory/memory_manager.py`)**: Independent of the generation module; bounds history by both message count (`MEMORY_MAX_MESSAGES`) and estimated token/character budget (`MEMORY_MAX_TOKENS` / `MEMORY_MAX_CHARS`), excluding any trailing unanswered question matching the current query.
- **Follow-up Question Rewriting (`src/memory/query_rewriter.py`)**: Uses Gemini (`ENABLE_QUERY_REWRITING`) to resolve contextual references (e.g., *"Where is it used?"* -> *"Where is the Random Forest algorithm used?"*) before document retrieval while leaving independent questions unchanged and falling back to the original question on any failure.

## Setup

1. Activate the virtual environment and install dependencies (including `rank-bm25` and `sentence-transformers`):
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and configure your keys/settings:
   ```env
   GENERATION_PROVIDER=gemini
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite

   OLLAMA_BASE_URL=http://localhost:11434
   EMBED_MODEL=nomic-embed-text
   CHAT_MODEL=qwen2.5:3b-instruct

   RETRIEVAL_STRATEGY=hybrid+rerank
   RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

   CONVERSATION_DB_PATH=./data/conversations.db
   MEMORY_MAX_MESSAGES=10
   MEMORY_MAX_TOKENS=1000
   ENABLE_QUERY_REWRITING=true
   ```
3. Ensure Ollama is running locally with `nomic-embed-text` (and `qwen2.5:3b-instruct` if using the local fallback):
   ```powershell
   ollama pull nomic-embed-text
   ollama pull qwen2.5:3b-instruct
   ```
4. The first run of `hybrid+rerank` automatically downloads and caches `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face Hub locally.

## CLI Usage

### 1. Ingest Documents
```powershell
.\venv\Scripts\python.exe main.py --input data/documents
```

### 2. Query with Configurable Retrieval Strategies
```powershell
# Default: hybrid+rerank retrieval + Gemini generation
.\venv\Scripts\python.exe main.py --query "What does ERR-9042 mean?"

# Explicit hybrid + reranking with custom candidate counts and RRF parameter
.\venv\Scripts\python.exe main.py --query "Summarize the deployment architecture" `
  --retrieval hybrid+rerank --dense-top-k 10 --sparse-top-k 10 --rrf-k 60 --top-k 5

# Hybrid fusion only (without cross-encoder reranking)
.\venv\Scripts\python.exe main.py --query "What is Orion-77?" --retrieval hybrid

# Semantic-only retrieval
.\venv\Scripts\python.exe main.py --query "How are embeddings generated?" --retrieval semantic --score-threshold 0.4

# Use local Ollama generator or enable automatic fallback
.\venv\Scripts\python.exe main.py --query "What is in my notes?" --provider ollama
.\venv\Scripts\python.exe main.py --query "What is in my notes?" --fallback
```

### 3. Interactive Chat & Conversation Memory
```powershell
# Start interactive chat (automatically creates and displays a new Conversation ID)
.\venv\Scripts\python.exe main.py --chat --retrieval hybrid+rerank

# Resume an existing conversation across restarts
.\venv\Scripts\python.exe main.py --chat --resume <conversation_id>

# Run single-turn queries inside a persistent conversation session
.\venv\Scripts\python.exe main.py --query "What is Random Forest?" --conversation ml-session
.\venv\Scripts\python.exe main.py --query "Where is it used?" --conversation ml-session

# List or delete stored conversations
.\venv\Scripts\python.exe main.py --list-conversations
.\venv\Scripts\python.exe main.py --delete-conversation <conversation_id>

# Disable follow-up query rewriting for a run
.\venv\Scripts\python.exe main.py --chat --no-rewrite
```

Inside `--chat`, use slash commands to manage sessions interactively:
- `/id` — Show active conversation ID
- `/new [title]` — Start and switch to a new conversation
- `/list` — List all stored conversations
- `/resume <id>` — Switch to and resume an existing conversation
- `/history` — Show messages in the active conversation
- `/delete <id>` — Delete a conversation
- `/help` — Show available commands (`exit` / `quit` / `q` to stop)

## Retrieval Evaluation

Run the deterministic benchmark (`src/retrieval/evaluation.py`) comparing `semantic`, `hybrid`, and `hybrid+rerank` on exact-identifier and semantic queries (`top_k=3`, `dense_top_k=6`, `sparse_top_k=6`, pre-warmed `cross-encoder/ms-marco-MiniLM-L-6-v2`):

```powershell
.\venv\Scripts\python.exe -m src.retrieval.evaluation
```

Observed benchmark output:

| Strategy | Recall@3 | MRR | Avg Latency (ms) | Queries |
|---|---:|---:|---:|---:|
| `semantic` | 1.000 | 0.900 | 683.11 | 5 |
| `hybrid` | 1.000 | 0.900 | 120.15 | 5 |
| `hybrid+rerank` | 1.000 | 1.000 | 327.14 | 5 |

*Note: `semantic` ran first while the local Ollama embedding process warmed up; `hybrid+rerank` achieved the highest ranking quality (MRR `1.000`, placing the ground-truth document at rank 1 for every query).*

## Running Tests

Run the full test suite (all tests run deterministically with mocked Gemini SDK responses where applicable):
```powershell
.\venv\Scripts\python.exe -m pytest -v
```
