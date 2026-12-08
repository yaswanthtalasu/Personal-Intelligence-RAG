# Personal Intelligence RAG

A modular Retrieval-Augmented Generation (RAG) system combining local document processing, local embeddings (`nomic-embed-text`), Qdrant Local Mode persistence, **Hybrid Search (Dense + BM25 + RRF)**, **Cross-Encoder Reranking**, and **Google Gemini** as the primary answer-generation model (with local **Ollama** as an optional fallback).

- **Phase 1**: Document Ingestion & Persistent Indexing (`.pdf`, `.txt`, `.docx`)
- **Phase 2**: Semantic Retrieval & Local Grounded Answer Generation with Source Citations
- **Phase 3**: Google Gemini API Integration (`google-genai`) with `gemini` / `ollama` provider selection
- **Phase 4 & 5**: Hybrid Search (Dense Qdrant + Sparse BM25 + Reciprocal Rank Fusion) & Cross-Encoder Reranking + Retrieval Evaluation
- **Phase 6**: Persistent Conversation Memory (SQLite), Short-Term Windowing, and Gemini Follow-up Query Rewriting
- **Phase 7**: Agentic RAG Workflow using LangGraph (Structured Classification, Query Preparation, Retrieval Retry Loop, Context Evaluation, Direct Response, and Observability)
- **Phase 9**: Streamlit Frontend (`app.py` & `src/ui/`), Document Management, Conversation Persistence, and Expandable Source Citations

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
│   ├── agents/
│   │   ├── state.py               # Typed AgenticRAGState, schemas, and AgenticRAGConfig
│   │   ├── tools.py               # DocumentSearchTool, QueryPreparationTool, AnswerGenerationTool
│   │   ├── workflow.py            # LangGraph StateGraph nodes & conditional routing
│   │   ├── service.py             # AgenticRAGService with memory, observability & basic fallback
│   │   └── __init__.py
│   ├── retrieval/
│   │   ├── retriever.py           # SemanticRetriever (dense Qdrant cosine search)
│   │   ├── bm25_retriever.py      # BM25Retriever (sparse rank-bm25 keyword search)
│   │   ├── hybrid_retriever.py    # HybridRetriever + Reciprocal Rank Fusion (RRF)
│   │   ├── reranker.py            # Modular CrossEncoderReranker (ms-marco-MiniLM-L-6-v2)
│   │   ├── pipeline.py            # RetrievalPipeline & RetrievalConfig
│   │   └── evaluation.py          # Recall@K, MRR, latency benchmark & report
│   ├── generation/
│   │   ├── generator.py           # Shared prompt/citation formatting & LocalOllamaGenerator
│   │   ├── gemini_generator.py    # Primary GeminiGenerator using google-genai SDK
│   │   └── __init__.py            # Provider factory (create_generator)
│   └── ui/
│       ├── app.py                 # Top-level Streamlit application flow
│       ├── backend_bridge.py      # Thin adapter calling backend RAG, ingestion & memory services
│       ├── chat.py                # Chat interface, welcome screen, bubbles & error handling
│       ├── citations.py           # Expandable source citations & agent execution info
│       ├── documents.py           # Multi-file upload, duplicate check, listing & deletion
│       ├── settings.py            # Validated retrieval, model, agent & memory settings
│       ├── sidebar.py             # Branding, conversations, document manager & settings
│       └── __init__.py
├── tests/
│   ├── test_ingestion_pipeline.py
│   ├── test_rag_pipeline.py
│   ├── test_gemini_generation.py
│   ├── test_hybrid_rerank.py
│   ├── test_conversation_memory.py
│   ├── test_agentic_rag.py
│   └── test_streamlit_ui.py
├── .env.example                   # Environment template (copy to .env)
├── app.py                         # Dedicated Streamlit UI entry point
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

## Agentic RAG Architecture (Phase 7 — LangGraph)

```text
User Query (+ optional conversation_id)
   │
   ▼
[classify_query] (Gemini structured JSON output: QueryClassification)
   ├── general_conversation ──► [direct_response] ──► END (skips Qdrant)
   └── document_knowledge / multi_part_document / follow_up
          │
          ▼
     [prepare_query] (reuses QueryRewriter + MemoryManager history)
          │
          ▼
     [retrieve] ◄──────────────────────────┐ (refined query + broader top-k)
          │                                │
          ▼                                │ retry_count < AGENT_MAX_RETRIES
     [evaluate_context] (ContextEvaluation)┤
          ├── sufficient ──► [generate] ──► END (GeminiGenerator + [1], [2] citations)
          └── exhausted  ──► [insufficient_context] ──► END (no hallucination)
```

### Agentic Components

- **Typed State & Schemas (`src/agents/state.py`)**: Defines `AgenticRAGState`, `QueryCategory`, Pydantic structured-output schemas (`QueryClassification`, `ContextEvaluation`), and `AgenticRAGConfig` (`AGENT_MAX_RETRIES`, default `2`).
- **Modular Tools (`src/agents/tools.py`)**: Exposes `DocumentSearchTool` (wrapping `RetrievalPipeline` with candidate scaling on retries), `QueryPreparationTool` (wrapping `QueryRewriter`), and `AnswerGenerationTool` (wrapping `GeminiGenerator` / `LocalOllamaGenerator`) without duplicating existing retrieval or generation logic.
- **LangGraph Orchestration (`src/agents/workflow.py`)**: Implements conditional routing, bounded retry loops, and graceful heuristic fallbacks if structured classification or context evaluation encounters API errors.
- **Service & Observability (`src/agents/service.py`)**: `AgenticRAGService` tracks `executed_nodes`, `retrieval_strategy`, `retrieval_attempts`, `retrieved_chunk_count`, `duration_ms`, `errors`, and `fallback_decisions` (without logging API keys or raw document text), integrates Phase 6 conversation memory, and preserves the basic RAG pipeline as a fallback.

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

   RAG_MODE=basic
   AGENT_MAX_RETRIES=2
   ```
3. Ensure Ollama is running locally with `nomic-embed-text` (and `qwen2.5:3b-instruct` if using the local fallback):
   ```powershell
   ollama pull nomic-embed-text
   ollama pull qwen2.5:3b-instruct
   ```
4. The first run of `hybrid+rerank` automatically downloads and caches `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face Hub locally.

## Streamlit Web UI (Phase 9)

Launch the interactive Streamlit interface (`app.py`):

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

### UI Features & Usage

- **Conversation Management**: Create new conversations, switch between previous SQLite-backed sessions, delete individual conversations, or clear the active chat from the main header.
- **Document Management**: Upload multiple `.pdf`, `.txt`, and `.docx` files in the sidebar with live ingestion progress, SHA-256 duplicate protection, chunk/page metadata inspection, and one-click Qdrant vector deletion.
- **Basic & Agentic Modes**: Toggle between linear **Basic RAG** and LangGraph **Agentic RAG** (`--mode` equivalent) and optionally view operational execution metrics (query class, workflow path, retrieval attempts, chunk counts, and context evaluation status).
- **Configurable Settings**: Adjust retrieval strategy (`semantic`, `hybrid`, `hybrid+rerank`), `top_k`, dense score threshold, document file filter, generation provider/model (`gemini` / `ollama` + fallback), and conversation memory limits.
- **Expandable Citations**: Every document-grounded answer renders expandable citation cards displaying source filename, page number (when available), retrieval score, and snippet text.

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

### 4. Agentic RAG Mode (LangGraph)
```powershell
# Single query using the LangGraph agentic workflow
.\venv\Scripts\python.exe main.py --query "How does hybrid search work?" --mode agentic

# Shortcut flag with custom retry limit and persistent conversation session
.\venv\Scripts\python.exe main.py --query "Where is it used?" --agentic --max-retries 2 --conversation ml-session

# Interactive chat in agentic mode
.\venv\Scripts\python.exe main.py --chat --mode agentic --retrieval hybrid+rerank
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

Latest verified test run: `40 passed in 127.37s` across `tests/test_agentic_rag.py` (7), `tests/test_conversation_memory.py` (9), `tests/test_gemini_generation.py` (6), `tests/test_hybrid_rerank.py` (7), `tests/test_ingestion_pipeline.py` (3), `tests/test_rag_pipeline.py` (3), and `tests/test_streamlit_ui.py` (5).
