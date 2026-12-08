"""Phase 1-7 entrypoint: ingest documents, retrieve, rewrite follow-ups, and run basic/agentic RAG."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from llama_index.core.schema import Document

from src.agents import (
    DEFAULT_RAG_MODE,
    SUPPORTED_RAG_MODES,
    AgenticRAGConfig,
    AgenticRAGService,
)
from src.database import DEFAULT_COLLECTION_NAME, DEFAULT_STORAGE_PATH, QdrantVectorStore
from src.embeddings import LocalOllamaEmbedder
from src.generation import (
    SUPPORTED_PROVIDERS,
    AnswerGenerator,
    GenerationError,
    LocalOllamaGenerator,
    RAGResponse,
    create_generator,
)
from src.ingestion import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunker,
    DocumentLoadError,
    load_directory,
    load_document,
)
from src.memory import (
    ConversationManager,
    ConversationNotFoundError,
    MemoryManager,
    QueryRewriter,
)
from src.retrieval import (
    DEFAULT_DENSE_TOP_K,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RRF_K,
    DEFAULT_SPARSE_TOP_K,
    DEFAULT_TOP_K,
    STRATEGY_HYBRID_RERANK,
    SUPPORTED_RETRIEVAL_STRATEGIES,
    BaseReranker,
    RetrievalConfig,
    RetrievalPipeline,
    RetrievedChunk,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _group_documents_by_file(documents: list[Document]) -> dict[str, list[Document]]:
    """Group LlamaIndex Documents (e.g., multiple PDF pages) by source file_path."""
    grouped: dict[str, list[Document]] = defaultdict(list)
    for doc in documents:
        file_path = str(doc.metadata.get("file_path") or doc.metadata.get("file_name"))
        grouped[file_path].append(doc)
    return dict(grouped)


def ingest_path(
    input_path: str | Path = "data/documents",
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedder: LocalOllamaEmbedder | None = None,
) -> dict[str, int]:
    """Run the Phase 1 ingestion pipeline on a single file or a directory.

    Returns summary counts: files_processed, files_skipped, chunks_indexed.
    """
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: '{target}'")

    if target.is_file():
        try:
            documents = load_document(target)
        except DocumentLoadError as exc:
            logger.error("Failed to load '%s': %s", target, exc)
            documents = []
    else:
        documents = load_directory(target)

    if not documents:
        logger.warning("No extractable document content found at '%s'.", target)
        return {"files_processed": 0, "files_skipped": 0, "chunks_indexed": 0}

    grouped_docs = _group_documents_by_file(documents)
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    ollama_embedder = embedder or LocalOllamaEmbedder()

    files_processed = 0
    files_skipped = 0
    chunks_indexed = 0

    with QdrantVectorStore(storage_path=storage_path, collection_name=collection_name) as store:
        for file_path, file_docs in grouped_docs.items():
            file_hash = str(file_docs[0].metadata.get("file_hash", ""))
            file_name = str(file_docs[0].metadata.get("file_name", file_path))

            if file_hash and store.is_document_indexed(file_path=file_path, file_hash=file_hash):
                logger.info("Skipping unchanged document '%s' (already indexed).", file_name)
                files_skipped += 1
                continue

            chunks = chunker.chunk_documents(file_docs)
            if not chunks:
                logger.warning("No chunks generated for '%s'; skipping.", file_name)
                files_skipped += 1
                continue

            texts = [chunk.get_content() for chunk in chunks]
            metadatas = [dict(chunk.metadata) for chunk in chunks]
            vectors = ollama_embedder.embed_texts(texts)

            # Remove any stale chunks for this file_path before upserting updated chunks.
            store.delete_document(file_path=file_path)
            inserted = store.upsert_chunks(texts=texts, embeddings=vectors, metadatas=metadatas)

            logger.info("Indexed '%s': %d chunks stored in '%s'.", file_name, inserted, collection_name)
            files_processed += 1
            chunks_indexed += inserted

    return {
        "files_processed": files_processed,
        "files_skipped": files_skipped,
        "chunks_indexed": chunks_indexed,
    }


def _generate_with_optional_fallback(
    question: str,
    contexts: Sequence[RetrievedChunk],
    generator: AnswerGenerator,
    fallback_to_ollama: bool = False,
    conversation_history: str | Sequence[Any] | None = None,
) -> RAGResponse:
    """Run primary generation, optionally falling back to LocalOllamaGenerator."""
    gen_kwargs: dict[str, Any] = {"query": question, "contexts": contexts}
    if conversation_history:
        gen_kwargs["conversation_history"] = conversation_history

    try:
        return generator.generate(**gen_kwargs)
    except GenerationError as exc:
        if not fallback_to_ollama or isinstance(generator, LocalOllamaGenerator):
            raise
        logger.warning(
            "Primary generator '%s' failed (%s). Falling back to LocalOllamaGenerator.",
            generator.model_name,
            exc,
        )
        return LocalOllamaGenerator().generate(**gen_kwargs)


def _run_rag_turn(
    question: str,
    pipeline: RetrievalPipeline,
    generator: AnswerGenerator,
    file_name: str | None = None,
    fallback_to_ollama: bool = False,
    conversation_id: str | None = None,
    memory_manager: MemoryManager | None = None,
    query_rewriter: QueryRewriter | None = None,
) -> RAGResponse:
    """Execute one RAG turn, optionally loading memory, rewriting, and persisting."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must be a non-empty string.")

    if conversation_id is None:
        contexts = pipeline.retrieve(query=cleaned_question, file_name=file_name)
        return _generate_with_optional_fallback(
            question=cleaned_question,
            contexts=contexts,
            generator=generator,
            fallback_to_ollama=fallback_to_ollama,
        )

    if memory_manager is None:
        raise ValueError("memory_manager is required when conversation_id is provided.")

    conv_manager = memory_manager.conversation_manager
    conv_record = conv_manager.get_or_create_conversation(conversation_id=conversation_id)
    active_conv_id = conv_record.id

    memory_ctx = memory_manager.build_context(
        conversation_id=active_conv_id,
        current_query=cleaned_question,
    )

    rewriter = query_rewriter or QueryRewriter()
    rewrite_result = rewriter.rewrite_detailed(
        query=cleaned_question,
        history=memory_ctx.messages,
    )
    search_query = rewrite_result.rewritten_query

    contexts = pipeline.retrieve(query=search_query, file_name=file_name)
    response = _generate_with_optional_fallback(
        question=search_query,
        contexts=contexts,
        generator=generator,
        fallback_to_ollama=fallback_to_ollama,
        conversation_history=memory_ctx.formatted_history or None,
    )
    response.query = cleaned_question
    response.conversation_id = active_conv_id
    response.rewritten_query = (
        search_query if search_query != cleaned_question else None
    )

    conv_manager.save_turn(
        conversation_id=active_conv_id,
        user_message=cleaned_question,
        assistant_message=response.answer,
    )
    return response


def _build_retrieval_config(
    retrieval_strategy: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    dense_top_k: int = DEFAULT_DENSE_TOP_K,
    sparse_top_k: int = DEFAULT_SPARSE_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
    score_threshold: float | None = None,
    rerank_threshold: float | None = None,
    reranker_model: str | None = None,
    fallback_to_semantic: bool = True,
) -> RetrievalConfig:
    return RetrievalConfig(
        strategy=retrieval_strategy or os.getenv("RETRIEVAL_STRATEGY", STRATEGY_HYBRID_RERANK),
        top_k=top_k,
        dense_top_k=dense_top_k,
        sparse_top_k=sparse_top_k,
        rrf_k=rrf_k,
        score_threshold=score_threshold,
        rerank_threshold=rerank_threshold,
        reranker_model=reranker_model or os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL),
        fallback_to_semantic=fallback_to_semantic,
    )


def _resolve_rag_mode(rag_mode: str | None = None) -> str:
    """Resolve and validate the selected RAG orchestration mode ('basic' or 'agentic')."""
    selected = (rag_mode or os.getenv("RAG_MODE", DEFAULT_RAG_MODE)).strip().lower()
    if selected not in SUPPORTED_RAG_MODES:
        raise ValueError(
            f"Unsupported RAG mode '{selected}'. "
            f"Choose from: {', '.join(SUPPORTED_RAG_MODES)}."
        )
    return selected


def answer_question(
    question: str,
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float | None = None,
    file_name: str | None = None,
    embedder: LocalOllamaEmbedder | None = None,
    generator: AnswerGenerator | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    fallback_to_ollama: bool = False,
    retrieval_config: RetrievalConfig | None = None,
    retrieval_strategy: str | None = None,
    dense_top_k: int = DEFAULT_DENSE_TOP_K,
    sparse_top_k: int = DEFAULT_SPARSE_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
    rerank_threshold: float | None = None,
    reranker_model: str | None = None,
    reranker: BaseReranker | None = None,
    conversation_id: str | None = None,
    memory_db_path: str | Path | None = None,
    memory_manager: MemoryManager | None = None,
    query_rewriter: QueryRewriter | None = None,
    enable_query_rewriting: bool | None = None,
    max_memory_messages: int | None = None,
    max_memory_tokens: int | None = None,
    rag_mode: str | None = None,
    max_retries: int | None = None,
    agent_llm_client: Any | None = None,
) -> RAGResponse:
    """Run configurable retrieval and grounded generation in 'basic' or 'agentic' mode."""
    selected_mode = _resolve_rag_mode(rag_mode)
    ollama_embedder = embedder or LocalOllamaEmbedder()
    active_generator = generator or create_generator(provider=provider, model_name=model_name)
    config = retrieval_config or _build_retrieval_config(
        retrieval_strategy=retrieval_strategy,
        top_k=top_k,
        dense_top_k=dense_top_k,
        sparse_top_k=sparse_top_k,
        rrf_k=rrf_k,
        score_threshold=score_threshold,
        rerank_threshold=rerank_threshold,
        reranker_model=reranker_model,
    )

    owns_memory = conversation_id is not None and memory_manager is None
    active_memory = memory_manager or (
        MemoryManager(
            db_path=memory_db_path,
            max_messages=max_memory_messages,
            max_tokens=max_memory_tokens,
        )
        if conversation_id is not None
        else None
    )
    active_rewriter = query_rewriter or (
        QueryRewriter(enabled=enable_query_rewriting)
        if (conversation_id is not None or selected_mode == "agentic")
        else None
    )

    try:
        with RetrievalPipeline(
            config=config,
            embedder=ollama_embedder,
            reranker=reranker,
            storage_path=storage_path,
            collection_name=collection_name,
        ) as pipeline:
            if selected_mode == "agentic":
                agent_service = AgenticRAGService(
                    pipeline=pipeline,
                    generator=active_generator,
                    memory_manager=active_memory,
                    query_rewriter=active_rewriter,
                    config=AgenticRAGConfig.from_env(max_retries=max_retries),
                    fallback_to_ollama=fallback_to_ollama,
                    llm_client=agent_llm_client,
                )
                return agent_service.run(
                    question=question,
                    conversation_id=conversation_id,
                    file_name=file_name,
                )

            return _run_rag_turn(
                question=question,
                pipeline=pipeline,
                generator=active_generator,
                file_name=file_name,
                fallback_to_ollama=fallback_to_ollama,
                conversation_id=conversation_id,
                memory_manager=active_memory,
                query_rewriter=active_rewriter,
            )
    finally:
        if owns_memory and active_memory is not None:
            active_memory.close()


def _print_response(response: RAGResponse) -> None:
    """Pretty-print a RAGResponse and its cited sources."""
    if response.conversation_id:
        print(f"\nConversation ID: {response.conversation_id}")
    if response.rewritten_query:
        print(f"Rewritten Query: {response.rewritten_query}")
    if response.execution_metadata:
        meta = response.execution_metadata
        nodes = " -> ".join(meta.get("executed_nodes") or [])
        print(
            "Agent Trace: "
            f"category={meta.get('query_category', 'n/a')} | "
            f"attempts={meta.get('retrieval_attempts', 0)} | "
            f"chunks={meta.get('retrieved_chunk_count', 0)} | "
            f"duration={meta.get('duration_ms', 0.0)}ms"
            + (f" | nodes=[{nodes}]" if nodes else "")
        )
    print(f"\nAnswer ({response.model}):\n{response.answer}")
    if response.sources:
        print("\nSources:")
        for src in response.sources:
            print(f"  [{src['index']}] {src['label']} (score: {src['score']:.4f})")
    print()


def _print_conversations(
    conv_manager: ConversationManager,
    active_conversation_id: str | None = None,
) -> None:
    """Display stored conversations with IDs, titles, message counts, and timestamps."""
    conversations = conv_manager.list_conversations()
    if not conversations:
        print("No stored conversations found.")
        return

    print("\nStored Conversations:")
    for conv in conversations:
        marker = " *" if conv.id == active_conversation_id else ""
        title = conv.title or "(untitled)"
        print(
            f"  - {conv.id}{marker} | {title} "
            f"| messages: {conv.message_count} | updated: {conv.updated_at}"
        )
    print()


def _print_conversation_history(
    conv_manager: ConversationManager,
    conversation_id: str,
    limit: int | None = None,
) -> None:
    """Display messages for a conversation session."""
    messages = conv_manager.load_history(conversation_id, limit=limit)
    if not messages:
        print("(No previous messages in this conversation.)")
        return
    print(f"\nHistory for conversation '{conversation_id}':")
    for msg in messages:
        speaker = "User" if msg.role == "user" else "Assistant"
        print(f"  [{msg.created_at}] {speaker}: {msg.content}")
    print()


def _print_chat_help() -> None:
    """Print interactive chat slash commands."""
    print(
        "\nChat Commands:\n"
        "  /id                   Show active conversation ID\n"
        "  /new [title]          Start a new conversation\n"
        "  /list                 List stored conversations\n"
        "  /resume <id>          Resume an existing conversation\n"
        "  /history              Show messages in the active conversation\n"
        "  /delete <id>          Delete a conversation\n"
        "  /help                 Show this help message\n"
        "  exit | quit | q       Exit chat\n"
    )


def run_interactive_chat(
    storage_path: str | Path = DEFAULT_STORAGE_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float | None = None,
    file_name: str | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    fallback_to_ollama: bool = False,
    retrieval_config: RetrievalConfig | None = None,
    retrieval_strategy: str | None = None,
    dense_top_k: int = DEFAULT_DENSE_TOP_K,
    sparse_top_k: int = DEFAULT_SPARSE_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
    rerank_threshold: float | None = None,
    reranker_model: str | None = None,
    conversation_id: str | None = None,
    resume_existing: bool = False,
    memory_db_path: str | Path | None = None,
    memory_manager: MemoryManager | None = None,
    query_rewriter: QueryRewriter | None = None,
    enable_query_rewriting: bool | None = None,
    max_memory_messages: int | None = None,
    max_memory_tokens: int | None = None,
    rag_mode: str | None = None,
    max_retries: int | None = None,
) -> None:
    """Start an interactive terminal Q&A loop with persistent conversation memory."""
    selected_mode = _resolve_rag_mode(rag_mode)
    embedder = LocalOllamaEmbedder()
    generator = create_generator(provider=provider, model_name=model_name)
    config = retrieval_config or _build_retrieval_config(
        retrieval_strategy=retrieval_strategy,
        top_k=top_k,
        dense_top_k=dense_top_k,
        sparse_top_k=sparse_top_k,
        rrf_k=rrf_k,
        score_threshold=score_threshold,
        rerank_threshold=rerank_threshold,
        reranker_model=reranker_model,
    )

    owns_memory = memory_manager is None
    active_memory = memory_manager or MemoryManager(
        db_path=memory_db_path,
        max_messages=max_memory_messages,
        max_tokens=max_memory_tokens,
    )
    conv_manager = active_memory.conversation_manager
    active_rewriter = query_rewriter or QueryRewriter(enabled=enable_query_rewriting)

    try:
        if resume_existing:
            if not conversation_id:
                raise ValueError("conversation_id is required when resume_existing=True.")
            active_conv = conv_manager.resume_conversation(conversation_id)
        elif conversation_id:
            active_conv = conv_manager.get_or_create_conversation(conversation_id)
        else:
            active_conv = conv_manager.create_conversation()

        active_conv_id = active_conv.id

        print(
            f"Personal Intelligence RAG — Interactive Chat "
            f"[{generator.model_name} | {config.strategy} | {selected_mode}] "
            "(type '/help' for session commands, 'exit' or 'quit' to stop)"
        )
        print(f"Conversation ID: {active_conv_id}")
        if active_conv.message_count > 0:
            _print_conversation_history(conv_manager, active_conv_id, limit=active_memory.max_messages)

        with RetrievalPipeline(
            config=config,
            embedder=embedder,
            storage_path=storage_path,
            collection_name=collection_name,
        ) as pipeline:
            agent_service = (
                AgenticRAGService(
                    pipeline=pipeline,
                    generator=generator,
                    memory_manager=active_memory,
                    query_rewriter=active_rewriter,
                    config=AgenticRAGConfig.from_env(max_retries=max_retries),
                    fallback_to_ollama=fallback_to_ollama,
                )
                if selected_mode == "agentic"
                else None
            )
            while True:
                try:
                    question = input("\nQuestion: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting.")
                    break

                if not question:
                    continue
                if question.lower() in {"exit", "quit", "q"}:
                    print("Goodbye!")
                    break

                if question.startswith("/"):
                    parts = question.split(maxsplit=1)
                    cmd = parts[0].lower()
                    arg = parts[1].strip() if len(parts) > 1 else ""

                    if cmd == "/help":
                        _print_chat_help()
                    elif cmd == "/id":
                        print(f"Active Conversation ID: {active_conv_id}")
                    elif cmd == "/new":
                        new_conv = conv_manager.create_conversation(title=arg or None)
                        active_conv_id = new_conv.id
                        print(f"Started new conversation. Conversation ID: {active_conv_id}")
                    elif cmd == "/list":
                        _print_conversations(conv_manager, active_conversation_id=active_conv_id)
                    elif cmd == "/history":
                        _print_conversation_history(conv_manager, active_conv_id)
                    elif cmd == "/resume":
                        if not arg:
                            print("Usage: /resume <conversation_id>")
                            continue
                        try:
                            resumed = conv_manager.resume_conversation(arg)
                        except ConversationNotFoundError as exc:
                            print(str(exc))
                            continue
                        active_conv_id = resumed.id
                        print(f"Resumed Conversation ID: {active_conv_id}")
                        _print_conversation_history(
                            conv_manager,
                            active_conv_id,
                            limit=active_memory.max_messages,
                        )
                    elif cmd == "/delete":
                        if not arg:
                            print("Usage: /delete <conversation_id>")
                            continue
                        deleted = conv_manager.delete_conversation(arg)
                        if not deleted:
                            print(f"Conversation '{arg}' not found.")
                            continue
                        print(f"Deleted conversation '{arg}'.")
                        if arg == active_conv_id:
                            replacement = conv_manager.create_conversation()
                            active_conv_id = replacement.id
                            print(f"Active conversation deleted. New Conversation ID: {active_conv_id}")
                    else:
                        print(f"Unknown command '{cmd}'. Type '/help' for available commands.")
                    continue

                if agent_service is not None:
                    response = agent_service.run(
                        question=question,
                        conversation_id=active_conv_id,
                        file_name=file_name,
                    )
                else:
                    response = _run_rag_turn(
                        question=question,
                        pipeline=pipeline,
                        generator=generator,
                        file_name=file_name,
                        fallback_to_ollama=fallback_to_ollama,
                        conversation_id=active_conv_id,
                        memory_manager=active_memory,
                        query_rewriter=active_rewriter,
                    )
                _print_response(response)
    finally:
        if owns_memory:
            active_memory.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest documents locally and answer grounded questions with Gemini or Ollama."
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Path to a document file or directory to ingest (default: data/documents when not querying).",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Ask a single question against the indexed knowledge base.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive Q&A session against the indexed knowledge base.",
    )
    parser.add_argument(
        "--storage",
        default=DEFAULT_STORAGE_PATH,
        help=f"Qdrant local storage directory (default: {DEFAULT_STORAGE_PATH}).",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Qdrant collection name (default: {DEFAULT_COLLECTION_NAME}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"SentenceSplitter chunk size (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"SentenceSplitter chunk overlap (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--retrieval",
        choices=list(SUPPORTED_RETRIEVAL_STRATEGIES),
        default=None,
        help="Retrieval strategy: 'semantic', 'hybrid', or 'hybrid+rerank' (default from RETRIEVAL_STRATEGY or hybrid+rerank).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Final number of chunks returned after retrieval/reranking (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--dense-top-k",
        type=int,
        default=DEFAULT_DENSE_TOP_K,
        help=f"Candidate count for dense Qdrant search in hybrid mode (default: {DEFAULT_DENSE_TOP_K}).",
    )
    parser.add_argument(
        "--sparse-top-k",
        type=int,
        default=DEFAULT_SPARSE_TOP_K,
        help=f"Candidate count for sparse BM25 search in hybrid mode (default: {DEFAULT_SPARSE_TOP_K}).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help=f"Reciprocal Rank Fusion constant k (default: {DEFAULT_RRF_K}).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Minimum cosine similarity score for dense retrieval.",
    )
    parser.add_argument(
        "--rerank-threshold",
        type=float,
        default=None,
        help="Minimum cross-encoder relevance score for reranked chunks.",
    )
    parser.add_argument(
        "--reranker-model",
        default=None,
        help=f"Cross-encoder model override (default: {DEFAULT_RERANKER_MODEL}).",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Optional file_name filter for retrieval (e.g., notes.pdf).",
    )
    parser.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default=None,
        help="Generation provider: 'gemini' (primary) or 'ollama' (local fallback).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model override for the selected provider (e.g., gemini-3.5-flash-lite or qwen2.5:3b-instruct).",
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Automatically fall back to LocalOllamaGenerator if Gemini generation fails.",
    )
    parser.add_argument(
        "--conversation",
        default=None,
        help="Conversation ID to use or create for persistent memory.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume an existing conversation ID in interactive chat.",
    )
    parser.add_argument(
        "--list-conversations",
        action="store_true",
        help="List all stored conversations and exit.",
    )
    parser.add_argument(
        "--delete-conversation",
        default=None,
        help="Delete a stored conversation by ID and exit.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="SQLite database path for conversation history (default: CONVERSATION_DB_PATH or ./data/conversations.db).",
    )
    parser.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Disable Gemini follow-up query rewriting for this run.",
    )
    parser.add_argument(
        "--mode",
        choices=list(SUPPORTED_RAG_MODES),
        default=None,
        help="RAG orchestration mode: 'basic' or 'agentic' (default from RAG_MODE or basic).",
    )
    parser.add_argument(
        "--agentic",
        action="store_true",
        help="Shortcut for --mode agentic (LangGraph agentic RAG workflow).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Maximum retrieval retries in agentic mode (default from AGENT_MAX_RETRIES or 2).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.list_conversations:
        with ConversationManager(db_path=args.db_path) as conv_mgr:
            _print_conversations(conv_mgr)
        sys.exit(0)

    if args.delete_conversation:
        with ConversationManager(db_path=args.db_path) as conv_mgr:
            deleted = conv_mgr.delete_conversation(args.delete_conversation)
        if deleted:
            print(f"Deleted conversation '{args.delete_conversation}'.")
            sys.exit(0)
        print(f"Conversation '{args.delete_conversation}' not found.")
        sys.exit(1)

    should_ingest = args.input is not None or (args.query is None and not args.chat)
    if should_ingest:
        summary = ingest_path(
            input_path=args.input or "data/documents",
            storage_path=args.storage,
            collection_name=args.collection,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        logger.info("Ingestion complete: %s", summary)

    rewrite_override = False if args.no_rewrite else None
    rag_mode_override = "agentic" if args.agentic else args.mode

    if args.query:
        if args.resume:
            try:
                with ConversationManager(db_path=args.db_path) as conv_mgr:
                    conv_mgr.resume_conversation(args.resume)
            except ConversationNotFoundError as exc:
                print(f"Error: {exc}")
                sys.exit(1)
        response = answer_question(
            question=args.query,
            storage_path=args.storage,
            collection_name=args.collection,
            top_k=args.top_k,
            score_threshold=args.score_threshold,
            file_name=args.file,
            provider=args.provider,
            model_name=args.model,
            fallback_to_ollama=args.fallback,
            retrieval_strategy=args.retrieval,
            dense_top_k=args.dense_top_k,
            sparse_top_k=args.sparse_top_k,
            rrf_k=args.rrf_k,
            rerank_threshold=args.rerank_threshold,
            reranker_model=args.reranker_model,
            conversation_id=args.resume or args.conversation,
            memory_db_path=args.db_path,
            enable_query_rewriting=rewrite_override,
            rag_mode=rag_mode_override,
            max_retries=args.max_retries,
        )
        _print_response(response)
    elif args.chat:
        try:
            run_interactive_chat(
                storage_path=args.storage,
                collection_name=args.collection,
                top_k=args.top_k,
                score_threshold=args.score_threshold,
                file_name=args.file,
                provider=args.provider,
                model_name=args.model,
                fallback_to_ollama=args.fallback,
                retrieval_strategy=args.retrieval,
                dense_top_k=args.dense_top_k,
                sparse_top_k=args.sparse_top_k,
                rrf_k=args.rrf_k,
                rerank_threshold=args.rerank_threshold,
                reranker_model=args.reranker_model,
                conversation_id=args.resume or args.conversation,
                resume_existing=bool(args.resume),
                memory_db_path=args.db_path,
                enable_query_rewriting=rewrite_override,
                rag_mode=rag_mode_override,
                max_retries=args.max_retries,
            )
        except ConversationNotFoundError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
