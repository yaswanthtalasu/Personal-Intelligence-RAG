"""Phase 1-5 entrypoint: ingest documents locally, retrieve (semantic/hybrid/rerank), and answer."""

from __future__ import annotations

import argparse
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from llama_index.core.schema import Document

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
) -> RAGResponse:
    """Run primary generation, optionally falling back to LocalOllamaGenerator."""
    try:
        return generator.generate(query=question, contexts=contexts)
    except GenerationError as exc:
        if not fallback_to_ollama or isinstance(generator, LocalOllamaGenerator):
            raise
        logger.warning(
            "Primary generator '%s' failed (%s). Falling back to LocalOllamaGenerator.",
            generator.model_name,
            exc,
        )
        return LocalOllamaGenerator().generate(query=question, contexts=contexts)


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
) -> RAGResponse:
    """Run configurable retrieval and grounded generation for a single question."""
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

    with RetrievalPipeline(
        config=config,
        embedder=ollama_embedder,
        reranker=reranker,
        storage_path=storage_path,
        collection_name=collection_name,
    ) as pipeline:
        contexts = pipeline.retrieve(query=question, file_name=file_name)

    return _generate_with_optional_fallback(
        question=question,
        contexts=contexts,
        generator=active_generator,
        fallback_to_ollama=fallback_to_ollama,
    )


def _print_response(response: RAGResponse) -> None:
    """Pretty-print a RAGResponse and its cited sources."""
    print(f"\nAnswer ({response.model}):\n{response.answer}")
    if response.sources:
        print("\nSources:")
        for src in response.sources:
            print(f"  [{src['index']}] {src['label']} (score: {src['score']:.4f})")
    print()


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
) -> None:
    """Start an interactive terminal Q&A loop over indexed documents."""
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

    print(
        f"Personal Intelligence RAG — Interactive Chat [{generator.model_name} | {config.strategy}] "
        "(type 'exit' or 'quit' to stop)"
    )
    with RetrievalPipeline(
        config=config,
        embedder=embedder,
        storage_path=storage_path,
        collection_name=collection_name,
    ) as pipeline:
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

            contexts = pipeline.retrieve(query=question, file_name=file_name)
            response = _generate_with_optional_fallback(
                question=question,
                contexts=contexts,
                generator=generator,
                fallback_to_ollama=fallback_to_ollama,
            )
            _print_response(response)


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
        help="Model override for the selected provider (e.g., gemini-2.5-flash or qwen2.5:3b-instruct).",
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Automatically fall back to LocalOllamaGenerator if Gemini generation fails.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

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

    if args.query:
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
        )
        _print_response(response)
    elif args.chat:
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
        )
