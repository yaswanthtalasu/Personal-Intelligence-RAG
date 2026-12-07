"""Evaluation metrics and comparison report for semantic, hybrid, and reranked retrieval."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.database import DEFAULT_COLLECTION_NAME, QdrantVectorStore
from src.embeddings import LocalOllamaEmbedder
from src.retrieval.pipeline import (
    STRATEGY_HYBRID,
    STRATEGY_HYBRID_RERANK,
    STRATEGY_SEMANTIC,
    RetrievalConfig,
    RetrievalPipeline,
)
from src.retrieval.reranker import CrossEncoderReranker


@dataclass(slots=True)
class EvaluationCase:
    """A single benchmark query paired with its ground-truth relevant chunk IDs."""

    query: str
    relevant_chunk_ids: set[str]


@dataclass(slots=True)
class StrategyEvaluation:
    """Aggregated Recall@K, MRR, and latency metrics for one retrieval strategy."""

    strategy: str
    k: int
    recall_at_k: float
    mrr: float
    avg_latency_ms: float
    num_queries: int


def compute_recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Return Recall@K = |retrieved[:k] ∩ relevant| / |relevant|."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_ids:
        return 0.0
    hits = set(retrieved_ids[:k]) & relevant_ids
    return len(hits) / len(relevant_ids)


def compute_mrr(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """Return Reciprocal Rank (1 / rank) of the first relevant result, or 0.0."""
    if not relevant_ids:
        return 0.0
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_pipeline(
    pipeline: RetrievalPipeline,
    cases: Sequence[EvaluationCase],
    k: int | None = None,
) -> StrategyEvaluation:
    """Evaluate a RetrievalPipeline across benchmark queries and record latency."""
    if not cases:
        raise ValueError("Evaluation cases cannot be empty.")

    effective_k = k if k is not None else pipeline.config.top_k
    recalls: list[float] = []
    mrrs: list[float] = []
    latencies_ms: list[float] = []

    for case in cases:
        start = time.perf_counter()
        results = pipeline.retrieve(case.query)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        retrieved_ids = [item.chunk_id for item in results]
        recalls.append(compute_recall_at_k(retrieved_ids, case.relevant_chunk_ids, effective_k))
        mrrs.append(compute_mrr(retrieved_ids, case.relevant_chunk_ids))
        latencies_ms.append(elapsed_ms)

    count = len(cases)
    return StrategyEvaluation(
        strategy=pipeline.config.strategy,
        k=effective_k,
        recall_at_k=sum(recalls) / count,
        mrr=sum(mrrs) / count,
        avg_latency_ms=sum(latencies_ms) / count,
        num_queries=count,
    )


def format_evaluation_report(results: Sequence[StrategyEvaluation]) -> str:
    """Format strategy comparison metrics into a readable Markdown table."""
    if not results:
        return "No evaluation results."

    k_val = results[0].k
    lines = [
        f"| Strategy | Recall@{k_val} | MRR | Avg Latency (ms) | Queries |",
        "|---|---:|---:|---:|---:|",
    ]
    for res in results:
        lines.append(
            f"| `{res.strategy}` | {res.recall_at_k:.3f} | {res.mrr:.3f} "
            f"| {res.avg_latency_ms:.2f} | {res.num_queries} |"
        )
    return "\n".join(lines)


def run_benchmark(
    top_k: int = 3,
    dense_top_k: int = 6,
    sparse_top_k: int = 6,
) -> list[StrategyEvaluation]:
    """Run a deterministic local benchmark comparing semantic, hybrid, and hybrid+rerank."""
    corpus = [
        {
            "text": "Troubleshooting note: Error code ERR-9041 occurs when an invalid collection name is passed.",
            "metadata": {"file_name": "err_9041.txt", "file_path": "err_9041.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "Troubleshooting note: Error code ERR-9042 means the local Qdrant lock file is held by another process.",
            "metadata": {"file_name": "err_9042.txt", "file_path": "err_9042.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "Troubleshooting note: Error code ERR-9043 indicates the vector dimension does not match collection config.",
            "metadata": {"file_name": "err_9043.txt", "file_path": "err_9043.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "General database troubleshooting guide: check disk permissions, port locks, and storage directories.",
            "metadata": {"file_name": "db_general.txt", "file_path": "db_general.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "The deployment pipeline codename Orion-77 triggers automated nightly integration checks on staging.",
            "metadata": {"file_name": "ci_orion.txt", "file_path": "ci_orion.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "The legacy deployment pipeline codename Vega-12 runs weekly manual smoke verification.",
            "metadata": {"file_name": "ci_vega.txt", "file_path": "ci_vega.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "Ollama serves the nomic-embed-text model locally on port 11434 to produce 768-dim vectors.",
            "metadata": {"file_name": "embeddings.txt", "file_path": "embeddings.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "Cross-encoder reranking scores query and document pairs jointly for fine-grained relevance ordering.",
            "metadata": {"file_name": "reranking.txt", "file_path": "reranking.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "Reciprocal Rank Fusion merges dense and sparse ranked lists using 1 / (k + rank) without score calibration.",
            "metadata": {"file_name": "fusion.txt", "file_path": "fusion.txt", "page_number": None, "chunk_index": 0},
        },
        {
            "text": "Weekly team standup is scheduled every Tuesday morning at 09:30 UTC.",
            "metadata": {"file_name": "meetings.txt", "file_path": "meetings.txt", "page_number": None, "chunk_index": 0},
        },
    ]

    embedder = LocalOllamaEmbedder()
    texts = [doc["text"] for doc in corpus]
    metadatas = [doc["metadata"] for doc in corpus]
    vectors = embedder.embed_texts(texts)

    # Pre-warm the cross-encoder model so latency reflects query inference rather than cold disk load.
    reranker = CrossEncoderReranker(top_k=top_k)
    reranker._get_model()

    with tempfile.TemporaryDirectory() as tmp_dir:
        storage_dir = Path(tmp_dir) / "qdrant_bench"
        with QdrantVectorStore(storage_path=storage_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
            store.upsert_chunks(texts=texts, embeddings=vectors, metadatas=metadatas)
            stored_chunks = store.get_all_chunks()
            id_by_file = {c["metadata"]["file_name"]: c["id"] for c in stored_chunks}

            cases = [
                EvaluationCase(
                    query="ERR-9042",
                    relevant_chunk_ids={id_by_file["err_9042.txt"]},
                ),
                EvaluationCase(
                    query="Orion-77",
                    relevant_chunk_ids={id_by_file["ci_orion.txt"]},
                ),
                EvaluationCase(
                    query="Which local port and vector dimension does nomic-embed-text use?",
                    relevant_chunk_ids={id_by_file["embeddings.txt"]},
                ),
                EvaluationCase(
                    query="How does a cross-encoder improve ranking quality?",
                    relevant_chunk_ids={id_by_file["reranking.txt"]},
                ),
                EvaluationCase(
                    query="How does RRF combine dense and sparse ranked lists?",
                    relevant_chunk_ids={id_by_file["fusion.txt"]},
                ),
            ]

            results: list[StrategyEvaluation] = []
            for strategy in (STRATEGY_SEMANTIC, STRATEGY_HYBRID, STRATEGY_HYBRID_RERANK):
                config = RetrievalConfig(
                    strategy=strategy,
                    top_k=top_k,
                    dense_top_k=dense_top_k,
                    sparse_top_k=sparse_top_k,
                )
                pipeline = RetrievalPipeline(
                    config=config,
                    embedder=embedder,
                    store=store,
                    reranker=reranker,
                )
                results.append(evaluate_pipeline(pipeline, cases, k=top_k))
            return results


if __name__ == "__main__":
    benchmark_results = run_benchmark()
    print(format_evaluation_report(benchmark_results))
