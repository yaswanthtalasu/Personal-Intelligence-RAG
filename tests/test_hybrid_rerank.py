"""Unit and integration tests for Phase 4 & 5: Hybrid Search, Reranking, and Evaluation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from main import answer_question, ingest_path
from src.database import DEFAULT_COLLECTION_NAME, QdrantVectorStore
from src.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    HybridRetriever,
    RerankerError,
    RetrievalConfig,
    RetrievalPipeline,
    RetrievedChunk,
    normalize_strategy,
    reciprocal_rank_fusion,
)
from src.retrieval.evaluation import (
    EvaluationCase,
    compute_mrr,
    compute_recall_at_k,
    evaluate_pipeline,
    format_evaluation_report,
)


def _make_chunk(
    chunk_id: str,
    text: str,
    score: float = 0.0,
    file_name: str = "doc.pdf",
    page_number: int | None = 1,
    chunk_index: int = 0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata={
            "file_name": file_name,
            "page_number": page_number,
            "chunk_index": chunk_index,
        },
    )


def test_bm25_retriever_keyword_matching_and_file_filter() -> None:
    """BM25 matches exact keywords, respects file_name filtering, and handles edge cases."""
    chunks = [
        _make_chunk("c1", "Error code ERR-9042 indicates a local lock conflict.", file_name="ops.txt", page_number=None),
        _make_chunk("c2", "Qdrant Local Mode persists vectors on disk.", file_name="arch.pdf", page_number=2),
        _make_chunk("c3", "Error code ERR-1001 indicates invalid configuration.", file_name="arch.pdf", page_number=3),
    ]
    retriever = BM25Retriever(chunks=chunks, top_k=5)

    hits = retriever.retrieve("ERR-9042 lock")
    assert len(hits) >= 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].file_name == "ops.txt"

    filtered = retriever.retrieve("Error code", file_name="arch.pdf")
    assert len(filtered) == 1
    assert filtered[0].chunk_id == "c3"

    assert retriever.retrieve("nonexistent_token_xyz") == []
    with pytest.raises(ValueError):
        retriever.retrieve("   ")

    empty_retriever = BM25Retriever(chunks=[])
    assert empty_retriever.retrieve("anything") == []


def test_reciprocal_rank_fusion_merges_deduplicates_and_preserves_metadata() -> None:
    """RRF combines dense and sparse rankings, boosts shared items, and deduplicates."""
    dense = [
        _make_chunk("a", "Chunk A text", score=0.95, file_name="a.pdf", page_number=1),
        _make_chunk("b", "Chunk B text", score=0.80, file_name="b.pdf", page_number=2),
    ]
    sparse = [
        _make_chunk("b", "Chunk B text", score=12.4, file_name="b.pdf", page_number=2),
        _make_chunk("c", "Chunk C text", score=9.1, file_name="c.txt", page_number=None),
    ]

    fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60, top_k=5)
    assert [c.chunk_id for c in fused] == ["b", "a", "c"]
    assert len({c.chunk_id for c in fused}) == 3
    assert fused[0].citation_label == "b.pdf (page 2)"
    assert fused[2].citation_label == "c.txt"
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_hybrid_retriever_independent_fusion() -> None:
    """HybridRetriever fuses mocked dense hits and BM25 sparse hits cleanly."""
    c_dense = _make_chunk("c1", "Semantic match about vector storage.", score=0.9, file_name="guide.pdf", page_number=1)
    c_both = _make_chunk("c2", "Hybrid fusion combines Qdrant and BM25.", score=0.85, file_name="guide.pdf", page_number=2)
    c_sparse = _make_chunk("c3", "Exact identifier XYZ-789 deployment flag.", score=0.0, file_name="ops.txt", page_number=None)

    mock_semantic = MagicMock()
    mock_semantic.retrieve.return_value = [c_dense, c_both]
    bm25 = BM25Retriever(chunks=[c_dense, c_both, c_sparse], top_k=5)

    hybrid = HybridRetriever(
        semantic_retriever=mock_semantic,
        bm25_retriever=bm25,
        dense_top_k=5,
        sparse_top_k=5,
        rrf_k=60,
        top_k=3,
    )
    results = hybrid.retrieve("XYZ-789 Qdrant BM25")
    ids = [r.chunk_id for r in results]
    assert "c2" in ids
    assert "c3" in ids
    assert len(ids) == len(set(ids))


def test_cross_encoder_reranker_scores_sorts_and_handles_errors() -> None:
    """CrossEncoderReranker sorts by cross-encoder score, preserves metadata, and handles failures."""
    chunks = [
        _make_chunk("c1", "Unrelated filler paragraph.", score=0.9, file_name="a.pdf", page_number=1),
        _make_chunk("c2", "Exact answer about Qdrant hybrid reranking.", score=0.4, file_name="b.pdf", page_number=4),
        _make_chunk("c3", "Low relevance snippet.", score=0.5, file_name="c.txt", page_number=None),
    ]

    fake_model = MagicMock()
    fake_model.predict.return_value = [0.1, 4.8, -1.2]

    reranker = CrossEncoderReranker(top_k=2, score_threshold=0.0, model=fake_model)
    reranked = reranker.rerank("How does Qdrant hybrid reranking work?", chunks)

    assert [c.chunk_id for c in reranked] == ["c2", "c1"]
    assert reranked[0].score == pytest.approx(4.8)
    assert reranked[0].file_name == "b.pdf"
    assert reranked[0].page_number == 4
    assert reranked[0].citation_label == "b.pdf (page 4)"

    # Empty chunk list skips model inference cleanly.
    assert reranker.rerank("Any query", []) == []

    # Model-loading failure raises RerankerError.
    broken_reranker = CrossEncoderReranker(model_name="nonexistent/invalid-model-id")
    broken_reranker._get_model = MagicMock(side_effect=RerankerError("load failed"))
    with pytest.raises(RerankerError):
        broken_reranker.rerank("query", chunks)


def test_retrieval_pipeline_strategies_and_semantic_fallback(tmp_path: Path) -> None:
    """RetrievalPipeline dispatches strategies and falls back to semantic when configured."""
    assert normalize_strategy("hybrid + reranking") == "hybrid+rerank"
    assert normalize_strategy("hybrid+rerank") == "hybrid+rerank"
    assert normalize_strategy("hybrid") == "hybrid"
    assert normalize_strategy("semantic") == "semantic"

    with pytest.raises(ValueError):
        normalize_strategy("invalid-strategy")

    # Build a small Qdrant store with mocked embedder.
    qdrant_dir = tmp_path / "qdrant"
    mock_embedder = MagicMock()
    mock_embedder.embed_texts.return_value = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    mock_embedder.embed_text.return_value = [1.0, 0.0, 0.0]

    with QdrantVectorStore(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
        store.upsert_chunks(
            texts=["Alpha chunk on vector search.", "Beta chunk on keyword ERR-55."],
            embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"file_name": "alpha.txt", "file_path": "alpha.txt", "page_number": None, "chunk_index": 0},
                {"file_name": "beta.txt", "file_path": "beta.txt", "page_number": None, "chunk_index": 0},
            ],
        )

        # Fallback to semantic when reranker raises RerankerError.
        broken_reranker = MagicMock()
        broken_reranker.rerank.side_effect = RerankerError("model unavailable")

        pipeline = RetrievalPipeline(
            config=RetrievalConfig(strategy="hybrid+rerank", top_k=2, fallback_to_semantic=True),
            embedder=mock_embedder,
            store=store,
            reranker=broken_reranker,
        )
        fallback_hits = pipeline.retrieve("vector search")
        assert len(fallback_hits) >= 1
        assert fallback_hits[0].file_name == "alpha.txt"


def test_evaluation_metrics_and_report_formatting() -> None:
    """Recall@K, MRR, and Markdown report generation are computed accurately."""
    assert compute_recall_at_k(["c1", "c2", "c3"], {"c2", "c4"}, k=2) == pytest.approx(0.5)
    assert compute_mrr(["c1", "c2", "c3"], {"c2", "c4"}) == pytest.approx(0.5)
    assert compute_mrr(["c1", "c3"], {"c2"}) == pytest.approx(0.0)

    mock_pipeline = MagicMock()
    mock_pipeline.config = RetrievalConfig(strategy="hybrid", top_k=2)
    mock_pipeline.retrieve.side_effect = [
        [_make_chunk("c1", "t1"), _make_chunk("c2", "t2")],
        [_make_chunk("c9", "t9"), _make_chunk("c3", "t3")],
    ]
    cases = [
        EvaluationCase(query="q1", relevant_chunk_ids={"c1"}),
        EvaluationCase(query="q2", relevant_chunk_ids={"c3"}),
    ]
    summary = evaluate_pipeline(mock_pipeline, cases, k=2)
    assert summary.recall_at_k == pytest.approx(1.0)
    assert summary.mrr == pytest.approx(0.75)
    assert summary.avg_latency_ms >= 0.0

    report = format_evaluation_report([summary])
    assert "| `hybrid` | 1.000 | 0.750 |" in report


def test_end_to_end_hybrid_rerank_with_mocked_gemini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration test: ingest docs, run hybrid+rerank retrieval, and answer via mocked Gemini."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    qdrant_dir = tmp_path / "qdrant_storage"

    (docs_dir / "incident.txt").write_text(
        "Incident Runbook: Error code ERR-4091 means the local Qdrant port is locked.",
        encoding="utf-8",
    )
    (docs_dir / "overview.txt").write_text(
        "System Overview: Personal Intelligence RAG uses Ollama nomic-embed-text embeddings.",
        encoding="utf-8",
    )

    ingest_path(input_path=docs_dir, storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME)

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="ERR-4091 indicates the local Qdrant port is locked [1]."
    )
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("src.generation.gemini_generator.genai.Client", lambda api_key: mock_client)

    fake_cross_encoder = MagicMock()
    fake_cross_encoder.predict.side_effect = lambda pairs: [
        5.0 if "ERR-4091" in chunk_text else 0.2 for _, chunk_text in pairs
    ]
    reranker = CrossEncoderReranker(top_k=2, model=fake_cross_encoder)

    response = answer_question(
        question="What does error code ERR-4091 mean?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        retrieval_strategy="hybrid+rerank",
        top_k=2,
        reranker=reranker,
    )
    assert "ERR-4091" in response.answer
    assert response.sources[0]["file_name"] == "incident.txt"
