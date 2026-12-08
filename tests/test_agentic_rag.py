"""Unit and integration tests for Phase 7: Agentic RAG using LangGraph."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors

from main import answer_question
from src.agents import (
    AgenticRAGConfig,
    AgenticRAGService,
    QueryCategory,
)
from src.database import DEFAULT_COLLECTION_NAME, QdrantVectorStore
from src.generation import GeminiGenerator, LocalOllamaGenerator, RateLimitError
from src.memory import ChatHistoryStore, MemoryManager, QueryRewriter
from src.retrieval import (
    CrossEncoderReranker,
    RetrievalConfig,
    RetrievalPipeline,
    RetrievedChunk,
)


def _chunk(
    chunk_id: str,
    text: str,
    score: float = 0.9,
    file_name: str = "guide.pdf",
    page_number: int | None = 1,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata={
            "file_name": file_name,
            "page_number": page_number,
            "chunk_index": 0,
        },
    )


def _json_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(text=json.dumps(payload))


def test_agentic_general_query_skips_retrieval() -> None:
    """General conversation queries route directly to Direct Response without touching Qdrant."""
    mock_pipeline = MagicMock()
    mock_pipeline.config = RetrievalConfig(strategy="hybrid+rerank", top_k=3)

    agent_client = MagicMock()
    agent_client.models.generate_content.side_effect = [
        _json_response(
            {
                "category": "general_conversation",
                "requires_retrieval": False,
                "reasoning": "Simple greeting.",
            }
        ),
        SimpleNamespace(text="Hello! How can I help you explore your documents today?"),
    ]
    generator = GeminiGenerator(client=agent_client)

    service = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=generator,
        llm_client=agent_client,
    )
    response = service.run("Hello there!")

    mock_pipeline.retrieve.assert_not_called()
    assert "Hello!" in response.answer
    assert response.sources == []
    assert response.execution_metadata is not None
    assert response.execution_metadata["query_category"] == QueryCategory.GENERAL_CONVERSATION.value
    assert response.execution_metadata["executed_nodes"] == ["classify_query", "direct_response"]
    assert response.execution_metadata["retrieval_attempts"] == 0


def test_agentic_document_and_multipart_queries_preserve_citations() -> None:
    """Document & multi-part queries execute full retrieval, evaluation, and cited generation."""
    c1 = _chunk("c1", "Qdrant Local Mode stores vectors on disk.", 0.91, "arch.pdf", 1)
    c2 = _chunk("c2", "BM25 and dense search merge via RRF.", 0.88, "retrieval.pdf", 4)

    mock_pipeline = MagicMock()
    mock_pipeline.config = RetrievalConfig(strategy="hybrid+rerank", top_k=3)
    mock_pipeline.retrieve.return_value = [c1, c2]

    agent_client = MagicMock()
    agent_client.models.generate_content.side_effect = [
        # 1. Document knowledge query
        _json_response(
            {
                "category": "document_knowledge",
                "requires_retrieval": True,
                "reasoning": "Single-topic architecture question.",
            }
        ),
        _json_response({"is_sufficient": True, "reason": "Vector store details present.", "refined_query": None}),
        SimpleNamespace(text="Vectors are stored locally using Qdrant Local Mode [1]."),
        # 2. Multi-part query
        _json_response(
            {
                "category": "multi_part_document",
                "requires_retrieval": True,
                "reasoning": "Asks about both storage and fusion.",
            }
        ),
        _json_response({"is_sufficient": True, "reason": "Both storage and RRF details found.", "refined_query": None}),
        SimpleNamespace(text="Storage uses Qdrant Local Mode [1], and results merge via RRF [2]."),
    ]
    generator = GeminiGenerator(client=agent_client)
    service = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=generator,
        llm_client=agent_client,
    )

    doc_resp = service.run("How are vectors stored?")
    assert doc_resp.execution_metadata["query_category"] == QueryCategory.DOCUMENT_KNOWLEDGE.value
    assert doc_resp.execution_metadata["executed_nodes"] == [
        "classify_query",
        "prepare_query",
        "retrieve",
        "evaluate_context",
        "generate",
    ]
    assert "[1]" in doc_resp.answer
    assert doc_resp.sources[0]["label"] == "arch.pdf (page 1)"

    multi_resp = service.run("How are vectors stored and how are dense and sparse results merged?")
    assert multi_resp.execution_metadata["query_category"] == QueryCategory.MULTI_PART_DOCUMENT.value
    assert "[1]" in multi_resp.answer and "[2]" in multi_resp.answer
    assert len(multi_resp.sources) == 2
    assert multi_resp.sources[1]["label"] == "retrieval.pdf (page 4)"


def test_agentic_insufficient_context_without_retries_does_not_hallucinate() -> None:
    """When retrieval yields no usable context and max_retries=0, return safe fallback."""
    mock_pipeline = MagicMock()
    mock_pipeline.config = RetrievalConfig(strategy="hybrid+rerank", top_k=3)
    mock_pipeline.retrieve.return_value = []

    agent_client = MagicMock()
    agent_client.models.generate_content.return_value = _json_response(
        {
            "category": "document_knowledge",
            "requires_retrieval": True,
            "reasoning": "Needs document lookup.",
        }
    )
    generator = GeminiGenerator(client=agent_client)
    service = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=generator,
        config=AgenticRAGConfig(max_retries=0),
        llm_client=agent_client,
    )

    response = service.run("What is the Mars launch code?")
    assert mock_pipeline.retrieve.call_count == 1
    assert response.sources == []
    assert "could not find enough relevant information" in response.answer.lower()
    assert response.execution_metadata["executed_nodes"][-1] == "insufficient_context"


def test_agentic_successful_retrieval_retry() -> None:
    """Insufficient first retrieval triggers a refined retry that succeeds and generates citations."""
    mock_pipeline = MagicMock()
    mock_pipeline.config = RetrievalConfig(strategy="hybrid+rerank", top_k=2, dense_top_k=5, sparse_top_k=5)
    mock_pipeline.retrieve.side_effect = [
        [_chunk("c0", "Unrelated summary note.", 0.2, "notes.txt", None)],
        [_chunk("c1", "Error code ERR-8812 means the SQLite lock timed out.", 0.95, "ops.txt", None)],
    ]

    agent_client = MagicMock()
    agent_client.models.generate_content.side_effect = [
        _json_response(
            {
                "category": "document_knowledge",
                "requires_retrieval": True,
                "reasoning": "Operational error code lookup.",
            }
        ),
        _json_response(
            {
                "is_sufficient": False,
                "reason": "Initial chunk does not mention ERR-8812.",
                "refined_query": "ERR-8812 SQLite error code",
            }
        ),
        _json_response(
            {
                "is_sufficient": True,
                "reason": "Found exact definition of ERR-8812.",
                "refined_query": None,
            }
        ),
        SimpleNamespace(text="ERR-8812 indicates a SQLite lock timeout [1]."),
    ]
    generator = GeminiGenerator(client=agent_client)
    service = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=generator,
        config=AgenticRAGConfig(max_retries=2),
        llm_client=agent_client,
    )

    response = service.run("What does ERR-8812 mean?")
    assert mock_pipeline.retrieve.call_count == 2
    assert mock_pipeline.retrieve.call_args_list[1].kwargs["query"] == "ERR-8812 SQLite error code"
    # Verify original config was restored cleanly after broadened retry.
    assert mock_pipeline.config.top_k == 2
    assert response.execution_metadata["retrieval_attempts"] == 2
    assert response.execution_metadata["retry_count"] == 1
    assert response.execution_metadata["executed_nodes"] == [
        "classify_query",
        "prepare_query",
        "retrieve",
        "evaluate_context",
        "retrieve",
        "evaluate_context",
        "generate",
    ]
    assert "ERR-8812" in response.answer
    assert response.sources[0]["file_name"] == "ops.txt"


def test_agentic_max_retry_limit_prevents_infinite_loops() -> None:
    """Workflow terminates cleanly at insufficient_context once max_retries is reached."""
    mock_pipeline = MagicMock()
    mock_pipeline.config = RetrievalConfig(strategy="hybrid+rerank", top_k=2, dense_top_k=4, sparse_top_k=4)
    mock_pipeline.retrieve.return_value = [_chunk("c0", "Irrelevant text.", 0.1)]

    agent_client = MagicMock()
    agent_client.models.generate_content.side_effect = [
        _json_response(
            {
                "category": "document_knowledge",
                "requires_retrieval": True,
                "reasoning": "Needs docs.",
            }
        ),
        _json_response({"is_sufficient": False, "reason": "Missing fact.", "refined_query": "retry 1"}),
        _json_response({"is_sufficient": False, "reason": "Still missing.", "refined_query": "retry 2"}),
        _json_response({"is_sufficient": False, "reason": "Not in corpus.", "refined_query": "retry 3"}),
    ]
    generator = GeminiGenerator(client=agent_client)
    service = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=generator,
        config=AgenticRAGConfig(max_retries=2),
        llm_client=agent_client,
    )

    response = service.run("What is the undocumented secret?")
    # 1 initial retrieval + 2 retries = 3 attempts total.
    assert mock_pipeline.retrieve.call_count == 3
    assert response.execution_metadata["retrieval_attempts"] == 3
    assert response.execution_metadata["retry_count"] == 2
    assert response.sources == []
    assert "could not find enough relevant information" in response.answer.lower()
    assert response.execution_metadata["executed_nodes"][-1] == "insufficient_context"


def test_agentic_gemini_api_failure_handling_and_ollama_fallback() -> None:
    """Classifier/evaluator API errors degrade gracefully; generator errors raise or fallback."""
    chunk = _chunk("c1", "Project Orion runs locally.", 0.9, "orion.txt", None)
    mock_pipeline = MagicMock()
    mock_pipeline.config = RetrievalConfig(strategy="semantic", top_k=2)
    mock_pipeline.retrieve.return_value = [chunk]

    # 1. RateLimitError in generator propagates when fallback_to_ollama=False,
    # while classifier & evaluator API errors degrade to heuristics.
    failing_client = MagicMock()
    failing_client.models.generate_content.side_effect = errors.APIError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    service_no_fallback = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=GeminiGenerator(client=failing_client),
        llm_client=failing_client,
        fallback_to_ollama=False,
    )
    with pytest.raises(RateLimitError):
        service_no_fallback.run("What is Project Orion?")

    # 2. With fallback_to_ollama=True, LocalOllamaGenerator answers when Gemini fails.
    fake_ollama_client = MagicMock()
    fake_ollama_client.chat.return_value = {
        "message": {"content": "Project Orion runs locally [1]."}
    }
    service_with_fallback = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=GeminiGenerator(client=failing_client),
        llm_client=failing_client,
        fallback_to_ollama=True,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("src.generation.generator.ollama.Client", lambda host: fake_ollama_client)
        resp = service_with_fallback.run("What is Project Orion?")

    assert "Project Orion runs locally [1]" in resp.answer
    assert "ollama_generation_fallback" in resp.execution_metadata["fallback_decisions"]
    assert "heuristic_query_classification" in resp.execution_metadata["fallback_decisions"]

    # 3. Unexpected graph failure falls back cleanly to basic RAG when enabled.
    working_client = MagicMock()
    working_client.models.generate_content.return_value = SimpleNamespace(
        text="Project Orion runs locally [1]."
    )
    fallback_service = AgenticRAGService(
        pipeline=mock_pipeline,
        generator=GeminiGenerator(client=working_client),
        config=AgenticRAGConfig(fallback_to_basic_rag=True),
    )
    fallback_service.graph = MagicMock()
    fallback_service.graph.invoke.side_effect = RuntimeError("unexpected graph error")
    basic_resp = fallback_service.run("What is Project Orion?")
    assert "Project Orion runs locally [1]" in basic_resp.answer
    assert "basic_rag_fallback" in basic_resp.execution_metadata["fallback_decisions"]


def test_agentic_followup_with_conversation_memory_and_rag_mode_selection(
    tmp_path: Path,
) -> None:
    """Agentic mode integrates Phase 6 memory, rewrites follow-ups, retrieves, and persists."""
    qdrant_dir = tmp_path / "qdrant_storage"
    db_path = tmp_path / "agent_conversations.db"

    def fake_embed(text: str) -> list[float]:
        lowered = text.lower()
        if "used" in lowered or "healthcare" in lowered:
            return [0.0, 1.0, 0.0]
        return [1.0, 0.0, 0.0]

    mock_embedder = MagicMock()
    mock_embedder.embed_text.side_effect = fake_embed

    with QdrantVectorStore(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
        store.upsert_chunks(
            texts=[
                "Gradient Boosting builds sequential decision trees to minimize loss.",
                "Gradient Boosting is used in healthcare risk scoring and search ranking.",
            ],
            embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"file_name": "boosting.pdf", "page_number": 1, "chunk_index": 0},
                {"file_name": "boosting.pdf", "page_number": 2, "chunk_index": 1},
            ],
        )

    fake_cross_encoder = MagicMock()
    fake_cross_encoder.predict.side_effect = lambda pairs: [
        5.0 if ("used" in q.lower() and "healthcare" in txt.lower()) else (
            5.0 if ("what is" in q.lower() and "sequential decision trees" in txt.lower()) else 0.1
        )
        for q, txt in pairs
    ]
    reranker = CrossEncoderReranker(top_k=1, model=fake_cross_encoder)

    # Mock Gemini clients for generation, rewriting, and agent classification/evaluation.
    gen_client = MagicMock()
    gen_client.models.generate_content.side_effect = [
        SimpleNamespace(text="Gradient Boosting builds sequential decision trees [1]."),
        SimpleNamespace(text="Gradient Boosting is used in healthcare risk scoring and search ranking [1]."),
    ]
    rewrite_client = MagicMock()
    rewrite_client.models.generate_content.return_value = SimpleNamespace(
        text="Where is Gradient Boosting used?"
    )
    agent_client = MagicMock()
    agent_client.models.generate_content.side_effect = [
        # Turn 1: classify + evaluate
        _json_response({"category": "document_knowledge", "requires_retrieval": True, "reasoning": "Initial doc query."}),
        _json_response({"is_sufficient": True, "reason": "Definition retrieved.", "refined_query": None}),
        # Turn 2: classify follow-up + evaluate
        _json_response({"category": "follow_up", "requires_retrieval": True, "reasoning": "Pronoun 'it' refers to prior topic."}),
        _json_response({"is_sufficient": True, "reason": "Applications retrieved.", "refined_query": None}),
    ]

    generator = GeminiGenerator(client=gen_client)
    rewriter = QueryRewriter(client=rewrite_client)

    # Turn 1 via main.answer_question(..., rag_mode="agentic")
    resp1 = answer_question(
        question="What is Gradient Boosting?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        embedder=mock_embedder,
        generator=generator,
        reranker=reranker,
        retrieval_strategy="hybrid+rerank",
        top_k=1,
        conversation_id="agent-conv-1",
        memory_db_path=db_path,
        query_rewriter=rewriter,
        rag_mode="agentic",
        agent_llm_client=agent_client,
    )
    assert resp1.conversation_id == "agent-conv-1"
    assert resp1.rewritten_query is None
    assert "sequential decision trees [1]" in resp1.answer
    assert resp1.execution_metadata["query_category"] == QueryCategory.DOCUMENT_KNOWLEDGE.value

    # Turn 2 follow-up via main.answer_question(..., rag_mode="agentic")
    resp2 = answer_question(
        question="Where is it used?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        embedder=mock_embedder,
        generator=generator,
        reranker=reranker,
        retrieval_strategy="hybrid+rerank",
        top_k=1,
        conversation_id="agent-conv-1",
        memory_db_path=db_path,
        query_rewriter=rewriter,
        rag_mode="agentic",
        agent_llm_client=agent_client,
    )
    assert resp2.conversation_id == "agent-conv-1"
    assert resp2.query == "Where is it used?"
    assert resp2.rewritten_query == "Where is Gradient Boosting used?"
    assert resp2.execution_metadata["query_category"] == QueryCategory.FOLLOW_UP.value
    assert "healthcare risk scoring" in resp2.answer
    assert resp2.sources[0]["label"] == "boosting.pdf (page 2)"

    # Verify conversation prompt passed history as non-evidence context on turn 2.
    turn2_gen_contents = gen_client.models.generate_content.call_args_list[1].kwargs["contents"]
    assert "NOT verified document evidence" in turn2_gen_contents
    assert "What is Gradient Boosting?" in turn2_gen_contents

    # Verify SQLite persisted original questions and final assistant responses.
    with ChatHistoryStore(db_path=db_path) as store:
        messages = store.get_messages("agent-conv-1")
        assert [(m.role, m.content) for m in messages] == [
            ("user", "What is Gradient Boosting?"),
            ("assistant", "Gradient Boosting builds sequential decision trees [1]."),
            ("user", "Where is it used?"),
            ("assistant", "Gradient Boosting is used in healthcare risk scoring and search ranking [1]."),
        ]
