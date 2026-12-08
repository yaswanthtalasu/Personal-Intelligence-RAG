"""Unit and integration tests for Phase 6: Conversation Memory & Follow-up Rewriting."""

from __future__ import annotations

import builtins
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors

from main import answer_question, run_interactive_chat
from src.database import DEFAULT_COLLECTION_NAME, QdrantVectorStore
from src.generation import GeminiGenerator
from src.memory import (
    ChatHistoryStore,
    ConversationManager,
    ConversationNotFoundError,
    MemoryManager,
    QueryRewriter,
)
from src.retrieval import CrossEncoderReranker, RetrievalConfig


def test_conversation_creation_and_listing(tmp_path: Path) -> None:
    """Creating conversations generates unique IDs, timestamps, and lists newest first."""
    db_path = tmp_path / "conversations.db"
    with ConversationManager(db_path=db_path) as manager:
        c1 = manager.create_conversation(title="First Session")
        c2 = manager.create_conversation()

        assert c1.id != c2.id
        assert c1.title == "First Session"
        assert c1.created_at
        assert c1.updated_at

        # Duplicate explicit ID is rejected cleanly.
        with pytest.raises(ValueError, match="already exists"):
            manager.create_conversation(conversation_id=c1.id)

        listed = manager.list_conversations()
        assert len(listed) == 2
        assert {c.id for c in listed} == {c1.id, c2.id}


def test_message_persistence_and_restart_resume(tmp_path: Path) -> None:
    """Messages and timestamps persist across store instances (simulated app restart)."""
    db_path = tmp_path / "restart.db"
    with ConversationManager(db_path=db_path) as manager:
        conv = manager.create_conversation()
        u1, a1 = manager.save_turn(
            conv.id,
            user_message="What is Random Forest?",
            assistant_message="Random Forest is an ensemble learning method [1].",
        )
        assert u1.role == "user"
        assert a1.role == "assistant"
        assert u1.created_at and a1.created_at

    # Reopen from disk in a brand-new manager instance.
    with ConversationManager(db_path=db_path) as reopened:
        resumed = reopened.resume_conversation(conv.id)
        assert resumed.id == conv.id
        assert resumed.message_count == 2
        assert resumed.title == "What is Random Forest?"

        history = reopened.load_history(conv.id)
        assert [m.role for m in history] == ["user", "assistant"]
        assert history[0].content == "What is Random Forest?"
        assert "ensemble learning method" in history[1].content

        with pytest.raises(ConversationNotFoundError):
            reopened.resume_conversation("nonexistent-session-id")


def test_session_isolation_and_conversation_deletion(tmp_path: Path) -> None:
    """Messages are strictly isolated per conversation and cascade-deleted with session."""
    db_path = tmp_path / "isolation.db"
    with ConversationManager(db_path=db_path) as manager:
        conv_a = manager.create_conversation(conversation_id="session-a")
        conv_b = manager.create_conversation(conversation_id="session-b")

        manager.save_turn(conv_a.id, "Alpha question", "Alpha answer")
        manager.save_turn(conv_b.id, "Beta question", "Beta answer")

        hist_a = manager.load_history(conv_a.id)
        hist_b = manager.load_history(conv_b.id)
        assert [m.content for m in hist_a] == ["Alpha question", "Alpha answer"]
        assert [m.content for m in hist_b] == ["Beta question", "Beta answer"]

        assert manager.delete_conversation(conv_a.id) is True
        assert manager.delete_conversation(conv_a.id) is False
        assert manager.get_conversation(conv_a.id) is None

        # Verify messages table has no orphan rows for session-a.
        assert manager.store.get_messages(conv_a.id) == []
        # Session B remains intact.
        assert len(manager.load_history(conv_b.id)) == 2


def test_memory_manager_window_token_limits_and_unanswered_exclusion(
    tmp_path: Path,
) -> None:
    """MemoryManager enforces message window, token/char budgets, and excludes current query."""
    db_path = tmp_path / "memory.db"
    with ConversationManager(db_path=db_path) as conv_mgr:
        conv = conv_mgr.create_conversation()
        for i in range(1, 5):
            conv_mgr.save_turn(
                conv.id,
                user_message=f"Question {i}: explain topic {i} in detail.",
                assistant_message=f"Answer {i}: topic {i} explanation with details.",
            )
        # Simulate caller saving the current unanswered question prior to memory lookup.
        conv_mgr.add_user_message(conv.id, "Current unanswered follow-up?")

        # 1. Message window limit = 4, excluding trailing unanswered question.
        mem = MemoryManager(conversation_manager=conv_mgr, max_messages=4, max_tokens=2000)
        ctx = mem.build_context(conv.id, current_query="Current unanswered follow-up?")
        assert len(ctx.messages) == 4
        assert all("Current unanswered follow-up?" not in m.content for m in ctx.messages)
        assert ctx.messages[0].content.startswith("Question 3:")
        assert ctx.messages[-1].content.startswith("Answer 4:")

        # 2. Tight token budget keeps only the newest messages within limit.
        tight_ctx = mem.build_context(
            conv.id,
            current_query="Current unanswered follow-up?",
            max_messages=10,
            max_tokens=30,
        )
        assert len(tight_ctx.messages) < 4
        assert tight_ctx.estimated_tokens <= 30
        assert tight_ctx.truncated is True
        if tight_ctx.messages:
            assert tight_ctx.messages[-1].content.startswith("Answer 4:")


def test_query_rewriter_rewrites_followups_and_skips_when_unnecessary() -> None:
    """QueryRewriter resolves follow-up pronouns and leaves independent/disabled queries alone."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Where is the Random Forest algorithm used?"
    )

    rewriter = QueryRewriter(model_name="gemini-3.5-flash-lite", client=mock_client)
    history = [
        {"role": "user", "content": "What is Random Forest?"},
        {"role": "assistant", "content": "Random Forest is an ensemble tree algorithm [1]."},
    ]

    result = rewriter.rewrite_detailed("Where is it used?", history=history)
    assert result.was_rewritten is True
    assert result.rewritten_query == "Where is the Random Forest algorithm used?"
    assert result.reason == "rewritten"
    mock_client.models.generate_content.assert_called_once()

    # Empty history skips API call completely.
    mock_client.reset_mock()
    no_hist_res = rewriter.rewrite_detailed("What is Random Forest?", history=[])
    assert no_hist_res.was_rewritten is False
    assert no_hist_res.rewritten_query == "What is Random Forest?"
    assert no_hist_res.reason == "no_history"
    mock_client.models.generate_content.assert_not_called()

    # Disabled rewriter skips API call completely.
    disabled_rewriter = QueryRewriter(enabled=False, client=mock_client)
    disabled_res = disabled_rewriter.rewrite_detailed("Where is it used?", history=history)
    assert disabled_res.was_rewritten is False
    assert disabled_res.rewritten_query == "Where is it used?"
    assert disabled_res.reason == "disabled"
    mock_client.models.generate_content.assert_not_called()


def test_query_rewriter_failure_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """QueryRewriter falls back to original query on API errors, blank output, or missing key."""
    history = [{"role": "user", "content": "What is Random Forest?"}]

    # 1. Gemini API error fallback
    err_client = MagicMock()
    err_client.models.generate_content.side_effect = errors.APIError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    res_err = QueryRewriter(client=err_client).rewrite_detailed("Where is it used?", history)
    assert res_err.rewritten_query == "Where is it used?"
    assert res_err.was_rewritten is False
    assert res_err.reason == "rewrite_error"

    # 2. Blank response fallback
    empty_client = MagicMock()
    empty_client.models.generate_content.return_value = SimpleNamespace(text="   ")
    res_empty = QueryRewriter(client=empty_client).rewrite_detailed("Where is it used?", history)
    assert res_empty.rewritten_query == "Where is it used?"
    assert res_empty.was_rewritten is False
    assert res_empty.reason == "empty_response"

    # 3. Missing API key fallback
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res_no_key = QueryRewriter(api_key="").rewrite_detailed("Where is it used?", history)
    assert res_no_key.rewritten_query == "Where is it used?"
    assert res_no_key.was_rewritten is False
    assert res_no_key.reason == "missing_api_key"


def test_gemini_generator_separates_conversation_history_from_verified_context() -> None:
    """Conversation history is clearly marked non-evidence and empty contexts still refuse."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Random Forest is used in fraud detection [1]."
    )
    generator = GeminiGenerator(client=mock_client)

    chunks = [
        {
            "text": "Random Forest is commonly used in credit scoring and fraud detection.",
            "score": 0.92,
            "metadata": {"file_name": "ml_guide.pdf", "page_number": 3, "chunk_index": 0},
        }
    ]
    history = "User: What is Random Forest?\nAssistant: An ensemble decision tree method [1]."

    response = generator.generate(
        query="Where is the Random Forest algorithm used?",
        contexts=chunks,
        conversation_history=history,
    )
    assert "[1]" in response.answer
    assert response.sources[0]["label"] == "ml_guide.pdf (page 3)"

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert "NOT verified document evidence" in call_kwargs["contents"]
    assert "What is Random Forest?" in call_kwargs["contents"]
    assert "never be treated as verified document evidence" in call_kwargs["config"].system_instruction.lower()

    # Even with conversation history, empty retrieved context must not use history as evidence.
    mock_client.reset_mock()
    empty_resp = generator.generate(
        query="Where is it used?",
        contexts=[],
        conversation_history=history,
    )
    mock_client.models.generate_content.assert_not_called()
    assert empty_resp.sources == []
    assert "could not find relevant information" in empty_resp.answer.lower()


def test_full_rag_conversation_integration_with_mocked_gemini(tmp_path: Path) -> None:
    """Multi-turn RAG rewrites follow-ups, retrieves, cites, and persists across restarts."""
    qdrant_dir = tmp_path / "qdrant_storage"
    db_path = tmp_path / "conversations.db"

    # Build deterministic embeddings & Qdrant store without requiring Ollama network calls.
    def fake_embed(text: str) -> list[float]:
        lowered = text.lower()
        if "used" in lowered or "fraud" in lowered or "application" in lowered:
            return [0.0, 1.0, 0.0]
        return [1.0, 0.0, 0.0]

    mock_embedder = MagicMock()
    mock_embedder.embed_text.side_effect = fake_embed

    with QdrantVectorStore(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
        store.upsert_chunks(
            texts=[
                "Random Forest is an ensemble learning method that builds multiple decision trees.",
                "Applications of Random Forest include fraud detection, medical diagnosis, and churn prediction.",
            ],
            embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"file_name": "ml_notes.pdf", "page_number": 1, "chunk_index": 0},
                {"file_name": "ml_notes.pdf", "page_number": 2, "chunk_index": 1},
            ],
        )

    fake_cross_encoder = MagicMock()
    fake_cross_encoder.predict.side_effect = lambda pairs: [
        5.0 if ("used" in q.lower() and "fraud detection" in txt.lower()) else (
            5.0 if ("what is" in q.lower() and "ensemble learning" in txt.lower()) else 0.1
        )
        for q, txt in pairs
    ]
    reranker = CrossEncoderReranker(top_k=1, model=fake_cross_encoder)

    # Mock Gemini SDK client for both generator and query rewriter.
    gen_client = MagicMock()
    gen_client.models.generate_content.side_effect = [
        SimpleNamespace(text="Random Forest is an ensemble learning method using decision trees [1]."),
        SimpleNamespace(text="The Random Forest algorithm is used in fraud detection and medical diagnosis [1]."),
    ]
    rewrite_client = MagicMock()
    rewrite_client.models.generate_content.return_value = SimpleNamespace(
        text="Where is the Random Forest algorithm used?"
    )

    generator = GeminiGenerator(client=gen_client)
    rewriter = QueryRewriter(client=rewrite_client)

    # Turn 1: initial question
    resp1 = answer_question(
        question="What is Random Forest?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        embedder=mock_embedder,
        generator=generator,
        reranker=reranker,
        retrieval_strategy="hybrid+rerank",
        top_k=1,
        conversation_id="ml-session-1",
        memory_db_path=db_path,
        query_rewriter=rewriter,
    )
    assert resp1.conversation_id == "ml-session-1"
    assert resp1.rewritten_query is None
    assert "ensemble learning method" in resp1.answer
    assert "[1]" in resp1.answer
    assert resp1.sources[0]["label"] == "ml_notes.pdf (page 1)"
    rewrite_client.models.generate_content.assert_not_called()

    # Turn 2: follow-up question using same conversation_id (new DB connection simulates restart)
    resp2 = answer_question(
        question="Where is it used?",
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        embedder=mock_embedder,
        generator=generator,
        reranker=reranker,
        retrieval_strategy="hybrid+rerank",
        top_k=1,
        conversation_id="ml-session-1",
        memory_db_path=db_path,
        query_rewriter=rewriter,
    )
    assert resp2.conversation_id == "ml-session-1"
    assert resp2.query == "Where is it used?"
    assert resp2.rewritten_query == "Where is the Random Forest algorithm used?"
    assert "fraud detection" in resp2.answer
    assert "[1]" in resp2.answer
    assert resp2.sources[0]["label"] == "ml_notes.pdf (page 2)"
    rewrite_client.models.generate_content.assert_called_once()

    # Verify original question and final assistant response were persisted cleanly.
    with ChatHistoryStore(db_path=db_path) as check_store:
        saved = check_store.get_messages("ml-session-1")
        assert [(m.role, m.content) for m in saved] == [
            ("user", "What is Random Forest?"),
            ("assistant", "Random Forest is an ensemble learning method using decision trees [1]."),
            ("user", "Where is it used?"),
            ("assistant", "The Random Forest algorithm is used in fraud detection and medical diagnosis [1]."),
        ]


def test_interactive_chat_session_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Interactive chat creates sessions, supports /list, /new, /resume, /delete, and persists."""
    qdrant_dir = tmp_path / "qdrant_storage"
    db_path = tmp_path / "chat.db"

    mock_embedder = MagicMock()
    mock_embedder.embed_text.return_value = [1.0, 0.0]

    with QdrantVectorStore(storage_path=qdrant_dir, collection_name=DEFAULT_COLLECTION_NAME) as store:
        store.upsert_chunks(
            texts=["Project Vega runs on SQLite and Qdrant Local Mode."],
            embeddings=[[1.0, 0.0]],
            metadatas=[{"file_name": "vega.txt", "page_number": None, "chunk_index": 0}],
        )

    mock_gen_client = MagicMock()
    mock_gen_client.models.generate_content.return_value = SimpleNamespace(
        text="Project Vega uses SQLite and Qdrant Local Mode [1]."
    )

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr("main.LocalOllamaEmbedder", lambda: mock_embedder)
    monkeypatch.setattr(
        "main.create_generator",
        lambda provider=None, model_name=None: GeminiGenerator(client=mock_gen_client),
    )

    inputs = iter(
        [
            "/id",
            "What does Project Vega use?",
            "/list",
            "/new Second Chat",
            "/delete session-alpha",
            "exit",
        ]
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(inputs))

    run_interactive_chat(
        storage_path=qdrant_dir,
        collection_name=DEFAULT_COLLECTION_NAME,
        retrieval_strategy="semantic",
        conversation_id="session-alpha",
        memory_db_path=db_path,
        enable_query_rewriting=False,
    )

    output = capsys.readouterr().out
    assert "Conversation ID: session-alpha" in output
    assert "Project Vega uses SQLite and Qdrant Local Mode [1]." in output
    assert "Started new conversation." in output
    assert "Deleted conversation 'session-alpha'." in output

    with ConversationManager(db_path=db_path) as manager:
        assert manager.get_conversation("session-alpha") is None
        remaining = manager.list_conversations()
        assert len(remaining) == 1
        assert remaining[0].title == "Second Chat"
