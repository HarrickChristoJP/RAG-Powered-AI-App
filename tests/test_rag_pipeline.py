"""Automated tests for the Gemini RAG pipeline, fallback behavior, and chat API."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.chunking import chunk_pages
from app.config import Settings
from app.document_loader import load_document_from_path
from app.main import app
from app.models import RetrievedChunk
from app.prompts import NO_EVIDENCE_FALLBACK, SYSTEM_PROMPT
from app.rag_pipeline import LLMGenerationError, RAGPipeline
from app.routes import chat as chat_route
from app.schemas import ConversationMessage

SEED_DIR = BACKEND_DIR / "seed_docs"


def _token_cosine(a: str, b: str) -> float:
    """Simple deterministic bag-of-words cosine helper for offline seed-doc checks."""
    tokens_a = re.findall(r"[a-z0-9\-]+", a.lower())
    tokens_b = re.findall(r"[a-z0-9\-]+", b.lower())
    vocab = set(tokens_a) | set(tokens_b)
    if not vocab:
        return 0.0
    vec_a = [tokens_a.count(w) for w in vocab]
    vec_b = [tokens_b.count(w) for w in vocab]
    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(y * y for y in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _load_seed_chunks() -> list[RetrievedChunk]:
    all_chunks: list[RetrievedChunk] = []
    for path in sorted(SEED_DIR.glob("*.md")):
        loaded = load_document_from_path(path)
        for ch in chunk_pages(loaded.pages, filename=loaded.filename, file_type=loaded.file_type):
            all_chunks.append(
                RetrievedChunk(
                    chunk_id=f"{loaded.filename}-{ch.chunk_index}",
                    document_id=loaded.filename,
                    filename=loaded.filename,
                    chunk_index=ch.chunk_index,
                    page_number=ch.page_number,
                    content=ch.content,
                    similarity=0.0,
                )
            )
    return all_chunks


def _mock_gemini_chat(response_text: str) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(text=response_text)
    return client


def test_missing_evidence_triggers_fallback_without_calling_gemini() -> None:
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = []
    gemini_mock = _mock_gemini_chat("Should never be called.")

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(gemini_api_key="AIzaSyFakeTestKey"),
        gemini_client=gemini_mock,
    )
    res = pipeline.answer_question("What is the weather in Tokyo tomorrow?")

    retriever_mock.retrieve.assert_called_once()
    gemini_mock.models.generate_content.assert_not_called()
    assert res.answer == NO_EVIDENCE_FALLBACK
    assert res.sources == []
    assert res.source_filenames == []
    assert res.retrieval.fallback_triggered is True
    assert res.retrieval.chunks_retrieved == 0
    assert res.retrieval.chat_model == "gemini-3.8-flash"
    assert res.retrieval.embedding_model == "gemini-embedding-001"


def test_rag_pipeline_uses_gemini_system_instruction_contents_and_citations() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="c-1",
            document_id="d-1",
            filename="demo_site_profile.md",
            chunk_index=0,
            page_number=None,
            content="Site ID: PLANT-07\nForecast horizon: 60 minutes",
            similarity=0.89,
        )
    ]
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = chunks
    gemini_mock = _mock_gemini_chat("The forecast horizon at PLANT-07 is 60 minutes.")

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(
            gemini_api_key="AIzaSyFakeTestKey",
            gemini_chat_model="gemini-3.8-flash",
            gemini_embedding_model="gemini-embedding-001",
        ),
        gemini_client=gemini_mock,
    )
    history = [
        ConversationMessage(role="user", content="Tell me about PLANT-07."),
        ConversationMessage(role="assistant", content="PLANT-07 is a synthetic site."),
    ]
    res = pipeline.answer_question("What is its forecast horizon?", history=history)

    assert res.answer == "The forecast horizon at PLANT-07 is 60 minutes."
    assert res.source_filenames == ["demo_site_profile.md"]
    assert res.sources[0].chunk_id == "c-1"
    assert res.sources[0].similarity == pytest.approx(0.89)
    assert res.retrieval.fallback_triggered is False
    assert res.retrieval.chunks_retrieved == 1
    assert res.retrieval.chat_model == "gemini-3.8-flash"
    assert res.retrieval.embedding_model == "gemini-embedding-001"

    # Verify Gemini generate_content call preserved system_instruction, few-shots, history, & context
    call_kwargs = gemini_mock.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert call_kwargs["config"].system_instruction == SYSTEM_PROMPT
    assert call_kwargs["config"].temperature == 0.1

    sent_contents = call_kwargs["contents"]
    assert any(c.role == "model" for c in sent_contents)  # few-shot assistant mapped to model role
    last_user_text = sent_contents[-1].parts[0].text
    assert "Forecast horizon: 60 minutes" in last_user_text
    assert "Previous assistant replies are NOT factual sources" in last_user_text


def test_gemini_error_and_empty_response_propagate_cleanly() -> None:
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = [
        RetrievedChunk(
            chunk_id="c-1",
            document_id="d-1",
            filename="plantpulse_overview.md",
            chunk_index=0,
            page_number=None,
            content="PlantPulse overview.",
            similarity=0.8,
        )
    ]

    failing_client = MagicMock()
    failing_client.models.generate_content.side_effect = RuntimeError("Upstream timeout")
    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(gemini_api_key="AIzaSyFakeTestKey"),
        gemini_client=failing_client,
    )
    with pytest.raises(LLMGenerationError):
        pipeline.answer_question("What is PlantPulse?")

    empty_client = _mock_gemini_chat("   ")
    pipeline_empty = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(gemini_api_key="AIzaSyFakeTestKey"),
        gemini_client=empty_client,
    )
    with pytest.raises(LLMGenerationError, match="empty response"):
        pipeline_empty.answer_question("What is PlantPulse?")


def test_chat_endpoint_returns_503_when_gemini_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_route, "settings", Settings(gemini_api_key="", database_url=""))
    client = TestClient(app)
    res = client.post("/api/chat", json={"question": "What is PlantPulse?"})
    assert res.status_code == 503
    assert "GEMINI_API_KEY" in res.json()["detail"]


def test_chat_endpoint_rejects_blank_question() -> None:
    client = TestClient(app)
    res = client.post("/api/chat", json={"question": "   "})
    assert res.status_code == 422


@pytest.mark.parametrize(
    "question,expected_fact,expected_source",
    [
        ("What is the forecast horizon at PLANT-07?", "60 minutes", "demo_site_profile.md"),
        ("What is the critical demand threshold at PLANT-07?", "100 kW", "demo_site_profile.md"),
        ("Which machine recorded 41 kW at 10:30?", "M-01", "demo_energy_readings.md"),
        ("What was the total demand at 10:15?", "88 kW", "demo_energy_readings.md"),
    ],
)
def test_seed_documents_contain_retrievable_ground_truth(
    question: str,
    expected_fact: str,
    expected_source: str,
) -> None:
    """Confirm seed docs chunk cleanly and contain the exact ground-truth facts for RAG."""
    seed_chunks = _load_seed_chunks()
    scored = sorted(
        (
            RetrievedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                content=c.content,
                similarity=_token_cosine(question, c.content),
            )
            for c in seed_chunks
        ),
        key=lambda item: item.similarity,
        reverse=True,
    )[:5]

    top_sources = [c.filename for c in scored]
    assert expected_source in top_sources
    assert any(expected_fact in c.content for c in scored if c.filename == expected_source)


def test_seed_documents_do_not_claim_production_accuracy() -> None:
    seed_chunks = _load_seed_chunks()
    combined = "\n".join(c.content for c in seed_chunks).lower()
    assert "does **not** claim verified machine learning model accuracy" in combined
    assert "no production benchmarks, model accuracy figures" in combined
