"""Automated tests for the Gemini RAG pipeline, fallback behavior, and chat API."""

from __future__ import annotations

import email.utils
import logging
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.chunking import chunk_pages
from app.config import Settings
from app.document_loader import load_document_from_path
from app.main import app
from app.models import RetrievedChunk
from app.prompts import NO_EVIDENCE_FALLBACK, SYSTEM_PROMPT
from app.rag_pipeline import (
    LLMAuthenticationError,
    LLMGenerationError,
    LLMQuotaExceededError,
    LLMServiceUnavailableError,
    RAGPipeline,
    compute_backoff_delay,
    parse_retry_after,
    sanitize_error_message,
)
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


# ---------------------------------------------------------------------------
# Retry, backoff, Retry-After, error classification, and logging tests
# ---------------------------------------------------------------------------


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="c-1",
            document_id="d-1",
            filename="demo_site_profile.md",
            chunk_index=0,
            page_number=None,
            content="Site ID: PLANT-07\nForecast horizon: 60 minutes",
            similarity=0.89,
        ),
        RetrievedChunk(
            chunk_id="c-2",
            document_id="d-2",
            filename="demo_energy_readings.md",
            chunk_index=1,
            page_number=None,
            content="At 10:15, total demand is 88 kW.",
            similarity=0.77,
        ),
    ]


def _make_api_error(
    status_code: int,
    message: str,
    *,
    provider_status: str = "ERROR",
    headers: dict[str, str] | None = None,
) -> genai_errors.APIError:
    body = {
        "error": {
            "code": status_code,
            "message": message,
            "status": provider_status,
        }
    }
    response = httpx.Response(status_code, headers=headers or {}, json=body)
    if 400 <= status_code < 500:
        return genai_errors.ClientError(status_code, body, response)
    if 500 <= status_code < 600:
        return genai_errors.ServerError(status_code, body, response)
    return genai_errors.APIError(status_code, body, response)


def test_retry_first_503_then_second_succeeds_preserves_context_and_citations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    chunks = _sample_chunks()
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = chunks

    err_503 = _make_api_error(
        503,
        "The model is overloaded. Please try again later.",
        provider_status="UNAVAILABLE",
    )
    gemini_mock = MagicMock()
    gemini_mock.models.generate_content.side_effect = [
        err_503,
        SimpleNamespace(text="The forecast horizon at PLANT-07 is 60 minutes."),
    ]
    recorded_sleeps: list[float] = []

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(
            gemini_api_key="AIzaSySecretKeyDoNotLog123456",
            gemini_chat_model="gemini-3.8-flash",
            gemini_embedding_model="gemini-embedding-001",
            gemini_generation_max_attempts=3,
            gemini_retry_base_delay_seconds=2.0,
            gemini_retry_max_delay_seconds=8.0,
            gemini_retry_jitter_seconds=0.5,
        ),
        gemini_client=gemini_mock,
        sleep_fn=recorded_sleeps.append,
    )
    history = [
        ConversationMessage(role="user", content="Tell me about PLANT-07."),
        ConversationMessage(role="assistant", content="PLANT-07 is a synthetic demo site."),
    ]

    with caplog.at_level(logging.WARNING, logger="app.rag_pipeline"):
        res = pipeline.answer_question("What is its forecast horizon?", history=history)

    # Answer and source citations preserved cleanly
    assert res.answer == "The forecast horizon at PLANT-07 is 60 minutes."
    assert res.source_filenames == ["demo_site_profile.md", "demo_energy_readings.md"]
    assert [c.chunk_id for c in res.sources] == ["c-1", "c-2"]
    assert res.retrieval.chunks_retrieved == 2
    assert res.retrieval.fallback_triggered is False

    # Question embedding / Supabase retrieval ran strictly ONCE
    retriever_mock.retrieve.assert_called_once()

    # Generation attempted twice with one backoff sleep of ~2.0–2.5s
    assert gemini_mock.models.generate_content.call_count == 2
    assert len(recorded_sleeps) == 1
    assert 2.0 <= recorded_sleeps[0] <= 2.5

    # Exact same prompt, system instruction, few-shots, history, and context sent on retry
    first_kwargs = gemini_mock.models.generate_content.call_args_list[0].kwargs
    second_kwargs = gemini_mock.models.generate_content.call_args_list[1].kwargs
    assert first_kwargs["model"] == second_kwargs["model"] == "gemini-3.8-flash"
    assert first_kwargs["config"].system_instruction == SYSTEM_PROMPT
    assert second_kwargs["config"].system_instruction == SYSTEM_PROMPT
    assert first_kwargs["contents"] == second_kwargs["contents"]
    assert any(c.role == "model" for c in second_kwargs["contents"])
    final_prompt = second_kwargs["contents"][-1].parts[0].text
    assert "Forecast horizon: 60 minutes" in final_prompt
    assert "total demand is 88 kW" in final_prompt
    assert "Previous assistant replies are NOT factual sources" in final_prompt

    # Logs include model, status, attempt, sanitized error, and NO credential
    assert "gemini-3.8-flash" in caplog.text
    assert "status=503" in caplog.text
    assert "attempt=1/3" in caplog.text
    assert "overloaded" in caplog.text
    assert "AIzaSySecretKeyDoNotLog123456" not in caplog.text


def test_retry_all_three_503_attempts_fail_with_bounded_backoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = _sample_chunks()

    gemini_mock = MagicMock()
    gemini_mock.models.generate_content.side_effect = [
        _make_api_error(503, "Service unavailable (attempt 1).", provider_status="UNAVAILABLE"),
        _make_api_error(503, "Service unavailable (attempt 2).", provider_status="UNAVAILABLE"),
        _make_api_error(503, "Service unavailable (attempt 3).", provider_status="UNAVAILABLE"),
    ]
    recorded_sleeps: list[float] = []

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(
            gemini_api_key="AIzaSyFakeTestKey123456",
            gemini_chat_model="gemini-3.8-flash",
            gemini_generation_max_attempts=3,
            gemini_retry_base_delay_seconds=2.0,
            gemini_retry_max_delay_seconds=8.0,
            gemini_retry_jitter_seconds=0.5,
        ),
        gemini_client=gemini_mock,
        sleep_fn=recorded_sleeps.append,
    )

    with caplog.at_level(logging.WARNING, logger="app.rag_pipeline"):
        with pytest.raises(LLMServiceUnavailableError, match="temporarily unavailable") as exc_info:
            pipeline.answer_question("What is the critical threshold?")

    assert exc_info.value.status_code == 503
    assert "preserved" in str(exc_info.value).lower()
    retriever_mock.retrieve.assert_called_once()
    assert gemini_mock.models.generate_content.call_count == 3
    # No sleep after final (3rd) failed attempt
    assert len(recorded_sleeps) == 2
    assert 2.0 <= recorded_sleeps[0] <= 2.5
    assert 4.0 <= recorded_sleeps[1] <= 4.5
    assert "attempt=3/3" in caplog.text
    assert "status=503" in caplog.text


@pytest.mark.parametrize(
    "status_code,provider_status,message",
    [
        (401, "UNAUTHENTICATED", "Request had invalid authentication credentials."),
        (403, "PERMISSION_DENIED", "The caller does not have permission."),
        (400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."),
    ],
)
def test_authentication_failure_is_not_retried(
    status_code: int,
    provider_status: str,
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "AIzaSyVerySecretKey987654"
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = _sample_chunks()

    gemini_mock = MagicMock()
    gemini_mock.models.generate_content.side_effect = _make_api_error(
        status_code,
        f"{message} key={secret_key}",
        provider_status=provider_status,
    )
    recorded_sleeps: list[float] = []

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(gemini_api_key=secret_key, gemini_chat_model="gemini-3.8-flash"),
        gemini_client=gemini_mock,
        sleep_fn=recorded_sleeps.append,
    )

    with caplog.at_level(logging.WARNING, logger="app.rag_pipeline"):
        with pytest.raises(LLMAuthenticationError, match="GEMINI_API_KEY"):
            pipeline.answer_question("What is PlantPulse?")

    assert gemini_mock.models.generate_content.call_count == 1
    assert recorded_sleeps == []
    assert secret_key not in caplog.text
    assert "[REDACTED" in caplog.text
    assert f"status={status_code}" in caplog.text


def test_permanent_400_invalid_request_is_not_retried() -> None:
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = _sample_chunks()

    gemini_mock = MagicMock()
    gemini_mock.models.generate_content.side_effect = _make_api_error(
        400,
        "Invalid value in generate_content payload.",
        provider_status="INVALID_ARGUMENT",
    )
    recorded_sleeps: list[float] = []

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(gemini_api_key="AIzaSyFakeTestKey123456"),
        gemini_client=gemini_mock,
        sleep_fn=recorded_sleeps.append,
    )

    with pytest.raises(LLMGenerationError, match="rejected the request") as exc_info:
        pipeline.answer_question("What is PlantPulse?")

    assert not isinstance(exc_info.value, LLMServiceUnavailableError)
    assert exc_info.value.status_code == 400
    assert gemini_mock.models.generate_content.call_count == 1
    assert recorded_sleeps == []


def test_quota_429_error_handled_separately_without_retrying(
    caplog: pytest.LogCaptureFixture,
) -> None:
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = _sample_chunks()

    gemini_mock = MagicMock()
    gemini_mock.models.generate_content.side_effect = _make_api_error(
        429,
        "You exceeded your current quota, please check your plan and billing details.",
        provider_status="RESOURCE_EXHAUSTED",
        headers={"Retry-After": "12"},
    )
    recorded_sleeps: list[float] = []

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(gemini_api_key="AIzaSyFakeTestKey123456", gemini_chat_model="gemini-3.8-flash"),
        gemini_client=gemini_mock,
        sleep_fn=recorded_sleeps.append,
    )

    with caplog.at_level(logging.WARNING, logger="app.rag_pipeline"):
        with pytest.raises(LLMQuotaExceededError, match="rate limit or quota") as exc_info:
            pipeline.answer_question("What was the demand at 10:15?")

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_seconds == pytest.approx(12.0)
    assert "12 seconds" in str(exc_info.value)
    assert "preserved" in str(exc_info.value).lower()
    assert gemini_mock.models.generate_content.call_count == 1
    assert recorded_sleeps == []
    assert "status=429" in caplog.text
    assert "gemini-3.8-flash" in caplog.text


def test_retry_respects_retry_after_header_and_caps_large_values() -> None:
    # Numeric Retry-After honored on retry
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = _sample_chunks()
    gemini_mock = MagicMock()
    gemini_mock.models.generate_content.side_effect = [
        _make_api_error(503, "Overloaded.", provider_status="UNAVAILABLE", headers={"Retry-After": "6"}),
        SimpleNamespace(text="Recovered after Retry-After."),
    ]
    recorded_sleeps: list[float] = []

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(
            gemini_api_key="AIzaSyFakeTestKey123456",
            gemini_retry_max_retry_after_seconds=15.0,
        ),
        gemini_client=gemini_mock,
        sleep_fn=recorded_sleeps.append,
    )
    res = pipeline.answer_question("What is the forecast horizon?")
    assert res.answer == "Recovered after Retry-After."
    assert recorded_sleeps == [pytest.approx(6.0)]
    assert len(res.sources) == 2

    # HTTP-date Retry-After parsing
    now = datetime(2026, 12, 28, 10, 0, 0, tzinfo=timezone.utc)
    http_date = email.utils.format_datetime(now + timedelta(seconds=9), usegmt=True)
    date_err = _make_api_error(503, "Busy.", headers={"retry-after": http_date})
    assert parse_retry_after(date_err, now=now) == pytest.approx(9.0)

    # Large Retry-After capped to max_retry_after
    capped_delay, used_header = compute_backoff_delay(
        1,
        base_delay=2.0,
        max_delay=8.0,
        jitter_seconds=0.5,
        retry_after=120.0,
        max_retry_after=15.0,
    )
    assert used_header is True
    assert capped_delay == pytest.approx(15.0)

    # Third exponential step is ~8s (+ jitter) when max_attempts allows it
    step3_delay, used_header_3 = compute_backoff_delay(
        3,
        base_delay=2.0,
        max_delay=8.0,
        jitter_seconds=0.5,
        retry_after=None,
    )
    assert used_header_3 is False
    assert 8.0 <= step3_delay <= 8.5


def test_transport_timeout_retries_then_raises_unavailable() -> None:
    retriever_mock = MagicMock()
    retriever_mock.retrieve.return_value = _sample_chunks()
    gemini_mock = MagicMock()
    gemini_mock.models.generate_content.side_effect = httpx.ReadTimeout("timed out")
    recorded_sleeps: list[float] = []

    pipeline = RAGPipeline(
        retriever_service=retriever_mock,
        config=Settings(gemini_api_key="AIzaSyFakeTestKey123456"),
        gemini_client=gemini_mock,
        sleep_fn=recorded_sleeps.append,
    )
    with pytest.raises(LLMServiceUnavailableError, match="timed out"):
        pipeline.answer_question("What is PlantPulse?")

    assert gemini_mock.models.generate_content.call_count == 3
    assert len(recorded_sleeps) == 2


def test_sanitize_error_message_scrubs_credentials() -> None:
    raw = (
        "Upstream error with AIzaSyAbCdEfGhIjKlMnOpQrStUvWx, "
        "url=https://example.com?key=secret123, "
        "Authorization: Bearer topsecret.jwt.token"
    )
    sanitized = sanitize_error_message(raw, api_key="custom-secret-value")
    assert "AIzaSy" not in sanitized
    assert "secret123" not in sanitized
    assert "topsecret.jwt.token" not in sanitized
    assert "[REDACTED" in sanitized


def test_get_client_configures_timeout_and_disables_sdk_double_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr("app.rag_pipeline.genai.Client", fake_client)
    pipeline = RAGPipeline(
        config=Settings(
            gemini_api_key="AIzaSyFakeTestKey123456",
            gemini_request_timeout_seconds=30.0,
        )
    )
    pipeline._get_client()

    http_opts = captured["http_options"]
    assert http_opts.timeout == 30000
    assert http_opts.retry_options.attempts == 1


def test_chat_endpoint_maps_unavailable_and_quota_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        chat_route,
        "settings",
        Settings(
            gemini_api_key="AIzaSyFakeTestKey123456",
            database_url="postgresql://user:pass@localhost:5432/test",
        ),
    )
    client = TestClient(app)

    # 503 Service Unavailable after exhausted retries
    unavail_pipeline = MagicMock()
    unavail_pipeline.answer_question.side_effect = LLMServiceUnavailableError(
        "The Gemini AI service is temporarily unavailable. Your question has been preserved."
    )
    monkeypatch.setattr(chat_route, "rag_pipeline", unavail_pipeline)
    res_503 = client.post("/api/chat", json={"question": "What is the forecast horizon?"})
    assert res_503.status_code == 503
    assert "temporarily unavailable" in res_503.json()["detail"].lower()

    # 429 Too Many Requests for quota errors
    quota_pipeline = MagicMock()
    quota_pipeline.answer_question.side_effect = LLMQuotaExceededError(
        "The Gemini API rate limit or quota has been reached. Your question has been preserved."
    )
    monkeypatch.setattr(chat_route, "rag_pipeline", quota_pipeline)
    res_429 = client.post("/api/chat", json={"question": "What is the forecast horizon?"})
    assert res_429.status_code == 429
    assert "quota" in res_429.json()["detail"].lower()
