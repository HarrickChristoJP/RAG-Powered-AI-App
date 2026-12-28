"""Automated tests for Gemini embeddings, normalization, pgvector retrieval, migration guard, and API routes."""

from __future__ import annotations

import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import DEFAULT_EMBEDDING_DIMENSION, EMBEDDING_PROVIDER, Settings
from app.database import DatabaseManager, format_pgvector
from app.embeddings import (
    TASK_RETRIEVAL_DOCUMENT,
    TASK_RETRIEVAL_QUERY,
    EmbeddingError,
    EmbeddingService,
    normalize_vector,
)
from app.main import app
from app.models import DocumentRecord, RetrievedChunk
from app.retriever import Retriever
from app.routes import documents as documents_route
from app.routes import health as health_route
from app.seed_loader import SeedTracker, run_seed_indexing


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _unnormalized_vec(scale: float, dim: int = DEFAULT_EMBEDDING_DIMENSION) -> list[float]:
    return [scale] * dim


def test_format_pgvector_literal() -> None:
    literal = format_pgvector([0.1, -0.25, 1.0])
    assert literal.startswith("[") and literal.endswith("]")
    assert len(literal.strip("[]").split(",")) == 3


def test_normalize_vector_produces_unit_length_and_rejects_zero() -> None:
    raw = [3.0, 4.0]
    normed = normalize_vector(raw)
    assert normed == pytest.approx([0.6, 0.8])
    assert _l2_norm(normed) == pytest.approx(1.0)

    with pytest.raises(EmbeddingError, match="zero or non-finite"):
        normalize_vector([0.0, 0.0, 0.0])


def test_gemini_config_defaults_and_placeholder_detection() -> None:
    cfg = Settings(
        gemini_api_key="your_gemini_api_key_here",
        gemini_chat_model="gemini-3.8-flash",
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimension=1536,
    )
    assert cfg.is_gemini_configured is False
    assert cfg.gemini_chat_model == "gemini-3.8-flash"
    assert cfg.gemini_embedding_model == "gemini-embedding-001"
    assert cfg.gemini_embedding_dimension == 1536

    valid_cfg = Settings(gemini_api_key="AIzaSyFakeTestKey123456")
    assert valid_cfg.is_gemini_configured is True


def test_document_embedding_batches_task_type_dimension_and_normalizes() -> None:
    cfg = Settings(
        gemini_api_key="AIzaSyFakeTestKey",
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimension=1536,
        embedding_batch_size=2,
    )
    v1 = _unnormalized_vec(2.0)
    v2 = _unnormalized_vec(5.0)
    v3 = _unnormalized_vec(10.0)

    client = MagicMock()
    client.models.embed_content.side_effect = [
        SimpleNamespace(embeddings=[SimpleNamespace(values=v1), SimpleNamespace(values=v2)]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=v3)]),
    ]

    service = EmbeddingService(config=cfg, client=client)
    result = service.embed_texts(["chunk one", "chunk two", "chunk three"])

    assert client.models.embed_content.call_count == 2
    first_call_kwargs = client.models.embed_content.call_args_list[0].kwargs
    assert first_call_kwargs["model"] == "gemini-embedding-001"
    assert first_call_kwargs["contents"] == ["chunk one", "chunk two"]
    assert first_call_kwargs["config"].task_type == TASK_RETRIEVAL_DOCUMENT
    assert first_call_kwargs["config"].output_dimensionality == 1536

    assert len(result) == 3
    for vec in result:
        assert len(vec) == 1536
        assert _l2_norm(vec) == pytest.approx(1.0)


def test_query_embedding_uses_retrieval_query_and_normalizes() -> None:
    cfg = Settings(
        gemini_api_key="AIzaSyFakeTestKey",
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimension=1536,
    )
    client = MagicMock()
    client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=_unnormalized_vec(3.0))]
    )

    service = EmbeddingService(config=cfg, client=client)
    vec = service.embed_query("What is the forecast horizon at PLANT-07?")

    call_kwargs = client.models.embed_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-embedding-001"
    assert call_kwargs["config"].task_type == TASK_RETRIEVAL_QUERY
    assert call_kwargs["config"].output_dimensionality == 1536
    assert len(vec) == 1536
    assert _l2_norm(vec) == pytest.approx(1.0)


def test_embedding_dimension_mismatch_raises_error() -> None:
    cfg = Settings(
        gemini_api_key="AIzaSyFakeTestKey",
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimension=1536,
    )
    client = MagicMock()
    client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1] * 768)]
    )

    service = EmbeddingService(config=cfg, client=client)
    with pytest.raises(EmbeddingError, match="expected 1536, got 768"):
        service.embed_query("test mismatch")


def test_embedding_service_rejects_missing_api_key_and_wraps_sdk_error() -> None:
    missing_cfg = Settings(gemini_api_key="")
    service = EmbeddingService(config=missing_cfg)
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        service.embed_query("What is PlantPulse?")

    valid_cfg = Settings(gemini_api_key="AIzaSyFakeTestKey")
    failing_client = MagicMock()
    failing_client.models.embed_content.side_effect = RuntimeError("Network failure")
    failing_service = EmbeddingService(config=valid_cfg, client=failing_client)
    with pytest.raises(EmbeddingError, match="Gemini"):
        failing_service.embed_query("What is PlantPulse?")


def test_retriever_passes_gemini_filters_to_similarity_search() -> None:
    fake_vec = [0.01] * DEFAULT_EMBEDDING_DIMENSION
    embedder = MagicMock()
    embedder.embed_query.return_value = fake_vec

    expected = [
        RetrievedChunk(
            chunk_id="c-1",
            document_id="d-1",
            filename="demo_site_profile.md",
            chunk_index=0,
            page_number=None,
            content="Forecast horizon: 60 minutes",
            similarity=0.88,
        )
    ]
    db_mock = MagicMock()
    db_mock.similarity_search.return_value = expected

    cfg = Settings(
        gemini_embedding_model="gemini-embedding-001",
        gemini_embedding_dimension=1536,
        retrieval_top_k=5,
        similarity_threshold=0.3,
    )
    retriever = Retriever(db_manager=db_mock, embedder=embedder, config=cfg)
    results = retriever.retrieve("What is the forecast horizon at PLANT-07?")

    embedder.embed_query.assert_called_once_with("What is the forecast horizon at PLANT-07?")
    db_mock.similarity_search.assert_called_once_with(
        fake_vec,
        top_k=5,
        similarity_threshold=0.3,
        embedding_provider=EMBEDDING_PROVIDER,
        embedding_model="gemini-embedding-001",
        embedding_dimension=1536,
    )
    assert results == expected


def test_database_similarity_search_purge_and_delete_use_parameterized_sql() -> None:
    """Verify pgvector search filters by provider, legacy purge preserves uploaded rows, and deletes cascade."""
    manager = DatabaseManager(config=Settings(database_url="postgresql://user:pass@localhost:5432/test"))
    executed: list[tuple[str, tuple]] = []

    fake_cursor = MagicMock()
    fake_cursor.fetchall.return_value = [
        {
            "chunk_id": uuid.uuid4(),
            "document_id": uuid.uuid4(),
            "filename": "demo_site_profile.md",
            "chunk_index": 0,
            "page_number": None,
            "content": "Critical demand threshold: 100 kW",
            "metadata": {
                "embedding_provider": "gemini",
                "embedding_model": "gemini-embedding-001",
                "embedding_dimension": 1536,
            },
            "similarity": 0.91,
        }
    ]
    fake_cursor.__enter__ = lambda s: fake_cursor
    fake_cursor.__exit__ = lambda *args: False

    fake_conn = MagicMock()
    fake_conn.cursor.return_value = fake_cursor

    fake_pool = MagicMock()
    fake_pool.getconn.return_value = fake_conn
    manager._pool = fake_pool

    original_execute = fake_cursor.execute
    fake_cursor.execute = lambda sql, params=(): executed.append((sql, params)) or original_execute(sql, params)

    # 1. Provider-filtered cosine similarity search
    results = manager.similarity_search(
        [0.1, 0.2, 0.3],
        top_k=5,
        similarity_threshold=0.25,
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimension=1536,
    )
    assert len(results) == 1
    assert results[0].filename == "demo_site_profile.md"
    assert "<=> %s::vector" in executed[0][0]
    assert "c.metadata->>'embedding_provider'" in executed[0][0]
    assert "gemini" in executed[0][1]

    # 2. Legacy OpenAI vector purge preserves uploaded metadata and flags re-upload
    executed.clear()
    seed_id = uuid.uuid4()
    uploaded_id = uuid.uuid4()
    fake_cursor.fetchall.return_value = [
        {"id": seed_id, "filename": "demo_site_profile.md", "is_seed": True, "status": "indexed", "chunk_count": 2},
        {"id": uploaded_id, "filename": "custom_manual.pdf", "is_seed": False, "status": "indexed", "chunk_count": 5},
    ]
    purged_count, reupload_files = manager.purge_legacy_embeddings(
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimension=1536,
    )
    assert purged_count == 2
    assert reupload_files == ["custom_manual.pdf"]
    assert any("DELETE FROM document_chunks" in sql for sql, _ in executed)
    assert any("status = 'needs_reindex'" in sql for sql, _ in executed)

    # 3. Cascading delete
    executed.clear()
    doc_id = str(uuid.uuid4())
    fake_cursor.fetchone.return_value = {
        "id": doc_id,
        "filename": "demo_site_profile.md",
        "file_type": "md",
        "file_hash": "abc",
        "file_size_bytes": 100,
        "page_count": None,
        "chunk_count": 2,
        "status": "indexed",
        "is_seed": True,
        "metadata": {},
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }
    deleted = manager.delete_document(doc_id)
    assert deleted is not None and deleted.id == doc_id
    assert any("DELETE FROM document_chunks WHERE document_id = %s" in sql for sql, _ in executed)
    assert any("DELETE FROM documents" in sql for sql, _ in executed)


def test_seed_loader_purges_legacy_embeddings_before_gemini_reindex() -> None:
    cfg = Settings(
        gemini_api_key="AIzaSyFakeTestKey",
        database_url="postgresql://user:pass@localhost:5432/test",
        seed_docs_on_startup=True,
    )
    db_mock = MagicMock()
    db_mock.check_health.return_value = (True, "ok", 4, 10)
    db_mock.purge_legacy_embeddings.return_value = (5, ["legacy_upload.pdf"])
    db_mock.get_document_by_hash.return_value = None
    db_mock.get_document_by_filename.return_value = None

    embedder_mock = MagicMock()
    embedder_mock.embed_texts.side_effect = lambda texts: [[0.01] * 1536 for _ in texts]

    tracker = SeedTracker()
    status = run_seed_indexing(db_manager=db_mock, embedder=embedder_mock, config=cfg, tracker=tracker)

    db_mock.purge_legacy_embeddings.assert_called_once_with(
        embedding_provider=EMBEDDING_PROVIDER,
        embedding_model=cfg.gemini_embedding_model,
        embedding_dimension=cfg.gemini_embedding_dimension,
    )
    assert status.state == "completed"
    assert status.seeded_count == 4
    assert status.purged_legacy_documents == 5
    assert status.reupload_required_files == ["legacy_upload.pdf"]
    assert "Re-upload needed" in status.message

    # Every saved document must carry Gemini embedding metadata
    for call in db_mock.save_document_with_chunks.call_args_list:
        meta = call.kwargs["metadata"]
        assert meta["embedding_provider"] == "gemini"
        assert meta["embedding_model"] == "gemini-embedding-001"
        assert meta["embedding_dimension"] == 1536


def test_upload_deduplication_reupload_and_delete_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(timezone.utc)
    doc_id = str(uuid.uuid4())
    gemini_doc = DocumentRecord(
        id=doc_id,
        filename="demo_site_profile.md",
        file_type="md",
        file_hash="fakehash",
        file_size_bytes=50,
        page_count=None,
        chunk_count=1,
        status="indexed",
        is_seed=False,
        metadata={
            "embedding_provider": "gemini",
            "embedding_model": "gemini-embedding-001",
            "embedding_dimension": 1536,
        },
        created_at=now,
        updated_at=now,
    )

    monkeypatch.setattr(documents_route.db, "get_document_by_hash", lambda _h: gemini_doc)
    monkeypatch.setattr(documents_route.db, "delete_document", lambda _id: gemini_doc)

    client = TestClient(app)

    # Identical content already indexed with Gemini returns duplicate without re-embedding
    res = client.post(
        "/api/documents/upload",
        files={"file": ("demo_site_profile.md", b"PLANT-07 synthetic site profile.", "text/markdown")},
    )
    assert res.status_code == 201
    assert res.json()["status"] == "duplicate"
    assert res.json()["document"]["id"] == doc_id

    # Invalid UUID delete returns 400
    bad_del = client.delete("/api/documents/not-a-uuid")
    assert bad_del.status_code == 400

    # Valid UUID delete returns deleted status
    ok_del = client.delete(f"/api/documents/{doc_id}")
    assert ok_del.status_code == 200
    assert ok_del.json()["status"] == "deleted"


def test_health_endpoint_reports_gemini_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        health_route,
        "settings",
        Settings(
            gemini_api_key="AIzaSyFakeTestKey",
            gemini_chat_model="gemini-3.8-flash",
            gemini_embedding_model="gemini-embedding-001",
            gemini_embedding_dimension=1536,
        ),
    )
    monkeypatch.setattr(health_route.db, "check_health", lambda: (True, "Connected", 4, 8))

    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["ai_provider"] == "gemini"
    assert data["ai_provider_configured"] is True
    assert data["chat_model"] == "gemini-3.8-flash"
    assert data["embedding_model"] == "gemini-embedding-001"
    assert data["embedding_dimension"] == 1536
