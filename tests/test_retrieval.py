"""Automated tests for embeddings, pgvector formatting, retrieval, and document API routes."""

from __future__ import annotations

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

from app.config import EMBEDDING_DIMENSION, Settings
from app.database import DatabaseManager, format_pgvector
from app.embeddings import EmbeddingError, EmbeddingService
from app.main import app
from app.models import DocumentRecord, RetrievedChunk
from app.retriever import Retriever
from app.routes import documents as documents_route


def _make_fake_openai_embeddings(vectors: list[list[float]]) -> MagicMock:
    client = MagicMock()
    items = [SimpleNamespace(index=i, embedding=vec) for i, vec in enumerate(vectors)]
    # Return out of order to verify sorting by index
    client.embeddings.create.return_value = SimpleNamespace(data=list(reversed(items)))
    return client


def test_format_pgvector_literal() -> None:
    literal = format_pgvector([0.1, -0.25, 1.0])
    assert literal.startswith("[") and literal.endswith("]")
    assert len(literal.strip("[]").split(",")) == 3


def test_embedding_service_batches_and_preserves_order() -> None:
    cfg = Settings(openai_api_key="sk-test-valid", embedding_batch_size=2)
    v1 = [0.1] * EMBEDDING_DIMENSION
    v2 = [0.2] * EMBEDDING_DIMENSION
    v3 = [0.3] * EMBEDDING_DIMENSION

    client = MagicMock()
    client.embeddings.create.side_effect = [
        SimpleNamespace(data=[SimpleNamespace(index=1, embedding=v2), SimpleNamespace(index=0, embedding=v1)]),
        SimpleNamespace(data=[SimpleNamespace(index=0, embedding=v3)]),
    ]

    service = EmbeddingService(config=cfg, client=client)
    result = service.embed_texts(["chunk one", "chunk two", "chunk three"])

    assert client.embeddings.create.call_count == 2
    assert len(result) == 3
    assert result[0][0] == pytest.approx(0.1)
    assert result[1][0] == pytest.approx(0.2)
    assert result[2][0] == pytest.approx(0.3)


def test_embedding_service_rejects_missing_api_key() -> None:
    cfg = Settings(openai_api_key="")
    service = EmbeddingService(config=cfg)
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        service.embed_query("What is PlantPulse?")


def test_retriever_calls_embedder_and_similarity_search() -> None:
    fake_vec = [0.01] * EMBEDDING_DIMENSION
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

    retriever = Retriever(db_manager=db_mock, embedder=embedder, config=Settings(retrieval_top_k=5, similarity_threshold=0.3))
    results = retriever.retrieve("What is the forecast horizon at PLANT-07?")

    embedder.embed_query.assert_called_once_with("What is the forecast horizon at PLANT-07?")
    db_mock.similarity_search.assert_called_once_with(fake_vec, top_k=5, similarity_threshold=0.3)
    assert results == expected


def test_database_similarity_search_and_delete_use_parameterized_sql() -> None:
    """Verify DatabaseManager issues parameterized cosine-distance and cascading delete SQL."""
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
            "metadata": {},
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

    results = manager.similarity_search([0.1, 0.2, 0.3], top_k=5, similarity_threshold=0.25)
    assert len(results) == 1
    assert results[0].filename == "demo_site_profile.md"
    assert results[0].similarity == pytest.approx(0.91)
    assert "<=> %s::vector" in executed[0][0]
    assert "LIMIT %s" in executed[0][0]

    # Verify deletion removes document_chunks and documents inside same transaction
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


def test_upload_deduplication_and_delete_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(timezone.utc)
    doc_id = str(uuid.uuid4())
    existing_doc = DocumentRecord(
        id=doc_id,
        filename="demo_site_profile.md",
        file_type="md",
        file_hash="fakehash",
        file_size_bytes=50,
        page_count=None,
        chunk_count=1,
        status="indexed",
        is_seed=False,
        metadata={},
        created_at=now,
        updated_at=now,
    )

    monkeypatch.setattr(documents_route.db, "get_document_by_hash", lambda _h: existing_doc)
    monkeypatch.setattr(documents_route.db, "delete_document", lambda _id: existing_doc)

    client = TestClient(app)

    # Duplicate upload returns duplicate status cleanly without calling embeddings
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
