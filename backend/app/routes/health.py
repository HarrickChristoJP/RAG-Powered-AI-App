"""Health and system status endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import EMBEDDING_PROVIDER, settings
from app.database import db
from app.schemas import HealthResponse
from app.seed_loader import seed_tracker

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return server, database, Gemini AI provider configuration, and index status."""
    db_connected, db_message, doc_count, chunk_count = db.check_health()
    ai_configured = settings.is_gemini_configured

    overall_status = "ok" if (db_connected and ai_configured) else "degraded"

    return HealthResponse(
        status=overall_status,  # type: ignore[arg-type]
        app_env=settings.app_env,
        database_connected=db_connected,
        database_message=db_message,
        ai_provider=EMBEDDING_PROVIDER,
        ai_provider_configured=ai_configured,
        chat_model=settings.gemini_chat_model,
        embedding_model=settings.gemini_embedding_model,
        embedding_dimension=settings.gemini_embedding_dimension,
        document_count=doc_count,
        chunk_count=chunk_count,
        seed_status=seed_tracker.to_schema(),
    )
