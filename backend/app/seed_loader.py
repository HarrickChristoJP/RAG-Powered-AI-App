"""Automatic, idempotent indexing for PlantPulse initial seed documents."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from app.chunking import chunk_pages
from app.config import Settings, settings as default_settings
from app.database import DatabaseError, DatabaseManager, db as default_db
from app.document_loader import load_document_from_path
from app.embeddings import EmbeddingError, EmbeddingService, embedding_service as default_embedder
from app.schemas import SeedStatusSchema

logger = logging.getLogger(__name__)


@dataclass
class SeedTracker:
    """Tracks seed indexing state for health checks and frontend indicators."""

    state: str = "idle"
    message: str = "Seed indexing has not run yet."
    seeded_count: int = 0
    existing_count: int = 0
    failed_count: int = 0

    def to_schema(self) -> SeedStatusSchema:
        return SeedStatusSchema(
            state=self.state,  # type: ignore[arg-type]
            message=self.message,
            seeded_count=self.seeded_count,
            existing_count=self.existing_count,
            failed_count=self.failed_count,
        )


seed_tracker = SeedTracker()


def run_seed_indexing(
    *,
    db_manager: Optional[DatabaseManager] = None,
    embedder: Optional[EmbeddingService] = None,
    config: Optional[Settings] = None,
    tracker: Optional[SeedTracker] = None,
) -> SeedStatusSchema:
    """Index seed markdown documents from backend/seed_docs/ if not already indexed.

    Skips gracefully when DATABASE_URL or OPENAI_API_KEY is not configured.
    Uses SHA-256 hashes so restarts never create duplicate chunks.
    """
    cfg = config or default_settings
    database = db_manager or default_db
    emb = embedder or default_embedder
    state = tracker or seed_tracker

    if not cfg.seed_docs_on_startup:
        state.state = "skipped"
        state.message = "Automatic seed indexing is disabled (SEED_DOCS_ON_STARTUP=false)."
        return state.to_schema()

    if not cfg.is_database_configured:
        state.state = "skipped"
        state.message = "Seed indexing skipped: DATABASE_URL is not configured."
        return state.to_schema()

    if not cfg.is_openai_configured:
        state.state = "skipped"
        state.message = "Seed indexing skipped: OPENAI_API_KEY is not configured."
        return state.to_schema()

    seed_dir = cfg.seed_docs_dir
    if not seed_dir.exists():
        state.state = "error"
        state.message = f"Seed documents directory not found: {seed_dir.name}."
        return state.to_schema()

    seed_files = sorted(
        p for p in seed_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf", ".docx", ".csv"}
    )
    if not seed_files:
        state.state = "skipped"
        state.message = "No seed documents found in backend/seed_docs/."
        return state.to_schema()

    # Verify DB is reachable before trying to call OpenAI embeddings
    connected, db_msg, _, _ = database.check_health()
    if not connected:
        state.state = "error"
        state.message = f"Seed indexing skipped: {db_msg}"
        return state.to_schema()

    state.state = "indexing"
    state.message = "Checking and indexing initial PlantPulse knowledge base..."
    seeded = 0
    existing = 0
    failed = 0

    for file_path in seed_files:
        try:
            loaded = load_document_from_path(file_path)
            dup = database.get_document_by_hash(loaded.file_hash)
            if dup is not None:
                existing += 1
                continue

            # If a previous version of the same seed filename exists, replace it cleanly
            previous = database.get_document_by_filename(loaded.filename)
            replace_id = previous.id if (previous and previous.is_seed) else None

            chunks = chunk_pages(
                loaded.pages,
                filename=loaded.filename,
                file_type=loaded.file_type,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                extra_metadata={"is_seed": True},
            )
            embeddings = emb.embed_texts([chunk.content for chunk in chunks])
            database.save_document_with_chunks(
                filename=loaded.filename,
                file_type=loaded.file_type,
                file_hash=loaded.file_hash,
                file_size_bytes=loaded.file_size_bytes,
                page_count=loaded.page_count,
                chunks=chunks,
                embeddings=embeddings,
                is_seed=True,
                metadata={**loaded.metadata, "is_seed": True},
                replace_document_id=replace_id,
            )
            seeded += 1
            logger.info("Indexed seed document '%s' (%d chunks).", loaded.filename, len(chunks))
        except (EmbeddingError, DatabaseError) as exc:
            failed += 1
            logger.error("Failed to index seed document '%s': %s", file_path.name, exc)
        except Exception as exc:
            failed += 1
            logger.error("Unexpected error indexing seed document '%s': %s", file_path.name, type(exc).__name__)

    state.seeded_count = seeded
    state.existing_count = existing
    state.failed_count = failed

    if failed == 0:
        state.state = "completed"
        if seeded > 0:
            state.message = f"Initial indexing complete: {seeded} added, {existing} already indexed."
        else:
            state.message = f"All {existing} seed documents are already indexed."
    elif seeded > 0 or existing > 0:
        state.state = "partial"
        state.message = (
            f"Seed indexing partially completed: {seeded} added, {existing} existing, {failed} failed."
        )
    else:
        state.state = "error"
        state.message = f"Seed indexing failed for all {failed} seed documents. Check logs and credentials."

    return state.to_schema()
