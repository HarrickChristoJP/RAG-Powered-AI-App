"""Automatic, idempotent Gemini indexing for PlantPulse initial seed documents.

Before indexing, any legacy/non-Gemini embeddings (such as incomplete OpenAI
vectors) are purged so vector spaces are never mixed in Supabase ``pgvector``.
Metadata rows for uploaded documents are preserved with ``status='needs_reindex'``
so the UI clearly indicates which files must be re-uploaded.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from app.chunking import chunk_pages
from app.config import EMBEDDING_PROVIDER, Settings, settings as default_settings
from app.database import DatabaseError, DatabaseManager, db as default_db
from app.document_loader import load_document_from_path
from app.embeddings import EmbeddingError, EmbeddingService, embedding_service as default_embedder
from app.schemas import SeedStatusSchema

logger = logging.getLogger(__name__)


@dataclass
class SeedTracker:
    """Tracks seed indexing and migration cleanup state for health checks and UI."""

    state: str = "idle"
    message: str = "Seed indexing has not run yet."
    seeded_count: int = 0
    existing_count: int = 0
    failed_count: int = 0
    purged_legacy_documents: int = 0
    reupload_required_files: List[str] = field(default_factory=list)

    def to_schema(self) -> SeedStatusSchema:
        return SeedStatusSchema(
            state=self.state,  # type: ignore[arg-type]
            message=self.message,
            seeded_count=self.seeded_count,
            existing_count=self.existing_count,
            failed_count=self.failed_count,
            purged_legacy_documents=self.purged_legacy_documents,
            reupload_required_files=list(self.reupload_required_files),
        )


seed_tracker = SeedTracker()


def _matches_active_embedding(doc_record, cfg: Settings) -> bool:
    """Return True only if a stored document was cleanly indexed with the active Gemini config."""
    meta = doc_record.metadata or {}
    return (
        doc_record.status == "indexed"
        and doc_record.chunk_count > 0
        and meta.get("embedding_provider") == EMBEDDING_PROVIDER
        and meta.get("embedding_model") == cfg.gemini_embedding_model
        and str(meta.get("embedding_dimension")) == str(cfg.gemini_embedding_dimension)
    )


def run_seed_indexing(
    *,
    db_manager: Optional[DatabaseManager] = None,
    embedder: Optional[EmbeddingService] = None,
    config: Optional[Settings] = None,
    tracker: Optional[SeedTracker] = None,
) -> SeedStatusSchema:
    """Purge legacy embeddings and index seed docs with Gemini if not already indexed.

    Skips gracefully when DATABASE_URL or GEMINI_API_KEY is not configured.
    Uses SHA-256 hashes + active embedding metadata so restarts never duplicate
    chunks or mix OpenAI and Gemini vectors.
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

    if not cfg.is_gemini_configured:
        state.state = "skipped"
        state.message = "Seed indexing skipped: GEMINI_API_KEY is not configured."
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

    # Verify DB is reachable before purging or calling Gemini embeddings
    connected, db_msg, _, _ = database.check_health()
    if not connected:
        state.state = "error"
        state.message = f"Seed indexing skipped: {db_msg}"
        return state.to_schema()

    # Safety step: purge all legacy / non-Gemini / mismatched embeddings first
    purged_count = 0
    reupload_files: List[str] = []
    try:
        purged_count, reupload_files = database.purge_legacy_embeddings(
            embedding_provider=EMBEDDING_PROVIDER,
            embedding_model=cfg.gemini_embedding_model,
            embedding_dimension=cfg.gemini_embedding_dimension,
        )
        if purged_count > 0:
            logger.info(
                "Cleared legacy/non-Gemini embeddings for %d document(s) before Gemini re-index.",
                purged_count,
            )
        if reupload_files:
            logger.warning(
                "Uploaded documents require re-upload for Gemini embeddings: %s",
                ", ".join(reupload_files),
            )
    except DatabaseError as exc:
        state.state = "error"
        state.message = f"Failed to clear legacy embeddings before Gemini indexing: {exc}"
        return state.to_schema()

    state.state = "indexing"
    state.message = "Checking and indexing initial PlantPulse knowledge base with Gemini..."
    state.purged_legacy_documents = purged_count
    state.reupload_required_files = list(reupload_files)

    seeded = 0
    existing = 0
    failed = 0
    embedding_meta = {
        "embedding_provider": EMBEDDING_PROVIDER,
        "embedding_model": cfg.gemini_embedding_model,
        "embedding_dimension": cfg.gemini_embedding_dimension,
    }

    for file_path in seed_files:
        try:
            loaded = load_document_from_path(file_path)
            dup = database.get_document_by_hash(loaded.file_hash)
            if dup is not None and _matches_active_embedding(dup, cfg):
                existing += 1
                continue

            # Replace existing seed record (or purged/legacy matching record) atomically
            replace_id = None
            if dup is not None and dup.is_seed:
                replace_id = dup.id
            else:
                previous = database.get_document_by_filename(loaded.filename)
                if previous is not None and previous.is_seed:
                    replace_id = previous.id

            chunks = chunk_pages(
                loaded.pages,
                filename=loaded.filename,
                file_type=loaded.file_type,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                extra_metadata={"is_seed": True, **embedding_meta},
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
                metadata={**loaded.metadata, "is_seed": True, **embedding_meta},
                replace_document_id=replace_id,
            )
            seeded += 1
            logger.info(
                "Indexed seed document '%s' with Gemini (%d chunks, model=%s, dim=%d).",
                loaded.filename,
                len(chunks),
                cfg.gemini_embedding_model,
                cfg.gemini_embedding_dimension,
            )
        except (EmbeddingError, DatabaseError) as exc:
            failed += 1
            logger.error("Failed to index seed document '%s': %s", file_path.name, exc)
        except Exception as exc:
            failed += 1
            logger.error("Unexpected error indexing seed document '%s': %s", file_path.name, type(exc).__name__)

    state.seeded_count = seeded
    state.existing_count = existing
    state.failed_count = failed

    reupload_note = ""
    if reupload_files:
        reupload_note = f" Re-upload needed for {len(reupload_files)} previously uploaded file(s)."

    if failed == 0:
        state.state = "completed"
        if seeded > 0:
            state.message = (
                f"Gemini indexing complete: {seeded} indexed, {existing} already up to date."
                + reupload_note
            )
        else:
            state.message = (
                f"All {existing} seed documents are indexed with Gemini." + reupload_note
            )
    elif seeded > 0 or existing > 0:
        state.state = "partial"
        state.message = (
            f"Gemini seed indexing partially completed: {seeded} indexed, {existing} existing, {failed} failed."
            + reupload_note
        )
    else:
        state.state = "error"
        state.message = (
            f"Gemini seed indexing failed for all {failed} seed documents. Check logs and GEMINI_API_KEY."
        )

    return state.to_schema()
