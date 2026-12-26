"""Document listing, ingestion/upload, seed retry, and deletion endpoints."""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.chunking import chunk_pages
from app.config import settings
from app.database import DatabaseError, db
from app.document_loader import DocumentValidationError, load_document_from_bytes
from app.embeddings import EmbeddingError, embedding_service
from app.models import DocumentRecord
from app.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
    SeedTriggerResponse,
)
from app.seed_loader import run_seed_indexing

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _to_response(record: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        id=record.id,
        filename=record.filename,
        file_type=record.file_type,
        file_hash=record.file_hash,
        file_size_bytes=record.file_size_bytes,
        page_count=record.page_count,
        chunk_count=record.chunk_count,
        status=record.status,
        is_seed=record.is_seed,
        metadata=record.metadata,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    """Return all indexed documents and chunk totals."""
    try:
        records = db.list_documents()
    except DatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The knowledge base is temporarily unavailable. Please verify database configuration.",
        ) from exc

    total_chunks = sum(r.chunk_count for r in records)
    return DocumentListResponse(
        documents=[_to_response(r) for r in records],
        total_documents=len(records),
        total_chunks=total_chunks,
    )


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    replace: bool = Form(default=False),
) -> DocumentUploadResponse:
    """Validate, extract, chunk, embed, and store an uploaded document in pgvector."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename was provided.",
        )

    # Read up to limit + 1 byte to reject oversized files without exhausting memory
    max_bytes = settings.max_upload_size_bytes
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the maximum allowed upload size of {settings.max_upload_size_mb} MB.",
        )

    try:
        loaded = load_document_from_bytes(file.filename, raw_bytes, max_size_bytes=max_bytes)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        # Check for exact duplicate by SHA-256 content hash
        existing_by_hash = db.get_document_by_hash(loaded.file_hash)
        if existing_by_hash is not None:
            return DocumentUploadResponse(
                status="duplicate",
                message=(
                    f"'{existing_by_hash.filename}' has identical content and is already indexed "
                    f"({existing_by_hash.chunk_count} chunks)."
                ),
                document=_to_response(existing_by_hash),
            )

        # If a document with the same filename exists, replace its record and chunks atomically
        replace_id: Optional[str] = None
        existing_by_name = db.get_document_by_filename(loaded.filename)
        if existing_by_name is not None and (replace or existing_by_name.filename == loaded.filename):
            replace_id = existing_by_name.id

        # Chunk the extracted text
        chunks = chunk_pages(
            loaded.pages,
            filename=loaded.filename,
            file_type=loaded.file_type,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Document produced no indexable text chunks.",
            )

        # Generate embeddings in batches
        embeddings = embedding_service.embed_texts([chunk.content for chunk in chunks])

        # Persist atomically
        saved = db.save_document_with_chunks(
            filename=loaded.filename,
            file_type=loaded.file_type,
            file_hash=loaded.file_hash,
            file_size_bytes=loaded.file_size_bytes,
            page_count=loaded.page_count,
            chunks=chunks,
            embeddings=embeddings,
            is_seed=False,
            metadata=loaded.metadata,
            replace_document_id=replace_id,
        )
    except HTTPException:
        raise
    except EmbeddingError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except DatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The knowledge base is temporarily unavailable. Please verify database configuration.",
        ) from exc

    action_status = "replaced" if replace_id else "indexed"
    action_verb = "updated and re-indexed" if replace_id else "indexed"
    logger.info("Document '%s' %s (%d chunks).", saved.filename, action_verb, saved.chunk_count)

    return DocumentUploadResponse(
        status=action_status,  # type: ignore[arg-type]
        message=f"'{saved.filename}' was {action_verb} into {saved.chunk_count} chunks.",
        document=_to_response(saved),
    )


@router.post("/seed", response_model=SeedTriggerResponse)
def trigger_seed_indexing() -> SeedTriggerResponse:
    """Manually trigger idempotent indexing of the initial PlantPulse seed documents."""
    seed_status = run_seed_indexing()
    return SeedTriggerResponse(
        status=seed_status.state,
        message=seed_status.message,
        seed_status=seed_status,
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(document_id: str) -> DocumentDeleteResponse:
    """Delete a document and all associated vector chunks."""
    try:
        uuid.UUID(document_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document ID format.",
        ) from exc

    try:
        deleted = db.delete_document(document_id)
    except DatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The knowledge base is temporarily unavailable. Please verify database configuration.",
        ) from exc

    if deleted is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    logger.info("Deleted document '%s' (id=%s) and all associated chunks.", deleted.filename, deleted.id)
    return DocumentDeleteResponse(
        status="deleted",
        document_id=deleted.id,
        filename=deleted.filename,
        message=f"'{deleted.filename}' and its {deleted.chunk_count} chunks were deleted.",
    )
