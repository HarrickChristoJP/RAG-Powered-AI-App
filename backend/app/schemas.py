"""Pydantic request and response schemas for the PlantPulse AI API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class SeedStatusSchema(BaseModel):
    state: Literal["idle", "indexing", "completed", "partial", "skipped", "error"]
    message: str
    seeded_count: int = 0
    existing_count: int = 0
    failed_count: int = 0
    purged_legacy_documents: int = 0
    reupload_required_files: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_env: str
    database_connected: bool
    database_message: str
    ai_provider: str = "gemini"
    ai_provider_configured: bool
    chat_model: str
    embedding_model: str
    embedding_dimension: int = 1536
    document_count: int
    chunk_count: int
    seed_status: SeedStatusSchema


class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_type: str
    file_hash: str
    file_size_bytes: int
    page_count: Optional[int] = None
    chunk_count: int
    status: str
    is_seed: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    documents: List[DocumentResponse]
    total_documents: int
    total_chunks: int


class DocumentUploadResponse(BaseModel):
    status: Literal["indexed", "replaced", "duplicate"]
    message: str
    document: DocumentResponse


class DocumentDeleteResponse(BaseModel):
    status: Literal["deleted"]
    document_id: str
    filename: str
    message: str


class SeedTriggerResponse(BaseModel):
    status: str
    message: str
    seed_status: SeedStatusSchema


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: List[ConversationMessage] = Field(default_factory=list, max_length=12)

    @field_validator("question")
    @classmethod
    def strip_and_validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class SourceCitation(BaseModel):
    document_id: str
    chunk_id: str
    filename: str
    chunk_index: int
    page_number: Optional[int] = None
    excerpt: str
    similarity: float = Field(..., ge=-1.0, le=1.0)


class RetrievalMetadata(BaseModel):
    top_k_requested: int
    chunks_retrieved: int
    similarity_threshold: float
    retrieval_performed: bool = True
    fallback_triggered: bool = False
    chat_model: str
    embedding_model: str
    latency_ms: int


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]
    source_filenames: List[str]
    retrieval: RetrievalMetadata
