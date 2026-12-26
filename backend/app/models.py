"""Internal data models for document processing and RAG retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional


@dataclass
class ExtractedPage:
    """Represents text extracted from a single page (or entire non-paged file)."""

    text: str
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedDocument:
    """Normalized representation of an uploaded or seeded document."""

    filename: str
    file_type: str
    file_hash: str
    file_size_bytes: int
    pages: list[ExtractedPage]
    page_count: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentChunk:
    """A single chunk ready for embedding and storage."""

    chunk_index: int
    content: str
    char_count: int
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentRecord:
    """Database record representing an indexed document."""

    id: str
    filename: str
    file_type: str
    file_hash: str
    file_size_bytes: int
    page_count: Optional[int]
    chunk_count: int
    status: str
    is_seed: bool
    metadata: Dict[str, Any]
    created_at: datetime
    updated_at: datetime


@dataclass
class RetrievedChunk:
    """A chunk returned by vector similarity search."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    similarity: float
    page_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
