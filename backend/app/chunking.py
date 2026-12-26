"""Overlapping text chunking that respects paragraph and sentence boundaries."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

from app.config import settings
from app.models import DocumentChunk, ExtractedPage

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _split_long_block(text: str, chunk_size: int) -> List[str]:
    """Break a block larger than chunk_size on sentence, newline, or word boundaries."""
    if len(text) <= chunk_size:
        return [text]

    # Prefer splitting by lines first (helps preserve table rows cleanly)
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) > 1:
        segments: List[str] = []
        current = ""
        for line in lines:
            if not current:
                if len(line) <= chunk_size:
                    current = line
                else:
                    segments.extend(_split_by_sentences_or_words(line, chunk_size))
            elif len(current) + 1 + len(line) <= chunk_size:
                current = f"{current}\n{line}"
            else:
                segments.append(current)
                if len(line) <= chunk_size:
                    current = line
                else:
                    segments.extend(_split_by_sentences_or_words(line, chunk_size))
                    current = ""
        if current:
            segments.append(current)
        return segments

    return _split_by_sentences_or_words(text, chunk_size)


def _split_by_sentences_or_words(text: str, chunk_size: int) -> List[str]:
    """Split text into pieces <= chunk_size preferring sentence boundaries."""
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return _split_by_words(text, chunk_size)

    pieces: List[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_split_by_words(sentence, chunk_size))
            continue

        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= chunk_size:
            current = f"{current} {sentence}"
        else:
            pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)
    return pieces


def _split_by_words(text: str, chunk_size: int) -> List[str]:
    """Fallback split on whitespace (or hard slice for extremely long tokens)."""
    words = text.split()
    if not words:
        return []

    pieces: List[str] = []
    current = ""
    for word in words:
        if len(word) > chunk_size:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(word), chunk_size):
                pieces.append(word[start : start + chunk_size])
            continue

        if not current:
            current = word
        elif len(current) + 1 + len(word) <= chunk_size:
            current = f"{current} {word}"
        else:
            pieces.append(current)
            current = word

    if current:
        pieces.append(current)
    return pieces


def _get_overlap_prefix(previous_chunk: str, overlap: int) -> str:
    """Extract an overlap tail of up to ``overlap`` characters starting on a clean boundary."""
    if overlap <= 0 or not previous_chunk:
        return ""
    if len(previous_chunk) <= overlap:
        return previous_chunk.strip()

    tail = previous_chunk[-overlap:]
    # Prefer starting overlap at a paragraph break, newline, sentence boundary, or word boundary
    for delimiter in ("\n\n", "\n", ". ", " "):
        pos = tail.find(delimiter)
        if 0 <= pos < len(tail) - 10:
            candidate = tail[pos + len(delimiter) :].strip()
            if candidate:
                return candidate
    return tail.strip()


def chunk_text(
    text: str,
    *,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[str]:
    """Split a single text string into overlapping chunks.

    Default target: ~800 characters with ~150 characters of overlap.
    """
    target_size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    if target_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= target_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= target_size:
        return [cleaned]

    # Split into paragraphs first so natural boundaries stay intact
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: List[str] = []
    for paragraph in paragraphs:
        units.extend(_split_long_block(paragraph, target_size))

    chunks: List[str] = []
    current = ""

    for unit in units:
        if not current:
            current = unit
            continue

        separator = "\n\n"
        if len(current) + len(separator) + len(unit) <= target_size:
            current = f"{current}{separator}{unit}"
        else:
            chunks.append(current.strip())
            overlap_prefix = _get_overlap_prefix(current, overlap)
            if overlap_prefix and len(overlap_prefix) + len(separator) + len(unit) <= target_size:
                current = f"{overlap_prefix}{separator}{unit}"
            elif overlap_prefix and len(unit) < target_size:
                # Trim overlap slightly if needed so unit is always included cleanly
                max_prefix = target_size - len(unit) - len(separator)
                if max_prefix > 20:
                    trimmed = _get_overlap_prefix(overlap_prefix, max_prefix)
                    current = f"{trimmed}{separator}{unit}" if trimmed else unit
                else:
                    current = unit
            else:
                current = unit

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_pages(
    pages: Sequence[ExtractedPage],
    *,
    filename: str = "",
    file_type: str = "",
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    extra_metadata: Optional[Dict[str, object]] = None,
) -> List[DocumentChunk]:
    """Chunk a sequence of extracted pages while preserving page numbers and metadata."""
    chunks: List[DocumentChunk] = []
    chunk_index = 0

    for page in pages:
        page_chunks = chunk_text(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text in page_chunks:
            metadata: Dict[str, object] = {}
            if extra_metadata:
                metadata.update(extra_metadata)
            metadata.update(page.metadata or {})
            if filename:
                metadata["filename"] = filename
            if file_type:
                metadata["file_type"] = file_type
            if page.page_number is not None:
                metadata["page_number"] = page.page_number

            chunks.append(
                DocumentChunk(
                    chunk_index=chunk_index,
                    content=text,
                    char_count=len(text),
                    page_number=page.page_number,
                    metadata=metadata,
                )
            )
            chunk_index += 1

    return chunks
