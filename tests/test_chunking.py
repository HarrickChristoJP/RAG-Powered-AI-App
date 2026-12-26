"""Automated tests for overlapping text chunking."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.chunking import chunk_pages, chunk_text
from app.models import ExtractedPage


def test_short_text_returns_single_chunk() -> None:
    text = "PLANT-07 forecast horizon is 60 minutes."
    chunks = chunk_text(text, chunk_size=800, chunk_overlap=150)
    assert chunks == [text]


def test_long_text_chunks_with_overlap_and_size_bounds() -> None:
    paragraphs = [
        f"Paragraph {i}: Industrial demand reading recorded for machine M-0{i % 3 + 1} "
        f"at interval {i * 15} minutes showing {30 + i} kW load in the Boiler Hall zone."
        for i in range(1, 20)
    ]
    full_text = "\n\n".join(paragraphs)

    chunks = chunk_text(full_text, chunk_size=400, chunk_overlap=100)
    assert len(chunks) > 2

    # Ensure every chunk respects the target max size
    for ch in chunks:
        assert len(ch) <= 400

    # Verify meaningful overlap between consecutive chunks
    overlap_found = False
    for i in range(len(chunks) - 1):
        tail_words = chunks[i].split()[-8:]
        if any(word in chunks[i + 1] for word in tail_words):
            overlap_found = True
            break
    assert overlap_found, "Expected overlapping content between consecutive chunks."


def test_chunk_pages_preserves_page_numbers_and_metadata() -> None:
    pages = [
        ExtractedPage(text="First page content about energy monitoring.", page_number=1),
        ExtractedPage(text="Second page content about peak-load advisory.", page_number=2),
    ]
    chunks = chunk_pages(
        pages,
        filename="architecture.pdf",
        file_type="pdf",
        chunk_size=500,
        chunk_overlap=100,
    )

    assert len(chunks) == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 1
    assert chunks[0].metadata["filename"] == "architecture.pdf"
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[0].char_count == len(chunks[0].content)

    assert chunks[1].chunk_index == 1
    assert chunks[1].page_number == 2


def test_invalid_chunk_parameters_raise_value_error() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=200, chunk_overlap=200)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=200, chunk_overlap=-10)
