"""Automated tests for document extraction and validation."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import fitz
import pytest
from docx import Document as DocxDocument

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.document_loader import (
    DocumentValidationError,
    compute_sha256,
    load_document_from_bytes,
    sanitize_filename,
)


def _create_sample_pdf(pages_text: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _create_sample_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, value in enumerate(row):
                table.cell(r_idx, c_idx).text = value
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_pdf_extraction_preserves_page_numbers() -> None:
    pdf_bytes = _create_sample_pdf([
        "PLANT-07 Boiler Hall overview. Forecast horizon is 60 minutes.",
        "Critical demand threshold is 100 kW at PLANT-07.",
    ])
    loaded = load_document_from_bytes("plant_report.pdf", pdf_bytes)

    assert loaded.file_type == "pdf"
    assert loaded.page_count == 2
    assert len(loaded.pages) == 2
    assert loaded.pages[0].page_number == 1
    assert "60 minutes" in loaded.pages[0].text
    assert loaded.pages[1].page_number == 2
    assert "100 kW" in loaded.pages[1].text
    assert loaded.file_hash == compute_sha256(pdf_bytes)


def test_docx_extraction_reads_paragraphs_and_tables() -> None:
    docx_bytes = _create_sample_docx(
        ["PlantPulse synthetic demonstration notes."],
        [
            ["Machine", "Reading at 10:30"],
            ["M-01 Air Compressor", "41 kW"],
        ],
    )
    loaded = load_document_from_bytes("demo_notes.docx", docx_bytes)

    assert loaded.file_type == "docx"
    assert len(loaded.pages) == 1
    assert loaded.pages[0].page_number is None
    assert "PlantPulse synthetic demonstration notes." in loaded.pages[0].text
    assert "M-01 Air Compressor | 41 kW" in loaded.pages[0].text


def test_markdown_and_txt_extraction() -> None:
    md_bytes = b"# Title\n\nTotal demand at 10:15 was 88 kW.\n\n\n\nNext paragraph."
    loaded_md = load_document_from_bytes("readings.md", md_bytes)
    assert loaded_md.file_type == "md"
    assert "88 kW" in loaded_md.pages[0].text
    assert "\n\n\n" not in loaded_md.pages[0].text

    txt_bytes = b"M-01 is the Air Compressor.\r\nM-02 is the Cooling Pump."
    loaded_txt = load_document_from_bytes("machines.txt", txt_bytes)
    assert loaded_txt.file_type == "txt"
    assert "M-01 is the Air Compressor." in loaded_txt.pages[0].text
    assert "\r" not in loaded_txt.pages[0].text


def test_csv_extraction_preserves_headers_and_values() -> None:
    csv_bytes = (
        b"Time,M-01 Air Compressor,Total Demand\n"
        b"10:00,34 kW,83 kW\n"
        b"10:15,37 kW,88 kW\n"
        b"10:30,41 kW,96 kW\n"
    )
    loaded = load_document_from_bytes("readings.csv", csv_bytes)
    assert loaded.file_type == "csv"
    text = loaded.pages[0].text
    assert "M-01 Air Compressor" in text
    assert "10:15" in text
    assert "88 kW" in text
    assert "41 kW" in text


def test_unsupported_extension_rejected() -> None:
    with pytest.raises(DocumentValidationError, match="Unsupported file type"):
        load_document_from_bytes("script.exe", b"binary data")


def test_empty_file_rejected() -> None:
    with pytest.raises(DocumentValidationError, match="empty"):
        load_document_from_bytes("blank.txt", b"")


def test_whitespace_only_file_rejected() -> None:
    with pytest.raises(DocumentValidationError, match="No readable text"):
        load_document_from_bytes("spaces.md", b"   \n\t\n  ")


def test_oversized_file_rejected() -> None:
    with pytest.raises(DocumentValidationError, match="maximum allowed upload size"):
        load_document_from_bytes("big.txt", b"a" * 2048, max_size_bytes=1024)


def test_sanitize_filename_strips_paths() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("safe report (1).pdf") == "safe report (1).pdf"
