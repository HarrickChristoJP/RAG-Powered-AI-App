"""Document loading, validation, hashing, and text extraction.

Supports PDF (PyMuPDF), DOCX (python-docx), TXT, Markdown, and CSV files.
Preserves page numbers for PDF documents and keeps tabular/numerical content intact.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
from docx import Document as DocxDocument

from app.config import ALLOWED_EXTENSIONS, settings
from app.models import ExtractedPage, LoadedDocument


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails format, size, or content validation."""


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal paths and unsafe characters from filenames."""
    base_name = Path(filename or "document").name
    cleaned = re.sub(r"[^\w.\- ()]", "_", base_name).strip()
    return cleaned or "document"


def compute_sha256(data: bytes) -> str:
    """Return the hex SHA-256 hash of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    """Clean excessive whitespace while preserving paragraphs, lines, and tables."""
    if not text:
        return ""
    # Normalize line endings
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and stray non-printable control chars (keep tab and newline)
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
    # Collapse repeated spaces/tabs on each line without collapsing line structure
    cleaned_lines: List[str] = []
    for line in normalized.split("\n"):
        # Preserve pipe-delimited markdown table rows cleanly
        if "|" in line:
            cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
        else:
            cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(cleaned_line)
    normalized = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive blank lines down to 2 newlines (paragraph break)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def validate_file_upload(filename: str, content: bytes, max_size_bytes: Optional[int] = None) -> str:
    """Validate file extension, size limit, and non-empty bytes. Returns lowercased extension."""
    if not filename or not filename.strip():
        raise DocumentValidationError("Filename is missing.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise DocumentValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Supported formats: {supported}."
        )

    limit = max_size_bytes if max_size_bytes is not None else settings.max_upload_size_bytes
    if len(content) == 0:
        raise DocumentValidationError("The uploaded file is empty.")
    if len(content) > limit:
        limit_mb = round(limit / (1024 * 1024), 1)
        raise DocumentValidationError(
            f"File exceeds the maximum allowed upload size of {limit_mb:g} MB."
        )

    return ext


def _extract_pdf(content: bytes) -> tuple[List[ExtractedPage], int]:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    pages: List[ExtractedPage] = []
    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            page_count = len(pdf)
            for idx, page in enumerate(pdf, start=1):
                raw_text = page.get_text("text") or ""
                cleaned = normalize_text(raw_text)
                if cleaned:
                    pages.append(
                        ExtractedPage(
                            text=cleaned,
                            page_number=idx,
                            metadata={"source_type": "pdf"},
                        )
                    )
    except Exception as exc:
        raise DocumentValidationError("Failed to read PDF file. Ensure it is a valid, unencrypted PDF.") from exc

    return pages, page_count


def _extract_docx(content: bytes) -> List[ExtractedPage]:
    """Extract paragraphs and tables from a DOCX file using python-docx."""
    blocks: List[str] = []
    try:
        doc = DocxDocument(io.BytesIO(content))
        # Preserve document order for paragraphs and tables
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                blocks.append(text)

        for table_idx, table in enumerate(doc.tables, start=1):
            table_rows: List[str] = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    table_rows.append(" | ".join(cells))
            if table_rows:
                blocks.append(f"Table {table_idx}:\n" + "\n".join(table_rows))
    except Exception as exc:
        raise DocumentValidationError("Failed to read DOCX file. Ensure it is a valid Word document.") from exc

    combined = normalize_text("\n\n".join(blocks))
    if not combined:
        return []
    return [ExtractedPage(text=combined, page_number=None, metadata={"source_type": "docx"})]


def _decode_text_bytes(content: bytes) -> str:
    """Decode plain text bytes using UTF-8 with safe fallbacks."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _extract_text(content: bytes, source_type: str) -> List[ExtractedPage]:
    """Extract text from TXT or Markdown files."""
    decoded = _decode_text_bytes(content)
    cleaned = normalize_text(decoded)
    if not cleaned:
        return []
    return [ExtractedPage(text=cleaned, page_number=None, metadata={"source_type": source_type})]


def _extract_csv(content: bytes) -> List[ExtractedPage]:
    """Parse CSV content into structured, retrieval-friendly Markdown-like rows."""
    decoded = _decode_text_bytes(content)
    if not decoded.strip():
        return []

    try:
        sample = decoded[:2048]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(io.StringIO(decoded), dialect=dialect)
        rows = [[cell.strip() for cell in row] for row in reader if any(cell.strip() for cell in row)]
    except Exception as exc:
        raise DocumentValidationError("Failed to parse CSV file.") from exc

    if not rows:
        return []

    header = rows[0]
    lines: List[str] = [" | ".join(header)]
    if len(rows) > 1:
        lines.append(" | ".join(["---"] * len(header)))
        for row_num, row in enumerate(rows[1:], start=1):
            # Pad short rows or keep extra columns cleanly
            padded = row + [""] * max(0, len(header) - len(row))
            row_pairs = [
                f"{header[i]}: {padded[i]}" if i < len(header) and header[i] else padded[i]
                for i in range(len(padded))
                if padded[i]
            ]
            lines.append(f"Row {row_num}: " + ", ".join(row_pairs))

    cleaned = normalize_text("\n".join(lines))
    if not cleaned:
        return []
    return [
        ExtractedPage(
            text=cleaned,
            page_number=None,
            metadata={"source_type": "csv", "row_count": max(0, len(rows) - 1)},
        )
    ]


def load_document_from_bytes(
    filename: str,
    content: bytes,
    max_size_bytes: Optional[int] = None,
) -> LoadedDocument:
    """Validate and extract text from raw document bytes."""
    ext = validate_file_upload(filename, content, max_size_bytes=max_size_bytes)
    safe_name = sanitize_filename(filename)
    file_hash = compute_sha256(content)
    page_count: Optional[int] = None

    if ext == ".pdf":
        pages, page_count = _extract_pdf(content)
    elif ext == ".docx":
        pages = _extract_docx(content)
    elif ext == ".txt":
        pages = _extract_text(content, "txt")
    elif ext == ".md":
        pages = _extract_text(content, "md")
    elif ext == ".csv":
        pages = _extract_csv(content)
    else:
        raise DocumentValidationError(f"Unsupported file format: {ext}")

    if not pages:
        raise DocumentValidationError(
            "No readable text could be extracted from the document. "
            "Scanned image-only PDFs or blank files are not supported."
        )

    return LoadedDocument(
        filename=safe_name,
        file_type=ext.lstrip("."),
        file_hash=file_hash,
        file_size_bytes=len(content),
        pages=pages,
        page_count=page_count,
        metadata={
            "original_filename": safe_name,
            "extension": ext,
            "extracted_page_count": len(pages),
        },
    )


def load_document_from_path(path: Path) -> LoadedDocument:
    """Validate and extract text from a local file path."""
    raw = path.read_bytes()
    return load_document_from_bytes(path.name, raw)
