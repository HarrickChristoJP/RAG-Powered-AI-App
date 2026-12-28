"""Configuration management for PlantPulse AI backend.

Loads settings from environment variables and `.env` files without ever
printing or exposing secret values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Resolve project paths relative to this file: backend/app/config.py
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load .env from project root first, then backend/.env if present (never override OS env)
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(BACKEND_DIR / ".env", override=False)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}
EMBEDDING_PROVIDER = "gemini"
DEFAULT_EMBEDDING_DIMENSION = 1536  # Matches Supabase pgvector vector(1536) column


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _parse_float(value: str | None, default: float) -> float:
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _parse_csv_list(value: str | None, default: List[str]) -> List[str]:
    if not value or not value.strip():
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development").strip())
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())

    # Google Gemini API settings
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_chat_model: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
        )
    )
    gemini_embedding_model: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
            or "gemini-embedding-001"
        )
    )
    gemini_embedding_dimension: int = field(
        default_factory=lambda: _parse_int(
            os.getenv("GEMINI_EMBEDDING_DIMENSION"),
            DEFAULT_EMBEDDING_DIMENSION,
        )
    )

    # Gemini generation timeout & bounded retry settings (for transient 5xx/network errors)
    gemini_request_timeout_seconds: float = field(
        default_factory=lambda: max(
            5.0, min(60.0, _parse_float(os.getenv("GEMINI_REQUEST_TIMEOUT_SECONDS"), 30.0))
        )
    )
    gemini_generation_max_attempts: int = field(
        default_factory=lambda: max(
            1, min(5, _parse_int(os.getenv("GEMINI_GENERATION_MAX_ATTEMPTS"), 3))
        )
    )
    gemini_retry_base_delay_seconds: float = field(
        default_factory=lambda: max(
            0.1, min(10.0, _parse_float(os.getenv("GEMINI_RETRY_BASE_DELAY_SECONDS"), 2.0))
        )
    )
    gemini_retry_max_delay_seconds: float = field(
        default_factory=lambda: max(
            0.5, min(30.0, _parse_float(os.getenv("GEMINI_RETRY_MAX_DELAY_SECONDS"), 8.0))
        )
    )
    gemini_retry_jitter_seconds: float = field(
        default_factory=lambda: max(
            0.0, min(2.0, _parse_float(os.getenv("GEMINI_RETRY_JITTER_SECONDS"), 0.5))
        )
    )
    gemini_retry_max_retry_after_seconds: float = field(
        default_factory=lambda: max(
            1.0, min(30.0, _parse_float(os.getenv("GEMINI_RETRY_MAX_RETRY_AFTER_SECONDS"), 15.0))
        )
    )

    # Database settings
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "").strip())

    # RAG tuning parameters
    retrieval_top_k: int = field(
        default_factory=lambda: max(1, min(20, _parse_int(os.getenv("RETRIEVAL_TOP_K"), 5)))
    )
    similarity_threshold: float = field(
        default_factory=lambda: max(0.0, min(1.0, _parse_float(os.getenv("SIMILARITY_THRESHOLD"), 0.25)))
    )
    chunk_size: int = field(
        default_factory=lambda: max(200, _parse_int(os.getenv("CHUNK_SIZE"), 800))
    )
    chunk_overlap: int = field(
        default_factory=lambda: max(0, _parse_int(os.getenv("CHUNK_OVERLAP"), 150))
    )
    embedding_batch_size: int = field(
        default_factory=lambda: max(1, min(100, _parse_int(os.getenv("EMBEDDING_BATCH_SIZE"), 32)))
    )

    # Upload & chat limits
    max_upload_size_mb: int = field(
        default_factory=lambda: max(1, min(100, _parse_int(os.getenv("MAX_UPLOAD_SIZE_MB"), 15)))
    )
    max_question_length: int = field(
        default_factory=lambda: max(100, _parse_int(os.getenv("MAX_QUESTION_LENGTH"), 2000))
    )
    max_history_messages: int = field(
        default_factory=lambda: max(0, min(20, _parse_int(os.getenv("MAX_HISTORY_MESSAGES"), 6)))
    )

    # Seed documents
    seed_docs_on_startup: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("SEED_DOCS_ON_STARTUP"), True)
    )
    seed_docs_dir: Path = field(default_factory=lambda: BACKEND_DIR / "seed_docs")

    # Frontend build path for single-service production deployment
    frontend_dist_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "frontend" / "dist")

    # CORS origins for local development
    cors_origins: List[str] = field(
        default_factory=lambda: _parse_csv_list(
            os.getenv("CORS_ORIGINS"),
            ["http://localhost:5173", "http://127.0.0.1:5173"],
        )
    )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_gemini_configured(self) -> bool:
        key = self.gemini_api_key
        if not key:
            return False
        placeholder_prefixes = ("your_gemini", "your_api", "placeholder", "replace_")
        return not key.lower().startswith(placeholder_prefixes)

    @property
    def is_database_configured(self) -> bool:
        url = self.database_url
        if not url:
            return False
        lowered = url.lower()
        return (
            (lowered.startswith("postgresql://") or lowered.startswith("postgres://"))
            and "your-project-ref" not in lowered
            and "your_password" not in lowered
        )


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()


settings = get_settings()
