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
EMBEDDING_DIMENSION = 1536  # text-embedding-3-small output dimension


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

    # OpenAI settings
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_chat_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    )
    openai_embedding_model: str = field(
        default_factory=lambda: (
            os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
            or "text-embedding-3-small"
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
        default_factory=lambda: max(1, min(256, _parse_int(os.getenv("EMBEDDING_BATCH_SIZE"), 64)))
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
    def is_openai_configured(self) -> bool:
        key = self.openai_api_key
        if not key:
            return False
        placeholder_prefixes = ("your_openai", "sk-your", "placeholder", "replace_")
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
