"""Google Gemini embedding generation service with batching and L2 normalization.

Uses the official ``google-genai`` SDK with ``gemini-embedding-001`` and
``output_dimensionality=1536`` to match the Supabase ``pgvector`` ``vector(1536)``
schema. Every vector is validated for exact dimension and L2-normalized because
truncated Matryoshka/reduced-dimension embeddings from Gemini are not guaranteed
to have unit length.
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import EMBEDDING_PROVIDER, Settings, settings as default_settings

logger = logging.getLogger(__name__)

TASK_RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or returns invalid vectors."""


def normalize_vector(vector: Sequence[float]) -> List[float]:
    """L2-normalize an embedding vector so cosine similarity is consistent."""
    values = [float(x) for x in vector]
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0 or not math.isfinite(norm):
        raise EmbeddingError("Received a zero or non-finite embedding vector from Gemini.")
    return [v / norm for v in values]


class EmbeddingService:
    """Generates normalized vector embeddings using the Google Gen AI SDK."""

    provider_name: str = EMBEDDING_PROVIDER

    def __init__(
        self,
        config: Optional[Settings] = None,
        client: Optional[genai.Client] = None,
    ) -> None:
        self.config = config or default_settings
        self._client = client

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        if not self.config.is_gemini_configured:
            raise EmbeddingError(
                "GEMINI_API_KEY is not configured. Please set a valid Google Gemini API key."
            )
        self._client = genai.Client(api_key=self.config.gemini_api_key)
        return self._client

    def _validate_and_normalize(self, raw_values: Sequence[float]) -> List[float]:
        expected_dim = self.config.gemini_embedding_dimension
        if len(raw_values) != expected_dim:
            raise EmbeddingError(
                f"Embedding dimension mismatch: expected {expected_dim}, "
                f"got {len(raw_values)} from model '{self.config.gemini_embedding_model}'."
            )
        return normalize_vector(raw_values)

    def _embed_batch(self, texts: Sequence[str], *, task_type: str) -> List[List[float]]:
        client = self._get_client()
        expected_dim = self.config.gemini_embedding_dimension
        embed_config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=expected_dim,
        )

        try:
            response = client.models.embed_content(
                model=self.config.gemini_embedding_model,
                contents=list(texts),
                config=embed_config,
            )
        except genai_errors.APIError as exc:
            logger.error("Gemini embedding API error: %s", type(exc).__name__)
            raise EmbeddingError(
                "Failed to generate embeddings from the Gemini API. "
                "Verify your GEMINI_API_KEY, embedding model name, and quota."
            ) from exc
        except EmbeddingError:
            raise
        except Exception as exc:
            logger.error("Unexpected Gemini embedding error: %s", type(exc).__name__)
            raise EmbeddingError(
                "An unexpected error occurred while generating embeddings with Gemini."
            ) from exc

        embeddings = getattr(response, "embeddings", None)
        if not embeddings or len(embeddings) != len(texts):
            raise EmbeddingError(
                f"Gemini embedding API returned an unexpected number of vectors "
                f"(expected {len(texts)}, got {len(embeddings) if embeddings else 0})."
            )

        return [self._validate_and_normalize(item.values) for item in embeddings]

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        task_type: str = TASK_RETRIEVAL_DOCUMENT,
    ) -> List[List[float]]:
        """Generate normalized document embeddings in configurable batches."""
        cleaned_texts = [t.strip() for t in texts]
        if not cleaned_texts:
            return []
        if any(not t for t in cleaned_texts):
            raise EmbeddingError("Cannot generate embeddings for empty text entries.")

        batch_size = self.config.embedding_batch_size
        all_embeddings: List[List[float]] = []

        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            all_embeddings.extend(self._embed_batch(batch, task_type=task_type))

        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized embedding vector for a single user query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingError("Query text cannot be empty.")
        return self.embed_texts([cleaned], task_type=TASK_RETRIEVAL_QUERY)[0]


embedding_service = EmbeddingService()
