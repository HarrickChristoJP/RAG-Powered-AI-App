"""OpenAI embedding generation service with batching and safe error handling."""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

from openai import OpenAI, OpenAIError

from app.config import EMBEDDING_DIMENSION, Settings, settings as default_settings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or the AI provider is unavailable."""


class EmbeddingService:
    """Generates vector embeddings using the configured OpenAI embedding model."""

    def __init__(
        self,
        config: Optional[Settings] = None,
        client: Optional[OpenAI] = None,
    ) -> None:
        self.config = config or default_settings
        self._client = client

    def _get_client(self) -> OpenAI:
        if self._client is not None:
            return self._client
        if not self.config.is_openai_configured:
            raise EmbeddingError(
                "OPENAI_API_KEY is not configured. Please set a valid OpenAI API key."
            )
        self._client = OpenAI(api_key=self.config.openai_api_key)
        return self._client

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Generate embeddings for a list of strings in configurable batches."""
        cleaned_texts = [t.strip() for t in texts]
        if not cleaned_texts:
            return []
        if any(not t for t in cleaned_texts):
            raise EmbeddingError("Cannot generate embeddings for empty text entries.")

        client = self._get_client()
        batch_size = self.config.embedding_batch_size
        all_embeddings: List[List[float]] = []

        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            try:
                response = client.embeddings.create(
                    model=self.config.openai_embedding_model,
                    input=batch,
                )
            except OpenAIError as exc:
                logger.error("OpenAI embedding API error: %s", type(exc).__name__)
                raise EmbeddingError(
                    "Failed to generate embeddings from the OpenAI API. "
                    "Verify your API key, model name, and quota."
                ) from exc
            except Exception as exc:
                logger.error("Unexpected embedding error: %s", type(exc).__name__)
                raise EmbeddingError("An unexpected error occurred while generating embeddings.") from exc

            ordered = sorted(response.data, key=lambda item: item.index)
            if len(ordered) != len(batch):
                raise EmbeddingError("Embedding API returned an unexpected number of vectors.")

            for item in ordered:
                vector = [float(x) for x in item.embedding]
                if len(vector) != EMBEDDING_DIMENSION:
                    logger.warning(
                        "Embedding dimension mismatch: expected %d, got %d (model=%s).",
                        EMBEDDING_DIMENSION,
                        len(vector),
                        self.config.openai_embedding_model,
                    )
                all_embeddings.append(vector)

        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """Generate an embedding vector for a single user query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingError("Query text cannot be empty.")
        return self.embed_texts([cleaned])[0]


embedding_service = EmbeddingService()
