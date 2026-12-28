"""Vector similarity retriever built on Google Gemini embeddings + Supabase pgvector."""

from __future__ import annotations

import logging
from typing import List, Optional

from app.config import EMBEDDING_PROVIDER, Settings, settings as default_settings
from app.database import DatabaseManager, db as default_db
from app.embeddings import EmbeddingService, embedding_service as default_embedding_service
from app.models import RetrievedChunk

logger = logging.getLogger(__name__)


class Retriever:
    """Retrieves the most relevant document chunks via pgvector cosine similarity."""

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        embedder: Optional[EmbeddingService] = None,
        config: Optional[Settings] = None,
    ) -> None:
        self.db = db_manager or default_db
        self.embedder = embedder or default_embedding_service
        self.config = config or default_settings

    def retrieve(
        self,
        question: str,
        *,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """Embed the question with Gemini and search only matching Gemini vectors in pgvector."""
        k = top_k if top_k is not None else self.config.retrieval_top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.config.similarity_threshold
        )

        logger.info(
            "Embedding user question with Gemini for vector retrieval "
            "(model=%s, dim=%d, top_k=%d, threshold=%.2f).",
            self.config.gemini_embedding_model,
            self.config.gemini_embedding_dimension,
            k,
            threshold,
        )
        query_embedding = self.embedder.embed_query(question)

        results = self.db.similarity_search(
            query_embedding,
            top_k=k,
            similarity_threshold=threshold,
            embedding_provider=EMBEDDING_PROVIDER,
            embedding_model=self.config.gemini_embedding_model,
            embedding_dimension=self.config.gemini_embedding_dimension,
        )
        logger.info("Retrieved %d matching chunk(s) from vector store.", len(results))
        return results


retriever = Retriever()
