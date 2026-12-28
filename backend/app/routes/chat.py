"""RAG chat endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from app.config import settings
from app.database import DatabaseError
from app.embeddings import EmbeddingError
from app.rag_pipeline import (
    LLMAuthenticationError,
    LLMGenerationError,
    LLMQuotaExceededError,
    LLMServiceUnavailableError,
    rag_pipeline,
)
from app.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a user question strictly using retrieved document chunks."""
    if len(request.question) > settings.max_question_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Question exceeds the maximum length of {settings.max_question_length} characters.",
        )

    if not settings.is_gemini_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI provider (Gemini) is not configured. Please set GEMINI_API_KEY on the backend server.",
        )

    if not settings.is_database_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The knowledge base is temporarily unavailable. Please configure DATABASE_URL.",
        )

    try:
        return rag_pipeline.answer_question(
            question=request.question,
            history=request.history,
        )
    except DatabaseError as exc:
        logger.error("Chat failed due to database error.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The knowledge base is temporarily unavailable. Please try again shortly.",
        ) from exc
    except EmbeddingError as exc:
        logger.error("Chat failed during Gemini query embedding.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except LLMQuotaExceededError as exc:
        logger.warning("Chat failed due to Gemini quota/rate limit (status=429).")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMServiceUnavailableError as exc:
        logger.error("Chat failed because Gemini remained temporarily unavailable after retries.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMAuthenticationError as exc:
        logger.error("Chat failed due to Gemini authentication/authorization error.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except LLMGenerationError as exc:
        logger.error("Chat failed during Gemini generation.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
