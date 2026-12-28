"""FastAPI application entrypoint for PlantPulse AI — Knowledge Assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import db
from app.routes import chat, documents, health
from app.seed_loader import run_seed_indexing

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup and shutdown hooks."""
    logger.info(
        "Starting PlantPulse AI backend (env=%s, provider=gemini, chat_model=%s, embedding_model=%s, embedding_dim=%d, db_configured=%s, ai_configured=%s).",
        settings.app_env,
        settings.gemini_chat_model,
        settings.gemini_embedding_model,
        settings.gemini_embedding_dimension,
        settings.is_database_configured,
        settings.is_gemini_configured,
    )
    # Run automatic idempotent seed indexing without crashing startup if keys/DB are missing
    seed_status = run_seed_indexing()
    logger.info("Seed indexing status: %s — %s", seed_status.state, seed_status.message)
    try:
        yield
    finally:
        db.close()
        logger.info("PlantPulse AI backend shut down cleanly.")


app = FastAPI(
    title="PlantPulse AI — Knowledge Assistant API",
    description="Retrieval-Augmented Generation (RAG) API backed by Google Gemini and Supabase pgvector.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local Vite development
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Prevent internal stack traces or secrets from leaking to API clients."""
    logger.error("Unhandled server exception: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please try again later."},
    )


# Register API routers
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(chat.router)


def _mount_frontend(application: FastAPI, dist_dir: Path) -> None:
    """Serve the compiled React frontend from FastAPI in single-service production mode."""
    index_file = dist_dir / "index.html"
    assets_dir = dist_dir / "assets"

    if assets_dir.exists() and assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @application.get("/", include_in_schema=False)
    def serve_root():
        if index_file.exists():
            return FileResponse(str(index_file))
        return JSONResponse(
            {
                "name": "PlantPulse AI — Knowledge Assistant",
                "status": "running",
                "message": "Frontend build not found. Run `npm run build` inside frontend/ or use the Vite dev server.",
                "docs": "/docs",
            }
        )

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        requested_file = (dist_dir / full_path).resolve()
        # Prevent path traversal outside frontend/dist
        if (
            index_file.exists()
            and requested_file.is_file()
            and str(requested_file).startswith(str(dist_dir.resolve()))
        ):
            return FileResponse(str(requested_file))
        if index_file.exists():
            return FileResponse(str(index_file))
        raise HTTPException(status_code=404, detail="Not found.")


_mount_frontend(app, settings.frontend_dist_dir)
