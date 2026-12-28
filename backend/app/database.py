"""Database access layer for Supabase PostgreSQL with pgvector.

All SQL statements are strictly parameterized to prevent SQL injection.
Vectors are passed as pgvector text literals cast explicitly with ``::vector``
so queries work reliably across both direct PostgreSQL connections and
Supabase PgBouncer connection poolers.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

from app.config import Settings, settings as default_settings
from app.models import DocumentChunk, DocumentRecord, RetrievedChunk

logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Raised when the vector database is unavailable or a query fails."""


def format_pgvector(values: Sequence[float]) -> str:
    """Serialize an embedding vector into pgvector literal syntax."""
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


class DatabaseManager:
    """Manages connections and CRUD / vector similarity queries for Supabase."""

    def __init__(self, config: Optional[Settings] = None) -> None:
        self.config = config or default_settings
        self._pool: Optional[ThreadedConnectionPool] = None

    def _ensure_pool(self) -> ThreadedConnectionPool:
        if not self.config.is_database_configured:
            raise DatabaseError(
                "Database is not configured. Please set a valid DATABASE_URL environment variable."
            )
        if self._pool is None:
            try:
                self._pool = ThreadedConnectionPool(
                    minconn=1,
                    maxconn=8,
                    dsn=self.config.database_url,
                    connect_timeout=10,
                )
            except psycopg2.Error as exc:
                logger.error("Failed to initialize database connection pool: %s", type(exc).__name__)
                raise DatabaseError(
                    "Unable to connect to the vector database. Verify DATABASE_URL and network access."
                ) from exc
        return self._pool

    def close(self) -> None:
        """Close all pooled database connections."""
        if self._pool is not None:
            try:
                self._pool.closeall()
            except Exception:
                pass
            self._pool = None

    @contextmanager
    def connection(self) -> Generator[Any, None, None]:
        """Borrow a connection from the pool and commit/rollback cleanly."""
        pool = self._ensure_pool()
        conn = None
        try:
            conn = pool.getconn()
            yield conn
            conn.commit()
        except psycopg2.Error as exc:
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            logger.error("Database query error: %s", type(exc).__name__)
            raise DatabaseError(
                "A database error occurred while accessing the knowledge base."
            ) from exc
        finally:
            if conn is not None:
                pool.putconn(conn)

    def check_health(self) -> Tuple[bool, str, int, int]:
        """Return (connected, message, document_count, chunk_count)."""
        if not self.config.is_database_configured:
            return False, "DATABASE_URL is not configured.", 0, 0
        try:
            with self.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.execute(
                        """
                        SELECT
                            (SELECT COUNT(*) FROM documents),
                            (SELECT COUNT(*) FROM document_chunks)
                        """
                    )
                    row = cur.fetchone()
                    doc_count = int(row[0]) if row else 0
                    chunk_count = int(row[1]) if row else 0
            return True, "Connected to PostgreSQL + pgvector.", doc_count, chunk_count
        except DatabaseError as exc:
            return False, str(exc), 0, 0
        except Exception:
            logger.error("Unexpected error during database health check.")
            return False, "Unable to verify database tables. Run database/setup.sql first.", 0, 0

    @staticmethod
    def _row_to_document(row: Dict[str, Any]) -> DocumentRecord:
        return DocumentRecord(
            id=str(row["id"]),
            filename=row["filename"],
            file_type=row["file_type"],
            file_hash=row["file_hash"],
            file_size_bytes=int(row["file_size_bytes"]),
            page_count=row["page_count"],
            chunk_count=int(row["chunk_count"]),
            status=row["status"],
            is_seed=bool(row["is_seed"]),
            metadata=row["metadata"] if isinstance(row["metadata"], dict) else {},
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_documents(self) -> List[DocumentRecord]:
        """Return all indexed documents ordered newest first."""
        query = """
            SELECT
                id, filename, file_type, file_hash, file_size_bytes,
                page_count, chunk_count, status, is_seed, metadata,
                created_at, updated_at
            FROM documents
            ORDER BY is_seed DESC, created_at DESC
        """
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(query)
                rows = cur.fetchall()
        return [self._row_to_document(dict(row)) for row in rows]

    def get_document_by_id(self, document_id: str) -> Optional[DocumentRecord]:
        """Look up a document by its UUID."""
        query = """
            SELECT
                id, filename, file_type, file_hash, file_size_bytes,
                page_count, chunk_count, status, is_seed, metadata,
                created_at, updated_at
            FROM documents
            WHERE id = %s
        """
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(query, (document_id,))
                row = cur.fetchone()
        return self._row_to_document(dict(row)) if row else None

    def get_document_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        """Look up a document by its SHA-256 content hash."""
        query = """
            SELECT
                id, filename, file_type, file_hash, file_size_bytes,
                page_count, chunk_count, status, is_seed, metadata,
                created_at, updated_at
            FROM documents
            WHERE file_hash = %s
        """
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(query, (file_hash,))
                row = cur.fetchone()
        return self._row_to_document(dict(row)) if row else None

    def get_document_by_filename(self, filename: str) -> Optional[DocumentRecord]:
        """Look up the most recent document with an exact filename."""
        query = """
            SELECT
                id, filename, file_type, file_hash, file_size_bytes,
                page_count, chunk_count, status, is_seed, metadata,
                created_at, updated_at
            FROM documents
            WHERE filename = %s
            ORDER BY updated_at DESC
            LIMIT 1
        """
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(query, (filename,))
                row = cur.fetchone()
        return self._row_to_document(dict(row)) if row else None

    def save_document_with_chunks(
        self,
        *,
        filename: str,
        file_type: str,
        file_hash: str,
        file_size_bytes: int,
        page_count: Optional[int],
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
        is_seed: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        replace_document_id: Optional[str] = None,
    ) -> DocumentRecord:
        """Atomically store a document and all of its embedded chunks.

        If ``replace_document_id`` is provided, the previous document record and
        its chunks are updated/replaced inside the same transaction so no orphaned
        vectors are ever left behind.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        meta_json = json.dumps(metadata or {})

        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                if replace_document_id:
                    # Clear existing chunks first so old vectors are removed atomically
                    cur.execute(
                        "DELETE FROM document_chunks WHERE document_id = %s",
                        (replace_document_id,),
                    )
                    cur.execute(
                        """
                        UPDATE documents
                        SET
                            filename = %s,
                            file_type = %s,
                            file_hash = %s,
                            file_size_bytes = %s,
                            page_count = %s,
                            chunk_count = %s,
                            status = 'indexed',
                            is_seed = %s,
                            metadata = %s::jsonb,
                            updated_at = NOW()
                        WHERE id = %s
                        RETURNING
                            id, filename, file_type, file_hash, file_size_bytes,
                            page_count, chunk_count, status, is_seed, metadata,
                            created_at, updated_at
                        """,
                        (
                            filename,
                            file_type,
                            file_hash,
                            file_size_bytes,
                            page_count,
                            len(chunks),
                            is_seed,
                            meta_json,
                            replace_document_id,
                        ),
                    )
                    doc_row = cur.fetchone()
                    if not doc_row:
                        raise DatabaseError("Document scheduled for replacement no longer exists.")
                else:
                    cur.execute(
                        """
                        INSERT INTO documents (
                            filename, file_type, file_hash, file_size_bytes,
                            page_count, chunk_count, status, is_seed, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, 'indexed', %s, %s::jsonb)
                        RETURNING
                            id, filename, file_type, file_hash, file_size_bytes,
                            page_count, chunk_count, status, is_seed, metadata,
                            created_at, updated_at
                        """,
                        (
                            filename,
                            file_type,
                            file_hash,
                            file_size_bytes,
                            page_count,
                            len(chunks),
                            is_seed,
                            meta_json,
                        ),
                    )
                    doc_row = cur.fetchone()

                document_id = str(doc_row["id"])

                chunk_rows = [
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.content,
                        chunk.char_count,
                        format_pgvector(embedding),
                        json.dumps(chunk.metadata or {}),
                    )
                    for chunk, embedding in zip(chunks, embeddings)
                ]

                if chunk_rows:
                    psycopg2.extras.execute_values(
                        cur,
                        """
                        INSERT INTO document_chunks (
                            document_id, chunk_index, page_number, content,
                            char_count, embedding, metadata
                        )
                        VALUES %s
                        """,
                        chunk_rows,
                        template="(%s, %s, %s, %s, %s, %s::vector, %s::jsonb)",
                    )

        return self._row_to_document(dict(doc_row))

    def delete_document(self, document_id: str) -> Optional[DocumentRecord]:
        """Delete a document and cascade-delete all associated chunks."""
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                # Explicit chunk cleanup + ON DELETE CASCADE guarantees no orphans
                cur.execute(
                    "DELETE FROM document_chunks WHERE document_id = %s",
                    (document_id,),
                )
                cur.execute(
                    """
                    DELETE FROM documents
                    WHERE id = %s
                    RETURNING
                        id, filename, file_type, file_hash, file_size_bytes,
                        page_count, chunk_count, status, is_seed, metadata,
                        created_at, updated_at
                    """,
                    (document_id,),
                )
                row = cur.fetchone()
        return self._row_to_document(dict(row)) if row else None

    def find_mismatched_embedding_documents(
        self,
        *,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimension: int,
    ) -> List[DocumentRecord]:
        """Return documents whose stored embedding metadata does not match the active model.

        This detects legacy OpenAI-indexed documents (missing ``embedding_provider``)
        as well as incomplete or different-model indexing records.
        """
        query = """
            SELECT
                id, filename, file_type, file_hash, file_size_bytes,
                page_count, chunk_count, status, is_seed, metadata,
                created_at, updated_at
            FROM documents
            WHERE (metadata->>'embedding_provider') IS DISTINCT FROM %s
               OR (metadata->>'embedding_model') IS DISTINCT FROM %s
               OR (metadata->>'embedding_dimension') IS DISTINCT FROM %s
               OR status <> 'indexed'
            ORDER BY is_seed DESC, filename ASC
        """
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    query,
                    (embedding_provider, embedding_model, str(int(embedding_dimension))),
                )
                rows = cur.fetchall()
        return [self._row_to_document(dict(row)) for row in rows]

    def purge_legacy_embeddings(
        self,
        *,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimension: int,
    ) -> Tuple[int, List[str]]:
        """Delete all chunks not matching the active embedding provider/model/dimension.

        Preserves ``documents`` metadata rows so uploaded filenames remain visible:
        - Seed documents are marked ``needs_reindex`` and immediately re-indexed from disk.
        - Uploaded (non-seed) documents are marked ``needs_reindex`` with ``chunk_count = 0``
          so the UI clearly identifies which files need to be uploaded again.

        Returns ``(purged_document_count, uploaded_filenames_needing_reupload)``.
        """
        dim_str = str(int(embedding_dimension))
        reupload_files: List[str] = []
        purged_doc_count = 0

        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                # 1. Remove any chunk vectors whose own metadata doesn't match Gemini
                cur.execute(
                    """
                    DELETE FROM document_chunks
                    WHERE (metadata->>'embedding_provider') IS DISTINCT FROM %s
                       OR (metadata->>'embedding_model') IS DISTINCT FROM %s
                       OR (metadata->>'embedding_dimension') IS DISTINCT FROM %s
                    """,
                    (embedding_provider, embedding_model, dim_str),
                )

                # 2. Identify mismatched documents (including legacy OpenAI or incomplete rows)
                cur.execute(
                    """
                    SELECT id, filename, is_seed, status, chunk_count
                    FROM documents
                    WHERE (metadata->>'embedding_provider') IS DISTINCT FROM %s
                       OR (metadata->>'embedding_model') IS DISTINCT FROM %s
                       OR (metadata->>'embedding_dimension') IS DISTINCT FROM %s
                    """,
                    (embedding_provider, embedding_model, dim_str),
                )
                mismatched_docs = cur.fetchall()

                for row in mismatched_docs:
                    doc_id = str(row["id"])
                    is_seed = bool(row["is_seed"])
                    # Ensure zero vectors remain for this document
                    cur.execute(
                        "DELETE FROM document_chunks WHERE document_id = %s",
                        (doc_id,),
                    )
                    reason = (
                        "Seed document queued for Gemini re-indexing."
                        if is_seed
                        else "Previous OpenAI/legacy embeddings were cleared during migration to Gemini. Please re-upload this file to re-index."
                    )
                    patch = json.dumps({"reindex_reason": reason})
                    cur.execute(
                        """
                        UPDATE documents
                        SET
                            status = 'needs_reindex',
                            chunk_count = 0,
                            metadata = COALESCE(metadata, '{}'::jsonb) || %s::jsonb,
                            updated_at = NOW()
                        WHERE id = %s
                        """,
                        (patch, doc_id),
                    )
                    purged_doc_count += 1
                    if not is_seed:
                        reupload_files.append(row["filename"])

        return purged_doc_count, reupload_files

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_dimension: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Perform cosine similarity search against pgvector embeddings.

        When provider/model/dimension filters are supplied, only chunks created in
        that exact vector space are searched so embeddings from different providers
        (e.g. OpenAI vs Gemini) are never mixed.
        """
        vector_literal = format_pgvector(query_embedding)
        conditions = ["(1 - (c.embedding <=> %s::vector)) >= %s"]
        params: List[Any] = [vector_literal, float(similarity_threshold)]

        if embedding_provider is not None:
            conditions.append("(c.metadata->>'embedding_provider') = %s")
            params.append(embedding_provider)
        if embedding_model is not None:
            conditions.append("(c.metadata->>'embedding_model') = %s")
            params.append(embedding_model)
        if embedding_dimension is not None:
            conditions.append("(c.metadata->>'embedding_dimension') = %s")
            params.append(str(int(embedding_dimension)))

        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.chunk_index,
                c.page_number,
                c.content,
                c.metadata,
                1 - (c.embedding <=> %s::vector) AS similarity
            FROM document_chunks c
            INNER JOIN documents d ON d.id = c.document_id
            WHERE {where_clause}
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s
        """
        execute_params = tuple([vector_literal, *params, vector_literal, int(top_k)])
        with self.connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql, execute_params)
                rows = cur.fetchall()

        results: List[RetrievedChunk] = []
        for row in rows:
            results.append(
                RetrievedChunk(
                    chunk_id=str(row["chunk_id"]),
                    document_id=str(row["document_id"]),
                    filename=row["filename"],
                    chunk_index=int(row["chunk_index"]),
                    page_number=row["page_number"],
                    content=row["content"],
                    similarity=float(row["similarity"]),
                    metadata=row["metadata"] if isinstance(row["metadata"], dict) else {},
                )
            )
        return results

    def get_counts(self) -> Tuple[int, int]:
        """Return (total_documents, total_chunks)."""
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM documents),
                        (SELECT COUNT(*) FROM document_chunks)
                    """
                )
                row = cur.fetchone()
        if not row:
            return 0, 0
        return int(row[0]), int(row[1])


db = DatabaseManager()
