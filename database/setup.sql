-- =============================================================================
-- PlantPulse AI — Knowledge Assistant
-- Supabase PostgreSQL + pgvector Setup Script
-- =============================================================================
-- Run this script in the Supabase SQL Editor (or via psql) before starting
-- the backend application.
-- =============================================================================

-- 1. Enable pgvector extension for vector similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Enable pgcrypto for gen_random_uuid() (usually already enabled on Supabase)
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 3. Documents metadata table
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    file_size_bytes BIGINT NOT NULL DEFAULT 0,
    page_count INTEGER,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'indexed',
    is_seed BOOLEAN NOT NULL DEFAULT FALSE,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Document chunks table with pgvector embedding column
-- Dimension 1536 matches Gemini gemini-embedding-001 with output_dimensionality=1536
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    content TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    embedding vector(1536) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_document_chunk_index UNIQUE (document_id, chunk_index)
);

-- 5. Indexes for fast lookups and vector similarity search
CREATE INDEX IF NOT EXISTS idx_documents_file_hash ON documents (file_hash);
CREATE INDEX IF NOT EXISTS idx_documents_created_at ON documents (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON document_chunks (document_id);

-- HNSW index for fast approximate cosine similarity search (works even on empty tables)
-- Note: pgvector >= 0.5.0 is required for HNSW. Supabase supports HNSW out of the box.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops);

-- 6. Optional helper RPC / function for cosine similarity search
-- The Python backend also executes parameterized cosine distance queries directly,
-- and this function is provided for convenience or direct Supabase inspection.
CREATE OR REPLACE FUNCTION match_document_chunks(
    query_embedding vector(1536),
    match_count INTEGER DEFAULT 5,
    similarity_threshold FLOAT DEFAULT 0.0
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    filename TEXT,
    chunk_index INTEGER,
    page_number INTEGER,
    content TEXT,
    metadata JSONB,
    similarity FLOAT
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        c.id AS chunk_id,
        c.document_id,
        d.filename,
        c.chunk_index,
        c.page_number,
        c.content,
        c.metadata,
        1 - (c.embedding <=> query_embedding) AS similarity
    FROM document_chunks c
    INNER JOIN documents d ON d.id = c.document_id
    WHERE (1 - (c.embedding <=> query_embedding)) >= similarity_threshold
    ORDER BY c.embedding <=> query_embedding ASC
    LIMIT match_count;
$$;
