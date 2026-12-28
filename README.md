# PlantPulse AI — Knowledge Assistant

> **Ask questions. Discover insights. Ground every answer in your documents.**

A complete, deployment-ready **Retrieval-Augmented Generation (RAG)** web application built with **React + Vite**, **FastAPI**, **Google Gemini API** (`google-genai` SDK with `gemini-3.8-flash` and `gemini-embedding-001` at 1536 dimensions), and **Supabase PostgreSQL with `pgvector`**.

---

## Project Overview

**PlantPulse** is an Edge-AI-Based Industrial Energy Demand Forecasting and Peak-Load Advisory System concept under the **Energy Security** theme. This web application (**PlantPulse AI — Knowledge Assistant**) provides a document-grounded AI assistant that answers questions strictly from indexed documentation and synthetic demonstration data rather than relying on an LLM's general knowledge.

### Problem Statement

Industrial plants operate multiple energy-intensive machines with fluctuating, intermittent loads, making it hard for operators to anticipate peak-load conditions. Similarly, teams reviewing engineering documentation need accurate answers grounded in verified documents—not hallucinations.

PlantPulse AI demonstrates genuine document retrieval: every question is embedded with Gemini, matched against normalized 1536-dimensional chunk vectors stored in Supabase `pgvector` using cosine similarity, and answered only from the retrieved context with explicit source citations.

### Key Features

- **Genuine Vector RAG Pipeline**: Every user question triggers Gemini query embedding (`RETRIEVAL_QUERY`) → `pgvector` cosine similarity search → top-5 relevant chunks → context-grounded `gemini-3.8-flash` generation.
- **Multi-Format Document Ingestion**: Supports **PDF** (PyMuPDF with page numbers), **DOCX** (`python-docx`, paragraphs + tables), **TXT**, **Markdown**, and **CSV** (up to 15 MB).
- **Overlapping Boundary-Aware Chunking**: Targets ~800 characters per chunk with ~150 characters of overlap while preserving paragraphs, sentences, tabular rows, and PDF page numbers.
- **Consistent 1536-Dim Normalized Embeddings**: Uses `gemini-embedding-001` with `output_dimensionality=1536`, strict dimension validation, and L2 normalization for both `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY`.
- **Safe OpenAI → Gemini Migration Guard**: Tracks `embedding_provider`, `embedding_model`, and `embedding_dimension` in metadata so incompatible vectors are purged and never mixed. Uploaded documents missing their original files are preserved as `needs_reindex` metadata rows so the UI clearly identifies files to re-upload.
- **Automatic Seed Knowledge Base**: Four initial Markdown documents in `backend/seed_docs/` are indexed idempotently with Gemini on first valid startup.
- **Strict Grounding & Refusal**: Returns a clear fallback message without calling Gemini when no chunks meet the similarity threshold, and explicitly states when indexed documents lack requested facts.
- **Modern SaaS Interface**: Responsive dark-navy UI with teal/blue accents, Markdown & table rendering, expandable source citation panels with similarity scores, upload progress, error recovery/retry, and live Gemini RAG system status.
- **Single-Service Production Deployment**: FastAPI serves both `/api/*` endpoints and the compiled React frontend (`frontend/dist`) for simple deployment on Render.

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Frontend | React.js, Vite, JavaScript, CSS, Lucide React, `react-markdown` + `remark-gfm` |
| Backend | Python, FastAPI, Uvicorn, Pydantic, `python-dotenv` |
| Document Processing | PyMuPDF (`fitz`), `python-docx`, Python `csv` |
| AI Provider | Google Gemini API via official `google-genai` SDK (`gemini-3.8-flash`, `gemini-embedding-001` 1536-dim) |
| Vector Database | Supabase PostgreSQL + `pgvector` (HNSW cosine index) |
| Testing | `pytest`, FastAPI `TestClient` / `httpx` |
| Deployment | Render (single web service) + Supabase |

---

## Architecture

```mermaid
flowchart TD
    subgraph Client["React + Vite Frontend"]
        UI["Chat Interface & Sidebar"]
        SP["Expandable Source Panel"]
    end

    subgraph API["FastAPI Backend"]
        R_DOC["/api/documents/*"]
        R_CHAT["/api/chat"]
        R_HEALTH["/api/health"]
        ING["Ingestion Pipeline\nExtract -> Normalize -> Chunk"]
        RET["Vector Retriever\nCosine Similarity (top-K=5)"]
        RAG["RAG Pipeline\nSystem Prompt + Few-Shots + Context"]
    end

    subgraph External["Cloud Services"]
        GEM_EMB["Gemini Embeddings\n(gemini-embedding-001, 1536d)"]
        GEM_LLM["Gemini Chat Model\n(gemini-3.8-flash)"]
        SUPA["Supabase PostgreSQL\n+ pgvector (HNSW)"]
    end

    UI -->|Upload PDF/DOCX/TXT/MD/CSV| R_DOC
    R_DOC --> ING
    ING -->|Batched chunks (RETRIEVAL_DOCUMENT)| GEM_EMB
    GEM_EMB -->|Normalized 1536-dim vectors| SUPA

    UI -->|Question + recent history| R_CHAT
    R_CHAT --> RET
    RET -->|Embed question (RETRIEVAL_QUERY)| GEM_EMB
    RET -->|Cosine distance query (Gemini only)| SUPA
    SUPA -->|Top-5 matching chunks| RAG
    RAG -->|Grounded context + prompt| GEM_LLM
    GEM_LLM -->|Cited answer| R_CHAT
    R_CHAT -->|Answer + retrieved sources| SP
    UI --> R_HEALTH
```

### Document Ingestion Workflow

1. **Validate** extension (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`), file size (≤ 15 MB), and non-empty content.
2. **Extract** text using PyMuPDF (preserving PDF page numbers), `python-docx`, UTF-8 decoding, or structured CSV parsing.
3. **Normalize** whitespace while keeping paragraphs, line breaks, and Markdown/CSV tables intact.
4. **Chunk** into ~800-character segments with ~150-character overlap respecting sentence/paragraph boundaries.
5. **Embed** chunks in batches using `GEMINI_EMBEDDING_MODEL` (`gemini-embedding-001`) with `task_type="RETRIEVAL_DOCUMENT"`, `output_dimensionality=1536`, strict length verification, and L2 normalization.
6. **Persist** document metadata (including `embedding_provider`, `embedding_model`, `embedding_dimension`) and chunk vectors atomically inside Supabase PostgreSQL; SHA-256 hashes prevent duplicates and replacement cleans up old vectors.

### Vector Retrieval & Chat Workflow

1. Receive user question (and optional recent conversation history used strictly to resolve follow-ups, never as factual evidence).
2. Generate a normalized 1536-dim query embedding using `task_type="RETRIEVAL_QUERY"`.
3. Query `document_chunks` filtered to matching Gemini provider/model/dimension metadata, ordered by cosine distance (`embedding <=> query_embedding`), filtered by `SIMILARITY_THRESHOLD` (default `0.25`), limited to `RETRIEVAL_TOP_K` (default `5`).
4. If no chunks pass the threshold, return the strict fallback message without calling Gemini.
5. Wrap retrieved excerpts as untrusted data with filenames, chunk indices, page numbers (if PDF), and similarity scores.
6. Call `GEMINI_CHAT_MODEL` (`gemini-3.8-flash`) with `system_instruction`, few-shot grounding examples from `backend/app/prompts.py`, bounded history, and retrieved context.
7. Return the answer, retrieved source cards, and retrieval metadata.

---

## Project Structure

```text
PlantPulse-RAG/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, lifespan seeding, SPA static serving
│   │   ├── config.py            # Environment variable configuration
│   │   ├── database.py          # Parameterized PostgreSQL + pgvector access & legacy purge
│   │   ├── models.py            # Internal dataclasses
│   │   ├── schemas.py           # Pydantic API request/response schemas
│   │   ├── document_loader.py   # PDF, DOCX, TXT, MD, CSV extraction & validation
│   │   ├── chunking.py          # Overlapping boundary-aware text chunker
│   │   ├── embeddings.py        # Batched, L2-normalized Gemini embeddings client
│   │   ├── retriever.py         # Vector similarity search service
│   │   ├── rag_pipeline.py      # Full Gemini RAG orchestration & fallback handling
│   │   ├── prompts.py           # System prompt & few-shot examples
│   │   ├── seed_loader.py       # Idempotent startup seeding & OpenAI->Gemini cleanup
│   │   └── routes/
│   │       ├── health.py        # GET /api/health
│   │       ├── documents.py     # GET/POST/DELETE /api/documents
│   │       └── chat.py          # POST /api/chat
│   ├── seed_docs/
│   │   ├── plantpulse_overview.md
│   │   ├── plantpulse_architecture.md
│   │   ├── demo_site_profile.md
│   │   └── demo_energy_readings.md
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Sidebar.jsx
│   │   │   ├── SourcePanel.jsx
│   │   │   ├── ChatMessage.jsx
│   │   │   └── WelcomeScreen.jsx
│   │   ├── pages/
│   │   │   └── ChatPage.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── database/
│   └── setup.sql                # pgvector schema (vector(1536)), HNSW index, RPC helper
├── tests/
│   ├── test_chunking.py
│   ├── test_document_loader.py
│   ├── test_retrieval.py
│   └── test_rag_pipeline.py
├── .env.example
├── .gitignore
├── RAG_EVALUATION.md
├── render.yaml
└── README.md
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Server status, DB connectivity, Gemini provider status, model names, embedding dimension, doc/chunk counts, seed indexing status |
| `GET` | `/api/documents` | List all indexed documents with metadata (including any `needs_reindex` rows after migration) and chunk totals |
| `POST` | `/api/documents/upload` | Upload & index a document (`multipart/form-data`, `file` field, optional `replace` bool) |
| `POST` | `/api/documents/seed` | Purge any legacy non-Gemini embeddings and run idempotent Gemini indexing of `backend/seed_docs/` |
| `DELETE` | `/api/documents/{document_id}` | Delete a document and cascade-delete all associated vector chunks |
| `POST` | `/api/chat` | Run vector retrieval and return a Gemini-generated grounded answer with retrieved source citations |

---

## Environment Variables

Copy `.env.example` to `.env` in the project root and populate the values:

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `GEMINI_CHAT_MODEL` | `gemini-3.8-flash` | Configurable Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Configurable Gemini embedding model |
| `GEMINI_EMBEDDING_DIMENSION` | `1536` | Embedding output dimensionality (matches Supabase `vector(1536)`) |
| `DATABASE_URL` | *(required)* | Supabase PostgreSQL connection string |
| `APP_ENV` | `development` | Environment label (`development` or `production`) |
| `RETRIEVAL_TOP_K` | `5` | Number of chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.25` | Minimum cosine similarity required to accept a chunk |
| `CHUNK_SIZE` | `800` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks in characters |
| `MAX_UPLOAD_SIZE_MB` | `15` | Upload size limit |
| `SEED_DOCS_ON_STARTUP` | `true` | Automatically index `backend/seed_docs/` if not yet indexed |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed origins in local development |

---

## Migrating Existing OpenAI Embeddings to Gemini

The Supabase schema remains `vector(1536)` — **no schema migration or database recreation is needed**.

However, OpenAI vectors and Gemini vectors live in incompatible embedding spaces and must never be mixed. On the first startup (or `POST /api/documents/seed`) with `GEMINI_API_KEY` and `DATABASE_URL` configured:

1. All legacy/non-Gemini chunk vectors are automatically deleted from `document_chunks`.
2. The 4 seed documents are automatically re-indexed from `backend/seed_docs/` using `gemini-embedding-001` (1536 dims, L2-normalized).
3. Any previously uploaded (non-seed) document records keep their metadata row in `documents` with `status = 'needs_reindex'` and `chunk_count = 0`, and are flagged in the sidebar with a **Re-upload required** badge so you know exactly which files to upload again.
4. Retrieval queries also filter strictly by `embedding_provider = 'gemini'`, `embedding_model`, and `embedding_dimension` so mixed vectors can never affect search results.

---

## Supabase Database Setup

1. Create a new project at [supabase.com](https://supabase.com/).
2. Open **SQL Editor** in your Supabase dashboard.
3. Paste the entire contents of [`database/setup.sql`](database/setup.sql) and click **Run**.
   - This enables the `vector` (`pgvector`) extension, creates `documents` and `document_chunks` tables with a `vector(1536)` column, adds an HNSW cosine index, and creates the optional `match_document_chunks` helper function.
4. Go to **Project Settings → Database → Connection string** (URI tab).
   - For Render or IPv4-only networks, choose the **Session pooler** or **Transaction pooler** URI (`aws-0-...pooler.supabase.com:5432/postgres` or `:6543/postgres`) and replace `[YOUR-PASSWORD]` with your database password.
5. Set that URI as `DATABASE_URL` in your `.env` (local) or Render Dashboard (production).

---

## Getting a Gemini API Key

1. Sign in to [Google AI Studio](https://aistudio.google.com/apikey).
2. Click **Create API key** and copy the generated key.
3. Store it only as `GEMINI_API_KEY` in your local `.env` or Render **Environment** settings (never commit it to Git).

---

## Running Locally

### 1. Configure Environment

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY and DATABASE_URL
```

### 2. Backend Setup

```bash
python -m venv backend/.venv

# Windows (PowerShell)
backend\.venv\Scripts\Activate.ps1
# macOS / Linux
# source backend/.venv/bin/activate

pip install -r backend/requirements.txt
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

On first startup with valid credentials, the backend clears any legacy embeddings and automatically indexes the four Markdown seed documents in `backend/seed_docs/` using Gemini.

### 3. Frontend Setup (Development Mode)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies all `/api/*` requests to `http://127.0.0.1:8000`.

### 4. Single-Service Production Preview

```bash
cd frontend && npm run build && cd ..
uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` — FastAPI serves both the built React app and the `/api` backend.

---

## Running Tests

```bash
backend\.venv\Scripts\pytest.exe tests -v
```

Unit tests cover PDF/DOCX/TXT/MD/CSV extraction, chunking and overlap, Gemini client configuration, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types, 1536-dim validation and L2 normalization, legacy vector purge, provider-filtered `pgvector` similarity search, document deletion/deduplication, Gemini chat generation, strict missing-evidence fallback, chat API error handling, and ground-truth checks over the seed documents. External API calls are mocked so the core suite runs without paid API usage.

See [`RAG_EVALUATION.md`](RAG_EVALUATION.md) for the exact evaluation table and verification status.

---

## Deploying to Render

1. Push the updated changes to GitHub (verify `.env` is ignored by Git).
2. In [Render](https://render.com/), open your existing Web Service (or click **New → Blueprint** using `render.yaml`).
3. Update environment variables in Render Dashboard → **Environment**:
   - **Add / Set:**
     - `GEMINI_API_KEY` (your secret Gemini API key)
     - `GEMINI_CHAT_MODEL=gemini-3.8-flash`
     - `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`
     - `GEMINI_EMBEDDING_DIMENSION=1536`
   - **Delete (obsolete OpenAI variables):**
     - `OPENAI_API_KEY`
     - `OPENAI_CHAT_MODEL`
     - `OPENAI_EMBEDDING_MODEL`
   - **Keep unchanged:**
     - `DATABASE_URL`, `APP_ENV`, `RETRIEVAL_TOP_K`, `SIMILARITY_THRESHOLD`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_UPLOAD_SIZE_MB`, `SEED_DOCS_ON_STARTUP`
4. Trigger a deploy and wait for `/api/health` to turn green.
5. Verify deployment:
   - Open the public Render URL.
   - Confirm the sidebar shows **Vector DB: Connected**, **AI Provider: Gemini (Configured)**, **Chat Model: gemini-3.8-flash**, **Embeddings: gemini-embedding-001 (1536d)**, and the **4 seed documents** indexed.
   - Re-upload any previously uploaded non-seed documents flagged **Re-upload required**.
   - Ask the sample questions below and expand the **Retrieved Sources** panel under each answer to verify genuine citations and similarity scores.

---

## Sample Questions

- *What is PlantPulse?*
- *What problem is PlantPulse designed to solve?*
- *What is the forecast horizon in the demonstration scenario?*
- *What is the critical demand threshold at PLANT-07?*
- *Which machine recorded 41 kW at 10:30?*
- *What was the total demand at 10:15?*
- *What model accuracy did PlantPulse achieve in a production deployment?* (Expected: explicitly states the information is not available in the indexed documents.)

> **Note:** The `PLANT-07` documents contain **synthetic demonstration data** created solely to test RAG retrieval—not verified industrial measurements or engineering specifications.
