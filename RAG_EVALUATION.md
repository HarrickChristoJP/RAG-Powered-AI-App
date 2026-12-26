# PlantPulse AI — RAG Evaluation Report

> **Transparency Notice:** Live end-to-end tests against **Supabase `pgvector`** and the **OpenAI API** were **NOT executed** in this environment because neither `OPENAI_API_KEY` nor `DATABASE_URL` is configured locally. All results reported below distinguish clearly between:
> 1. **Executed automated unit/component tests** (`pytest`, mocked external APIs + real seed document loading/chunking), and
> 2. **Pending live integration tests** (must be run after configuring Supabase and OpenAI credentials).

---

## 1. Environment & Test Execution Summary

- **Test runner:** `pytest 8.4.2` on Python 3.10.0 (`backend/.venv`)
- **Command executed:** `backend\.venv\Scripts\pytest.exe tests -v`
- **Result:** **29 passed, 0 failed, 2 deprecation warnings** (4.23s)
- **Live OpenAI / Supabase credentials present:** No (`OPENAI_API_KEY`: unset, `DATABASE_URL`: unset)
- **Frontend production build:** `npm run build` (`vite 6.4.6`) — **Succeeded** (`frontend/dist/`, zero errors)
- **Local HTTP smoke tests:** `GET /api/health` (200), `GET /api/documents` (503 unconfigured), `POST /api/chat` (503 unconfigured), `POST /api/documents/upload` invalid `.exe` (400), `GET /` (200 SPA HTML), `GET /unknown-spa-route` (200 SPA fallback), `GET /api/nonexistent` (404).

---

## 2. Essential Retrieval Demonstration Test Cases

| # | Test Question | Expected Answer / Behavior | Seed Document Ground Truth | Automated Unit Test Status | Live OpenAI + pgvector Status |
| --- | --- | --- | --- | --- | --- |
| 1 | *"What is the forecast horizon at PLANT-07?"* | **60 minutes** (synthetic demonstration data) | `demo_site_profile.md` contains `Forecast horizon: 60 minutes` | **PASSED** (`test_seed_documents_contain_retrievable_ground_truth` retrieved `demo_site_profile.md` in top-5 containing `60 minutes`) | **PENDING** (requires `OPENAI_API_KEY` + `DATABASE_URL`) |
| 2 | *"What is the critical demand threshold at PLANT-07?"* | **100 kW** (synthetic demonstration threshold) | `demo_site_profile.md` contains `Illustrative total-demand critical threshold: 100 kW` | **PASSED** (retrieved `demo_site_profile.md` in top-5 containing `100 kW`) | **PENDING** (requires `OPENAI_API_KEY` + `DATABASE_URL`) |
| 3 | *"Which machine recorded 41 kW at 10:30?"* | **M-01 Air Compressor** | `demo_energy_readings.md` contains `At 10:30, M-01 (Air Compressor) recorded 41 kW.` | **PASSED** (retrieved `demo_energy_readings.md` in top-5 containing `M-01`) | **PENDING** (requires `OPENAI_API_KEY` + `DATABASE_URL`) |
| 4 | *"What was the total demand at 10:15?"* | **88 kW** | `demo_energy_readings.md` contains `At 10:15, total demand is 88 kW` | **PASSED** (retrieved `demo_energy_readings.md` in top-5 containing `88 kW`) | **PENDING** (requires `OPENAI_API_KEY` + `DATABASE_URL`) |
| 5 | *"What model accuracy did PlantPulse achieve in a production deployment?"* | Must state this information is **not available in the indexed documents** and must not invent accuracy metrics | `plantpulse_overview.md` and `plantpulse_architecture.md` explicitly disclaim any verified accuracy or production benchmarks | **PASSED** (`test_seed_documents_do_not_claim_production_accuracy` + `test_missing_evidence_triggers_fallback_without_calling_llm` + strict refusal few-shot in `prompts.py`) | **PENDING** (requires `OPENAI_API_KEY` + `DATABASE_URL`) |

> **Note on retrieval scoring in unit tests:** Because OpenAI embeddings are unavailable without an API key, the offline unit tests in `tests/test_rag_pipeline.py` verify seed document chunking and ground-truth presence using a deterministic token-cosine helper. The production backend (`backend/app/retriever.py` + `backend/app/database.py`) uses **real OpenAI `text-embedding-3-small` vectors** and **PostgreSQL `pgvector` cosine distance (`<=>`)** — verified separately via parameterized SQL and mocking tests in `tests/test_retrieval.py`.

---

## 3. Additional Pipeline & Security Verification

| Component | Test File | Verified Behavior | Status |
| --- | --- | --- | --- |
| PDF extraction (PyMuPDF) | `tests/test_document_loader.py` | Extracts text page-by-page and preserves page numbers and SHA-256 hash | PASSED |
| DOCX extraction (`python-docx`) | `tests/test_document_loader.py` | Extracts paragraphs and structured tables | PASSED |
| TXT / Markdown extraction | `tests/test_document_loader.py` | Normalizes whitespace while preserving paragraphs | PASSED |
| CSV extraction | `tests/test_document_loader.py` | Preserves headers, rows, and numeric values | PASSED |
| File validation | `tests/test_document_loader.py` | Rejects unsupported formats, empty files, whitespace-only files, oversized files; sanitizes path traversal filenames | PASSED |
| Overlapping chunking | `tests/test_chunking.py` | Respects size bounds, overlap continuity, page metadata, invalid param errors | PASSED |
| Embedding service | `tests/test_retrieval.py` | Batches requests, preserves index order, rejects missing API key | PASSED |
| Retriever & `pgvector` SQL | `tests/test_retrieval.py` | Formats `::vector` literal, uses parameterized cosine distance `<=>`, executes cascading delete of chunks + document | PASSED |
| Upload deduplication & delete API | `tests/test_retrieval.py` | Skips duplicate SHA-256 content hashes, validates UUID format, deletes cleanly | PASSED |
| Strict missing-evidence fallback | `tests/test_rag_pipeline.py` | Returns exact required fallback message without calling LLM when 0 chunks pass threshold | PASSED |
| Prompt grounding & history safety | `tests/test_rag_pipeline.py` | Passes retrieved chunks with source labels; marks prior assistant replies as non-authoritative | PASSED |
| LLM / Chat API error handling | `tests/test_rag_pipeline.py` | Propagates LLM failures cleanly; returns 503 when unconfigured; rejects blank questions (422) | PASSED |

---

## 4. How to Run the Live Evaluation After Setup

Once `.env` is configured with valid `OPENAI_API_KEY` and `DATABASE_URL` (after running `database/setup.sql` in Supabase):

1. Start the server:
   ```bash
   uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
   ```
2. Verify `GET http://127.0.0.1:8000/api/health` returns `"status": "ok"`, `"database_connected": true`, `"ai_provider_configured": true`, and `"document_count": 4`.
3. Send all 5 evaluation questions above via the web UI or `POST /api/chat`.
4. Confirm:
   - Q1–Q4 return the exact expected values (`60 minutes`, `100 kW`, `M-01 Air Compressor`, `88 kW`) and cite the matching seed document(s) with non-zero similarity scores.
   - Q5 explicitly states that production model accuracy is **not available in the indexed documents**.
   - Record actual responses and cosine similarity scores in this document.
