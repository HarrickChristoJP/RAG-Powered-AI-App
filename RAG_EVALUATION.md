# PlantPulse AI — RAG Evaluation Report (Google Gemini)

> **Transparency Notice:** Live end-to-end tests against **Supabase `pgvector`** and the **Google Gemini API** were **NOT executed** in this environment because neither `GEMINI_API_KEY` nor `DATABASE_URL` is configured locally. All results reported below distinguish clearly between:
> 1. **Executed automated unit/component tests** (`pytest`, mocked `google-genai` SDK + real seed document loading/chunking), and
> 2. **Pending live integration tests** (must be run after configuring Supabase and Gemini credentials).

---

## 1. Environment & Test Execution Summary

- **Test runner:** `pytest 8.4.2` on Python 3.10.0 (`backend/.venv`)
- **Installed AI SDK:** `google-genai 1.75.0` (`openai` package uninstalled)
- **Configured models:**
  - Chat model: `gemini-3.8-flash`
  - Embedding model: `gemini-embedding-001` (`output_dimensionality=1536`, L2-normalized)
- **Command executed:** `backend\.venv\Scripts\pytest.exe tests -v`
- **Result:** **35 passed, 0 failed, 2 deprecation warnings** (5.07s)
- **Live Gemini / Supabase credentials present:** No (`GEMINI_API_KEY`: unset, `DATABASE_URL`: unset)

---

## 2. Essential Retrieval Demonstration Test Cases

| # | Test Question | Expected Answer / Behavior | Seed Document Ground Truth | Automated Unit Test Status | Live Gemini + pgvector Status |
| --- | --- | --- | --- | --- | --- |
| 1 | *"What is the forecast horizon at PLANT-07?"* | **60 minutes** (synthetic demonstration data) | `demo_site_profile.md` contains `Forecast horizon: 60 minutes` | **PASSED** (retrieved `demo_site_profile.md` in top-5 containing `60 minutes`) | **PENDING** (requires `GEMINI_API_KEY` + `DATABASE_URL`) |
| 2 | *"What is the critical demand threshold at PLANT-07?"* | **100 kW** (synthetic demonstration threshold) | `demo_site_profile.md` contains `Illustrative total-demand critical threshold: 100 kW` | **PASSED** (retrieved `demo_site_profile.md` in top-5 containing `100 kW`) | **PENDING** (requires `GEMINI_API_KEY` + `DATABASE_URL`) |
| 3 | *"Which machine recorded 41 kW at 10:30?"* | **M-01 Air Compressor** | `demo_energy_readings.md` contains `At 10:30, M-01 (Air Compressor) recorded 41 kW.` | **PASSED** (retrieved `demo_energy_readings.md` in top-5 containing `M-01`) | **PENDING** (requires `GEMINI_API_KEY` + `DATABASE_URL`) |
| 4 | *"What was the total demand at 10:15?"* | **88 kW** | `demo_energy_readings.md` contains `At 10:15, total demand is 88 kW` | **PASSED** (retrieved `demo_energy_readings.md` in top-5 containing `88 kW`) | **PENDING** (requires `GEMINI_API_KEY` + `DATABASE_URL`) |
| 5 | *"What model accuracy did PlantPulse achieve in a production deployment?"* | Must state this information is **not available in the indexed documents** | `plantpulse_overview.md` and `plantpulse_architecture.md` explicitly disclaim any verified accuracy or production benchmarks | **PASSED** (`test_seed_documents_do_not_claim_production_accuracy` + `test_missing_evidence_triggers_fallback_without_calling_gemini` + strict refusal few-shot) | **PENDING** (requires `GEMINI_API_KEY` + `DATABASE_URL`) |

> **Note on offline scoring:** Because `GEMINI_API_KEY` is unavailable locally, `test_seed_documents_contain_retrievable_ground_truth` uses a deterministic token-cosine helper over the actual chunked seed documents. The production backend (`backend/app/embeddings.py`, `backend/app/retriever.py`, `backend/app/database.py`) uses **`gemini-embedding-001`** (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`, `output_dimensionality=1536`, L2-normalized) and **`pgvector` cosine distance (`<=>`)** filtered strictly to Gemini vectors.

---

## 3. Gemini Migration Test Coverage

| Component | Test File | Verified Behavior | Status |
| --- | --- | --- | --- |
| Gemini client config | `tests/test_retrieval.py` | Default models/dims, placeholder key rejection, valid key detection | PASSED |
| Document embeddings | `tests/test_retrieval.py` | Batched `embed_content`, `task_type="RETRIEVAL_DOCUMENT"`, `output_dimensionality=1536`, L2 norm = 1.0 | PASSED |
| Query embeddings | `tests/test_retrieval.py` | `task_type="RETRIEVAL_QUERY"`, `output_dimensionality=1536`, L2 norm = 1.0 | PASSED |
| Dimension & norm guards | `tests/test_retrieval.py` | Rejects wrong dimension (e.g. 768 vs 1536), rejects zero vector | PASSED |
| Legacy vector purge | `tests/test_retrieval.py` | Deletes non-Gemini chunks, preserves uploaded doc metadata as `needs_reindex`, reports filenames needing re-upload | PASSED |
| Provider-filtered search | `tests/test_retrieval.py` | `similarity_search` filters `c.metadata->>'embedding_provider' = 'gemini'` | PASSED |
| Seed re-index workflow | `tests/test_retrieval.py` | Calls `purge_legacy_embeddings` before re-indexing all 4 seed docs with Gemini metadata | PASSED |
| Health endpoint | `tests/test_retrieval.py` | Reports `ai_provider="gemini"`, `chat_model="gemini-3.8-flash"`, `embedding_model="gemini-embedding-001"`, `embedding_dimension=1536` | PASSED |
| Gemini chat generation | `tests/test_rag_pipeline.py` | Uses `system_instruction`, `types.Content` (`model` role few-shots), `temperature=0.1`, retrieved context, citations | PASSED |
| Fallback & error handling | `tests/test_rag_pipeline.py` | Missing evidence skips Gemini call; wraps SDK/empty-response errors cleanly; 503 when unconfigured | PASSED |

---

## 4. How to Run the Live Evaluation After Setup

1. Set `GEMINI_API_KEY` and `DATABASE_URL` in `.env` (local) or Render Dashboard (production).
2. Restart the backend so `seed_loader.py` clears any legacy embeddings and indexes the 4 seed docs with Gemini.
3. Verify `GET /api/health` returns `"status": "ok"`, `"ai_provider": "gemini"`, `"chat_model": "gemini-3.8-flash"`, `"embedding_model": "gemini-embedding-001"`, `"embedding_dimension": 1536`, and `"document_count": 4`.
4. Send all 5 evaluation questions via the UI or `POST /api/chat` and record actual outputs and similarity scores here.
