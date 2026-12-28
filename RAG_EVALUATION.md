# PlantPulse AI — RAG Evaluation Report (Google Gemini)

> **Transparency Notice:** Live end-to-end tests against **Supabase `pgvector`** and the **Google Gemini API** were **NOT executed** in this environment because neither `GEMINI_API_KEY` nor `DATABASE_URL` is configured locally. All results reported below distinguish clearly between:
> 1. **Executed automated unit/component tests** (`pytest`, mocked `google-genai` SDK + real seed document loading/chunking), and
> 2. **Pending live integration tests** (must be run after configuring Supabase and Gemini credentials).

---

## 1. Environment & Test Execution Summary

- **Test runner:** `pytest 8.4.2` on Python 3.10.0 (`backend/.venv`)
- **Installed AI SDK:** `google-genai 1.75.0` (`openai` package uninstalled)
- **Configured models (unchanged):**
  - Chat model: `gemini-3.8-flash`
  - Embedding model: `gemini-embedding-001` (`output_dimensionality=1536`, L2-normalized)
- **Command executed:** `backend\.venv\Scripts\pytest.exe tests -v`
- **Result:** **47 passed, 0 failed, 2 deprecation warnings** (3.87s)
- **Frontend build check:** `npm --prefix frontend run build` — **SUCCEEDED** (Vite 6.4.6, built in 5.62s)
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

## 4. Transient Gemini 503 Retry & Resilience Hardening

**Production issue observed (from user-inspected Render logs):**
- Gemini document and query embeddings returned HTTP 200; all 4 seed documents indexed; Supabase `pgvector` returned 5 chunks.
- Gemini `generateContent` returned HTTP 503 twice, causing the backend to return HTTP 502 to the frontend.

**SDK inspection findings (`google-genai 1.75.0`):**
- Default `SyncHttpxClient` timeout is `5.0s` when `HttpOptions.timeout` is unset.
- Default SDK retry policy uses `tenacity` with 5 attempts and does not honor `Retry-After` headers.
- The backend now configures `HttpOptions(timeout=30000, retry_options=HttpRetryOptions(attempts=1))` on the `generate_content` client (30s timeout, SDK internal retries disabled to prevent double-retrying) and runs a dedicated, bounded retry loop in `backend/app/rag_pipeline.py`.

**Retry & error-handling behavior verified via mocked unit tests:**

| Behavior | Test Case (`tests/test_rag_pipeline.py`) | Status |
| --- | --- | --- |
| Transient 503 recovers on retry | `test_retry_first_503_then_second_succeeds_preserves_context_and_citations` — retries once (~2.0–2.5s backoff), preserves exact prompt/system instruction/few-shots/history/context, calls `retriever.retrieve()` strictly once, retains all citations, logs model/status/attempt/sanitized error without credentials | PASSED |
| All 3 attempts return 503 | `test_retry_all_three_503_attempts_fail_with_bounded_backoff` — 3 total attempts (2 sleeps: ~2.0–2.5s, ~4.0–4.5s; cap configured at 8s), raises `LLMServiceUnavailableError` (mapped to HTTP 503) with temporary-unavailable message stating question is preserved | PASSED |
| Auth failures not retried | `test_authentication_failure_is_not_retried` (`401`, `403`, invalid API key `400`) — 1 attempt, 0 sleeps, secret redacted in logs | PASSED |
| Permanent 4xx not retried | `test_permanent_400_invalid_request_is_not_retried` — 1 attempt, 0 sleeps, raises `LLMGenerationError` | PASSED |
| Quota error (429) handled separately | `test_quota_429_error_handled_separately_without_retrying` — 1 attempt, 0 sleeps, raises `LLMQuotaExceededError` (mapped to HTTP 429) with Retry-After hint and preserved-question message | PASSED |
| `Retry-After` honored & capped | `test_retry_respects_retry_after_header_and_caps_large_values` — numeric seconds, HTTP-date parsing, capped at `gemini_retry_max_retry_after_seconds` (15s), exponential step 3 = 8s + jitter | PASSED |
| Transport timeouts retried | `test_transport_timeout_retries_then_raises_unavailable` — `httpx.ReadTimeout` retried up to 3 attempts, raises `LLMServiceUnavailableError` | PASSED |
| Credential redaction | `test_sanitize_error_message_scrubs_credentials` — redacts `AIza...` keys, `key=...`, and `Bearer` tokens | PASSED |
| Client timeout & single SDK attempt | `test_get_client_configures_timeout_and_disables_sdk_double_retry` — verifies `timeout=30000` ms and `retry_options.attempts=1` | PASSED |
| API status mapping | `test_chat_endpoint_maps_unavailable_and_quota_errors` — `/api/chat` returns HTTP 503 for exhausted transient errors and HTTP 429 for quota errors | PASSED |

> **Transparency:** All retry tests above use mocked `google-genai` exceptions and responses. Live retry verification against the production Gemini endpoint has **not** been executed in this environment.

---

## 5. How to Run the Live Evaluation After Setup

1. Set `GEMINI_API_KEY` and `DATABASE_URL` in `.env` (local) or Render Dashboard (production).
2. Restart the backend so `seed_loader.py` clears any legacy embeddings and indexes the 4 seed docs with Gemini.
3. Verify `GET /api/health` returns `"status": "ok"`, `"ai_provider": "gemini"`, `"chat_model": "gemini-3.8-flash"`, `"embedding_model": "gemini-embedding-001"`, `"embedding_dimension": 1536`, and `"document_count": 4`.
4. Send all 5 evaluation questions via the UI or `POST /api/chat` and record actual outputs and similarity scores here.
