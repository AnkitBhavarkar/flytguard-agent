# FlytGuard AI — Production Readiness Report

**Architecture:** Unified Drone Cockpit Monolith (`FastAPI` + `SQLite` + `OpenCV` + `NumPy` + `Azure OpenAI` + Vanilla HTML/CSS/JS Dashboard)
**Cloud Target:** Azure Container Apps (`azure-ai-resource-group`, `eastus`)

---

## 1. Implemented Architecture & Database Alignment

- **Backend Modules:** `app/main.py` (REST API & static server), `app/pipeline.py` (OpenCV extraction, motion gating, scenario ingestion), `app/vision.py` (Azure OpenAI Vision client), `app/entity_memory.py` (entity registry & embeddings), `app/alerts.py` (deterministic security rules & battery safety), `app/agent_qa.py` (grounded Q&A & scenario summaries), `app/db.py` (`sqlite3`), `app/models.py` (Pydantic).
- **Database Schema (8 SQLite Tables):** `scenarios`, `frames`, `entities`, `entity_observations`, `telemetry`, `events_log`, `alerts`, `patrol_baseline`.
- **Alert Rules & Safety:** `RULE_A_MIDNIGHT_INTRUSION` (`00:00–05:00`), `RULE_B_LOITERING` (`>= 60s` dwell within contiguous sessions split at `max_observation_gap_sec = 300s`), `RULE_C_BASELINE_ANOMALY` (`patrol_baseline`), and `low_battery_threshold_pct = 20%` undock suppression.

---

## 2. Reliability & Concurrency Hardening

- **SQLite WAL Mode & Busy Timeout:** `app/db.py` configures `timeout=15.0` and `PRAGMA journal_mode = WAL;` for file-backed databases, verified under 8-worker concurrent API load (`test_concurrent_api_requests_succeed_without_db_lock`).
- **Idempotent Scenario Processing & Deduplication:** Concurrent processing of the same `scenario_id` is guarded by a `threading.Lock` (`409 Conflict`), and alerts enforce a unique `dedup_key` index (`idx_alerts_dedup_key`).
- **Graceful AI Failure Fallbacks:**
  - Vision API failures preserve indexed frames with `state_source="vision_failed"`.
  - Embedding API failures fall back to attribute-based matching with `embedding_source="unavailable"`.
  - Q&A LLM failures fall back to `deterministic_fallback` using retrieved SQLite evidence.
- **Schema Migration:** `init_db()` safely migrates pre-existing `entities` and `alerts` tables using `PRAGMA table_info` + `ALTER TABLE`.

---

## 3. Docker, Azure Container Apps & CI/CD Verification

- **Local Docker Verification:** `docker build -t flytguard-ai:local .` and `docker compose up -d` passed (`Docker 29.8.1`), running `uvicorn app.main:app --host 0.0.0.0 --port 8000` (no `--reload`) as non-root `appuser` with SQLite persistence verified across `docker compose restart`.
- **Azure Container Registry:** `flytguardacr3994.azurecr.io/flytguard-ai:v1` pushed in `azure-ai-resource-group` (`eastus`).
- **Azure Container Apps Deployment:**
  - Environment: `flytguard-env` (`eastus`)
  - Container App: `flytguard-ai` (external ingress on port `8000`, `AZURE_OPENAI_API_KEY` stored as `secretref:azure-openai-api-key`, mock flags `false`)
  - Live Public URL: `https://flytguard-ai.wittybay-710ddffc.eastus.azurecontainerapps.io/`
  - Live Verification: `GET /api/health` returned `200 OK` (`{"status":"healthy","service":"FlytGuard AI","database":"connected","db_path":"data/flytguard.db"}`); `GET /` returned `200 OK`.
- **GitHub Actions CI/CD:** Configured in `.github/workflows/deploy.yml` on branch `main` (`https://github.com/AnkitBhavarkar/flytguard-agent.git`) with `AZURE_CREDENTIALS` secret verified. GitHub Actions Run #1 (`4e3a4e5`) and Run #2 (`c740ee6`) both completed with `SUCCESS`, updating `flytguard-ai` on Azure Container Apps.

---

## 4. Test, Benchmark & Live Azure Summary

- **Pytest Suite:** `50 passed` across 8 test modules (`test_database.py`, `test_pipeline.py`, `test_vision.py`, `test_entity_memory.py`, `test_alerts.py`, `test_api.py`, `test_agent_qa.py`, `test_security_reliability.py`).
- **Deterministic Evaluation (`scripts/evaluate.py`):** `45` frames evaluated; `75.56%` Vision calls saved; entity matching `1.0`; alert precision/recall `1.0` (simulated/mock mode).
- **Live Azure OpenAI Verification (`scripts/test_azure_live.py`):** Vision (`gpt-4.1-mini-1`, `3307.29 ms`), Embeddings (`text-embedding-3-small`, `1447.28 ms`, `1536` dims), and Q&A (`gpt-4.1-mini-1`, `2441.92 ms`, `4` evidence records) all passed.

---

## 5. Remaining Limitations

- **No Authentication / Authorization:** Dashboard and REST API endpoints are currently unauthenticated (advisory prototype).
- **No Real Drone-Stream Validation:** Live Azure Vision was verified with a synthetic JPEG, and scenarios use simulated JSON observations rather than live RTSP/RTMP drone feeds.
- **Container Storage Ephemerality:** Azure Container Apps uses local container storage for `data/flytguard.db` unless mounted to Azure Files or migrated to PostgreSQL.
- **Single-Day Timestamps:** Loitering dwell-time calculations use `HH:MM:SS` within a single 24-hour window.
