# FlytGuard AI — Production Readiness Report

**Target Architecture:** Unified Drone Cockpit Monolith (Docker / Azure Container Apps ready)

---

## 1. Reliability & Concurrency Hardening

- **SQLite WAL Mode & Busy Timeout:** `app/db.py` configures `timeout=15.0` and `PRAGMA journal_mode = WAL;` for file-backed databases, verified under 8-worker concurrent API load (`test_concurrent_api_requests_succeed_without_db_lock`).
- **Idempotent Scenario Processing & Deduplication:** Concurrent processing of the same `scenario_id` is guarded by a `threading.Lock` (`409 Conflict`), and alerts enforce a unique `dedup_key` index (`idx_alerts_dedup_key`).
- **Graceful AI Failure Fallbacks:**
  - Vision API failures preserve indexed frames with `state_source="vision_failed"`.
  - Embedding API failures fall back to attribute-based matching with `embedding_source="unavailable"`.
  - Q&A LLM failures fall back to `deterministic_fallback` using retrieved SQLite evidence.
- **Schema Migration:** `init_db()` safely migrates pre-existing `entities` and `alerts` tables using `PRAGMA table_info` + `ALTER TABLE`.

---

## 2. Docker Packaging & Runtime Verification (Stage 9.1)

- **`Dockerfile`:** Based on `python:3.11-slim`, installs `libglib2.0-0` for `opencv-python-headless`, runs as non-root `appuser`, includes a `/api/health` `HEALTHCHECK`, and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000` without `--reload`.
- **`.dockerignore`:** Excludes `.venv/`, `.env`, `.git/`, `*.db`, `data/thumbnails/`, `tests/`, and `reports/`.
- **`docker-compose.yml`:** Configures persistent volume `flytguard_data:/app/data`, optional `.env` (`required: false`), and `${HOST_PORT:-8000}:8000` port mapping.

### Observed Docker Checks (`docker build` & `docker compose`)
- **`docker build -t flytguard-ai:local .`:** **Passed** (`Docker version 29.8.1`).
- **`docker compose up -d`:** **Passed** (verified on `HOST_PORT=8010` because another unrelated container on the host already occupied port `8000`).
- **Production Command Check:** `docker inspect flytguard-ai --format '{{.Config.Cmd}}'` returned `[uvicorn app.main:app --host 0.0.0.0 --port 8000]` (no `--reload`).
- **HTTP Runtime Checks:**
  - `GET /api/health` → `200 OK`
  - `GET /` → `200 OK` (contains `FlytGuard AI`)
  - `GET /static/styles.css` → `200 OK`
  - `GET /static/app.js` → `200 OK`
  - `POST /api/scenarios/scenario_2_midnight_loitering/process` → `200 OK` (`frames_indexed=2`, `entities_registered=1`, `alerts_generated=1`)
- **SQLite Persistence Across `docker compose restart`:** **Passed** — `GET /api/dashboard/summary` returned `{"total_frames":2,"total_entities":1,"open_alerts":1,"critical_alerts":1,"processed_scenarios":1}` both before and after container restart.
- **Container Logs:** Clean startup/shutdown logs with no errors and no exposed API keys or secrets.

---

## 3. Test & Benchmark Summary

- **Pytest Suite:** `50 passed in 28.79s` across `test_database.py`, `test_pipeline.py`, `test_vision.py`, `test_entity_memory.py`, `test_alerts.py`, `test_api.py`, `test_agent_qa.py`, and `test_security_reliability.py`.
- **Evaluation Benchmark (`scripts/evaluate.py`):** 45/45 frames evaluated; `75.56%` Vision calls saved via motion gating; entity matching accuracy `1.0`; alert precision/recall `1.0` (mock/simulated mode).
- **Remaining Blockers / Not Yet Executed:**
  - Live Azure OpenAI Vision, Embedding, and Chat API calls were **not** executed (no real Azure credentials provided).
  - Azure Container Apps cloud deployment was **not** executed (out of scope for Stage 9.1).
