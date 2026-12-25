# FlytGuard AI
## Live Demo
- **Dashboard:** https://flytguard-ai.wittybay-710ddffc.eastus.azurecontainerapps.io/
- **API Docs (Swagger):** https://flytguard-ai.wittybay-710ddffc.eastus.azurecontainerapps.io/docs
- **Health Check:** https://flytguard-ai.wittybay-710ddffc.eastus.azurecontainerapps.io/api/health

Agentic AI Drone Security Analyst — Unified Drone Cockpit Monolith.

## Overview

FlytGuard AI analyzes drone security scenarios, evaluates threats and alerts, and provides an interactive analyst cockpit and Q&A interface.

## Tech Stack

- **Backend:** Python 3.11, FastAPI, SQLite
- **Vision & Numeric:** OpenCV, NumPy
- **AI / Embeddings:** Azure OpenAI (`gpt-4o-mini`, `text-embedding-3-small`)
- **Frontend:** HTML, Tailwind CSS, JavaScript
- **Testing & Deployment:** Pytest, Docker, Azure Container Apps

## Project Structure

```text
flytguard-agent/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── db.py
│   ├── models.py
│   ├── pipeline.py
│   ├── vision.py
│   ├── entity_memory.py
│   ├── alerts.py
│   ├── agent_qa.py
│   └── static/
├── data/
│   └── scenarios/
├── scripts/
├── tests/
├── reports/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup

1. Activate the virtual environment:
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and configure your Azure OpenAI settings.

## Azure OpenAI Vision Configuration

To run real frame analysis, provision an **Azure OpenAI** resource in Azure AI Foundry / Azure Portal and deploy a vision-capable model (such as `gpt-4o-mini`).

Set the following environment variables in `.env` (never commit `.env` or hardcode secrets):

| Variable | Description |
| :--- | :--- |
| `AZURE_OPENAI_ENDPOINT` | Your Azure OpenAI resource endpoint URL |
| `AZURE_OPENAI_API_KEY` | Your Azure OpenAI API key |
| `AZURE_OPENAI_API_VERSION` | API version (e.g., `2024-08-01-preview`) |
| `AZURE_OPENAI_VISION_DEPLOYMENT` | Deployment name for your Vision model (e.g., `gpt-4o-mini`) |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Deployment name for your Embedding model (e.g., `text-embedding-3-small`) |
| `FLYTGUARD_VISION_MOCK` | Set to `true` to enable explicit local mock mode without calling Azure |
| `FLYTGUARD_EMBEDDING_MOCK` | Set to `true` to enable deterministic local mock embeddings without calling Azure |

### Enabling Mock Mode

For local development or offline testing without Azure credentials, set:

```env
FLYTGUARD_VISION_MOCK=true
```

Or pass `use_mock=True` / `use_mock_vision=True` in Python. Mock responses are explicitly tagged `state_source="mock_vision"` and `vlm_called=False`, and are never reported as real AI visual detections.

### Simulated Observations vs. Actual Vision Analysis

FlytGuard AI strictly separates frame provenance:
- `visual_ai`: Real Azure OpenAI Vision analysis on a motion-positive video frame (`vlm_called=True`).
- `pending_vision`: Real video frame awaiting Vision analysis (`vlm_called=False`).
- `vision_failed`: Real video frame where Vision API failed; frame remains indexed safely (`vlm_called=False`).
- `motion_skipped`: Static frame skipped by OpenCV motion gating, carrying forward prior state (`vlm_called=False`).
- `mock_vision`: Local placeholder output from explicit mock mode (`vlm_called=False`).
- `simulated`: Deterministic text-based scenario observations (`data/scenarios/*.json`).

## Entity Memory, Embeddings & Repeat Detection

### Entity Registry Architecture
FlytGuard AI maintains a persistent SQLite entity registry (`entities` and `entity_observations` tables in `app/db.py`, managed by `app/entity_memory.py`). Each canonical entity stores its unique `entity_id`, `category`, description, structured attributes (`color`, `object_type`), `first_seen_ts` / `last_seen_ts`, `first_seen_zone` / `last_seen_zone`, `visit_count`, `identity_source`, and normalized embedding vector.

### Embedding Generation & Cosine Similarity
- **Embeddings:** `generate_entity_embedding()` converts an entity's category, description, and attributes into an L2-normalized vector via Azure OpenAI (`text-embedding-3-small`), or a deterministic local vector in mock mode (`embedding_source="mock_embedding"`).
- **Cosine Similarity (in simple terms):** Cosine similarity measures how closely two descriptions point in the same direction (from `0.0` = unrelated to `1.0` = identical meaning), independent of text length.

### How Repeat Detection Works
1. Only genuine new observations (`visual_ai`, `mock_vision`, `simulated`) are evaluated; `motion_skipped` carry-forward frames never create or increment entities.
2. Candidates must share the exact same `category` (vehicles never merge with people).
3. Contradictory visible attributes (e.g., `blue` vs `red`) reject a match, and unknown attributes are never treated as confirmed matches.
4. Combined embedding cosine similarity and attribute compatibility must exceed `similarity_threshold` (default `0.78`) to merge into an existing entity; otherwise a new entity is registered.
5. **Simulated vs. Real Identity Matching:** Text-scenario matches remain tagged `identity_source="simulated"`, whereas Azure Vision matches are tagged `identity_source="visual_ai"`.

## Deterministic Security Alert Engine

### Alert Architecture
`app/alerts.py` evaluates deterministic Python rules over genuine observations (`visual_ai`, `mock_vision`, `simulated`)—never delegating alert decisions to an LLM and never triggering alerts from `motion_skipped`, `pending_vision`, or `vision_failed` frames.

### Implemented Security Rules
- **Rule A — Midnight Intrusion (`RULE_A_MIDNIGHT_INTRUSION`):** Triggers a `CRITICAL` alert when a person is observed in a monitored security zone (`Main Gate`, `Generator Yard`, `Perimeter`) during the configured night window (default `00:00–05:00`).
- **Rule B — Loitering Detection (`RULE_B_LOITERING`):** Triggers a `HIGH` alert when the same entity remains in the same zone across genuine observation timestamps for at least `loitering_dwell_sec` (default `60s`). `motion_skipped` frames do not extend dwell time.
- **Rule C — Patrol Baseline Anomaly (`RULE_C_BASELINE_ANOMALY`):** Compares observations against the `patrol_baseline` SQLite table by zone and hour window, triggering a `HIGH` alert when disallowed categories appear. If no baseline is configured, no false alert is invented.
- **Rule D — Drone Battery Safety:** Evaluates drone battery against `low_battery_threshold_pct` (default `20%`). Low or missing telemetry sets `undock_suppressed=True` and blocks any launch recommendation while still raising the security alert.

### Deduplication, Lifecycle & Advisory Boundary
- **Deduplication:** Each alert carries a stable `dedup_key` (`scenario|rule|zone|entity|timestamp`) enforced by a unique SQLite index so reprocessing the same scenario never creates duplicate alerts.
- **Lifecycle:** Alerts support `OPEN` → `ACKNOWLEDGED` → `RESOLVED` transitions and evidence frame lookup.
- **Security Alert vs. Autonomous Drone Control:** FlytGuard AI is an **advisory** security analyst; alerts provide safety-checked recommendations for human operators and never execute autonomous drone flight or movement commands.

## Running the Application & Mission Control Dashboard

Start the FastAPI server from the project root:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **Dashboard URL:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### REST API Overview
- `GET /api/health` — Application and SQLite health status
- `GET /api/dashboard/summary` — Overview counts and latest simulated telemetry + safety status
- `GET /api/scenarios` / `POST /api/scenarios/{scenario_id}/process` — List and process demo scenarios
- `GET /api/frames` / `GET /api/frames/{frame_id}` — Query indexed frames (by category, zone, entity, timestamp, provenance)
- `GET /api/entities` / `GET /api/entities/{entity_id}` — View registered entities and observation history
- `GET /api/alerts` / `GET /api/alerts/{alert_id}/evidence` — List alerts and inspect linked evidence frames
- `POST /api/alerts/{alert_id}/acknowledge` / `POST /api/alerts/{alert_id}/resolve` — Alert lifecycle actions
- `GET /api/baselines` / `POST /api/baselines` — View and configure zone patrol baselines
- `POST /api/qa/ask` — Grounded AI Security Analyst Q&A with evidence references
- `GET /api/scenarios/{scenario_id}/summary` — Concise record-derived scenario summary

## AI Security Analyst Q&A (RAG-Style Grounding)

### Retrieval & Answer Generation Workflow
1. **Database Evidence Retrieval:** `retrieve_grounded_evidence()` queries SQLite (`frames`, `entities`, `alerts`, `telemetry`) first, ranking genuine observations by query relevance.
2. **Grounding & Hallucination Controls:**
   - `motion_skipped` and `vision_failed` frames are strictly excluded from confirmed detection evidence.
   - Provenance (`simulated` vs. `visual_ai`) is preserved in both evidence references and answers.
   - Queries without matching records return an explicit unavailability message rather than inventing entities or alerts.
3. **Mock vs. Live Azure Mode & Fallback:** Set `FLYTGUARD_QA_MOCK=true` for local mock responses (`answer_source="mock_llm"`). When live Azure credentials are absent or an API call fails, `answer_security_question()` falls back to `deterministic_fallback` using retrieved SQLite evidence.

### Processing Demo Scenarios & Configuring Baselines
1. Open `http://127.0.0.1:8000/` in your browser.
2. *(Optional for Scenario 3)* Under **Patrol Baselines**, add a rule for `Generator Yard` (`0` to `23`, allowed categories empty) and click **Save Baseline**.
3. Click **Process Scenario** on any scenario card under **Scenario Processing** to ingest frames, match entities, and evaluate deterministic alerts.

## Running Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Evaluation Benchmark

Run the deterministic 45-frame evaluation benchmark:

```powershell
.venv\Scripts\python.exe scripts/evaluate.py
```

## Docker Usage

Build and run with Docker Compose (requires Docker Desktop / daemon running and a configured `.env` file):

```powershell
docker compose up --build
```

Or build and run the container directly:

```powershell
docker build -t flytguard-ai:local .
docker run -p 8000:8000 --env-file .env -v flytguard_data:/app/data flytguard-ai:local
```
# flytguard-agent
