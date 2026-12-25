# FlytGuard AI — System Architecture

**Project:** FlytGuard AI (Agentic AI Drone Security Analyst)  
**Architecture Style:** Unified Drone Cockpit Monolith (Option A)  
**Deployment Target:** Docker & Azure Container Apps  

---

## 1. Architectural Overview & Core Engineering Decisions

FlytGuard AI is structured as a **modular monolith** served by a single **FastAPI** application. This keeps local development, testing, and Azure Container Apps deployment simple while maintaining clean module boundaries that can later be extracted into distributed services.

### Key Engineering Decisions
1. **Complete Frame-by-Frame Indexing:** Every extracted video frame is persisted in SQLite—including static frames—so the timeline has zero blind spots.
2. **Motion Gating for Cost Control Only:** OpenCV motion detection gates which frames are sent to Azure OpenAI `gpt-4o-mini` Vision. Motion gating reduces API cost and latency without omitting frames from the index.
3. **Honest Analysis Provenance:** A frame skipped by motion gating is recorded as `analysis_status = "motion_skipped"` and is **never** claimed to have been independently analyzed by AI.
4. **Simulated vs. Visual Detection Separation:** Every detection and telemetry record carries an explicit `detection_source` (`"visual_ai"` vs. `"simulated"`), ensuring transparent auditability.
5. **Deterministic Security Rules:** All alert severity levels, intrusion triggers, and baseline anomaly flags are computed by deterministic Python rules—never left to LLM discretion.
6. **AI for Perception, Context & Q&A:** Azure OpenAI `gpt-4o-mini` handles visual scene extraction, contextual alert summarization, and follow-up Q&A; `text-embedding-3-small` powers semantic matching and retrieval.
7. **Telemetry-Enforced Safety Guardrails:** Low drone battery (< safe threshold) deterministically suppresses unsafe undocking/launch recommendations in both the alert engine and AI-assisted recommendations.

---

## 2. Mermaid Architecture Diagram

```mermaid
flowchart TD
    UI["Mission Control Dashboard (HTML / Tailwind / JS)"] -->|REST / JSON| API["FastAPI Backend (app/main.py)"]

    subgraph Monolith["Unified Drone Cockpit Monolith"]
        API --> PIPE["Video & Telemetry Pipeline (app/pipeline.py)"]
        API --> QA["Agentic Q&A Engine (app/agent_qa.py)"]
        API --> DB["SQLite Storage Layer (app/db.py)"]

        PIPE -->|Extract & Motion Gate| CV["OpenCV Frame Processor"]
        PIPE -->|Simulated Drone State| TEL["Telemetry Simulator"]
        PIPE -->|Motion-Positive Frames| VISION["Azure OpenAI GPT-4o-mini Vision"]
        PIPE -->|Entity Descriptions| EMB["Azure OpenAI text-embedding-3-small"]
        PIPE -->|Match & Register| REG["Stateful Entity Registry"]
        PIPE -->|Evaluate Rules & Battery| ALERTS["Deterministic Alert Engine (app/alerts.py)"]

        REG <-->|Cosine Similarity| VEC["NumPy Vector Search"]
        QA <-->|Cosine Similarity| VEC
        QA -->|Context Synthesis| REASON["Azure OpenAI GPT-4o-mini"]
        ALERTS -->|Optional Summary| REASON

        PIPE --> DB
        REG --> DB
        ALERTS --> DB
        VEC <--> DB
    end

    subgraph Data["Local / Container Persistence"]
        DB --> SQLITE[("SQLite DB (flytguard.db)")]
        PIPE --> SCEN["Scenario Videos & Metadata (data/scenarios/)"]
    end
```

---

## 3. Video and Telemetry Data Flow

1. **Scenario Ingestion:** A patrol scenario provides a video source (or scenario frame sequence) and a corresponding simulated drone telemetry stream (`timestamp`, `zone`, `battery_pct`, `dock_status`, `altitude_m`).
2. **Frame Extraction:** OpenCV reads the video at a configured sampling rate (e.g., 1 FPS or scenario interval) and saves/references each frame with its `frame_index` and `timestamp`.
3. **Motion Gating:** OpenCV compares the current frame against the previous frame using grayscale Gaussian blur + absolute difference + contour/pixel threshold:
   - **Static Frame (`has_motion = False`):** Indexed in SQLite immediately with `analysis_status = "motion_skipped"` and `ai_analyzed = False`. No Vision API call is made.
   - **Motion-Positive Frame (`has_motion = True`) or Initial Keyframe:** Marked `analysis_status = "pending_ai"` and dispatched to the AI processing workflow.
4. **Telemetry Binding:** Each indexed frame is paired with the nearest simulated telemetry snapshot (`telemetry_snapshots`) so downstream rules always know the drone's battery and dock state at that exact moment.
5. **Provenance Tagging:** Any detection produced by `gpt-4o-mini` Vision is tagged `detection_source = "visual_ai"`. Any injected scenario telemetry or synthetic test event is tagged `detection_source = "simulated"`.

---

## 4. Database Entity Relationships

All persistent state is stored in SQLite (`app/db.py`) with normalized tables:

```mermaid
erDiagram
    SCENARIOS ||--o{ FRAMES : contains
    SCENARIOS ||--o{ TELEMETRY_SNAPSHOTS : records
    SCENARIOS ||--o{ ALERTS : generates
    FRAMES ||--o| FRAME_EMBEDDINGS : has
    FRAMES ||--o{ ENTITY_SIGHTINGS : captures
    ENTITIES ||--o{ ENTITY_SIGHTINGS : appears_in
    ENTITIES ||--o{ ALERTS : triggers
    FRAMES ||--o{ ALERTS : evidences

    SCENARIOS {
        string id PK
        string name
        string description
        string status
        datetime created_at
    }

    FRAMES {
        int id PK
        string scenario_id FK
        int frame_index
        string timestamp
        string zone
        boolean has_motion
        string analysis_status
        string detection_source
        string summary
        string raw_detections_json
    }

    TELEMETRY_SNAPSHOTS {
        int id PK
        string scenario_id FK
        string timestamp
        int battery_pct
        string dock_status
        string current_zone
        float altitude_m
    }

    ENTITIES {
        string id PK
        string entity_type
        string canonical_label
        string attributes_json
        blob embedding_vector
        datetime first_seen
        datetime last_seen
        int sighting_count
    }

    ENTITY_SIGHTINGS {
        int id PK
        string entity_id FK
        int frame_id FK
        string timestamp
        string zone
        float similarity_score
        string detection_source
    }

    FRAME_EMBEDDINGS {
        int frame_id PK
        blob vector_bytes
        int dimension
    }

    ALERTS {
        string id PK
        string scenario_id FK
        int frame_id FK
        string entity_id FK
        string timestamp
        string zone
        string severity
        string rule_id
        string title
        string recommendation
        boolean undock_suppressed
        string detection_source
    }
```

---

## 5. AI Processing Workflow

1. **Vision Perception (`gpt-4o-mini`):**
   - Receives only motion-gated frames (base64-encoded) along with frame timestamp and zone metadata.
   - Outputs structured JSON: scene summary, detected objects (`entity_type`, `color`, `make_model`, `label`, `confidence`), and activity description.
2. **Embedding Generation (`text-embedding-3-small`):**
   - Converts each analyzed frame's structured summary and each detected entity's canonical description into dense float32 vectors.
   - Vectors are stored as binary blobs in SQLite (`FRAME_EMBEDDINGS` and `ENTITIES`) and loaded into NumPy arrays for fast in-memory cosine similarity.
3. **Contextual Reasoning & Q&A (`gpt-4o-mini`):**
   - **Alert Enrichment:** Given a deterministic alert, `gpt-4o-mini` drafts a concise operator brief strictly constrained by the rule output and telemetry flags (e.g., if `undock_suppressed=True`, it must not suggest launching the drone).
   - **Follow-Up Q&A (`app/agent_qa.py`):** Embeds the user's question with `text-embedding-3-small`, computes NumPy cosine similarity against `FRAME_EMBEDDINGS`, retrieves top-$k$ frames plus matching `ENTITIES` and `ALERTS` from SQLite, and synthesizes a grounded answer citing exact frame indices, timestamps, and detection sources.

---

## 6. Alert Generation Workflow

Security decisions are executed in `app/alerts.py` using **deterministic Python rules**:

1. **Rule Evaluation:**
   - **Rule `R-MIDNIGHT-INTRUSION`:** If `entity_type == "person"` and `zone == "Main Gate"` and time is within `00:00–05:00` → Severity: `CRITICAL`.
   - **Rule `R-BASELINE-ANOMALY`:** If `zone == "Generator Yard"` and `entity_type in {"person", "vehicle"}` (violating zero-activity baseline) → Severity: `HIGH`.
   - **Rule `R-REPEAT-ENTITY`:** If `entity.sighting_count >= 2` across distinct time windows (e.g., `09:15` and `14:30` at `Garage`) → Severity: `INFO` or `MEDIUM` (configurable per zone policy) with linked history.
2. **Telemetry Safety Gate:**
   - Inspects the latest `TELEMETRY_SNAPSHOTS` for `battery_pct` and `dock_status`.
   - **Low-Battery Guardrail:** If `battery_pct < MIN_SAFE_BATTERY_PCT` (e.g., `25%`), `undock_suppressed` is set to `True`. Any recommendation to undock or fly is stripped/blocked, and the recommendation is set to safe ground verification (e.g., *"Drone battery low (XX%): undocking suppressed. Monitor fixed cameras or dispatch on-site security."*).
3. **Persistence:** Alerts are written to `ALERTS` with `rule_id`, `severity`, `undock_suppressed`, `frame_id`, `entity_id`, and `detection_source`.

---

## 7. Cross-Frame Entity Memory Design

To recognize the **blue Ford F150** at `09:15` and again at `14:30` as the same vehicle:

1. **Canonical Entity Representation:** Each registered entity in `ENTITIES` stores:
   - `entity_type` (e.g., `vehicle`, `person`)
   - Normalized `attributes_json` (e.g., `{"color": "blue", "make": "Ford", "model": "F150"}`)
   - `embedding_vector` from `text-embedding-3-small` on `"blue Ford F150 pickup truck"`
   - `first_seen`, `last_seen`, `sighting_count`
2. **Hybrid Matching Pipeline:**
   - When a new detection arrives, the registry filters candidate entities of the same `entity_type`.
   - Computes **NumPy cosine similarity** between the new detection's embedding and stored entity embeddings.
   - Applies an attribute compatibility bonus/check (e.g., exact color/make/model match).
   - If the combined similarity score exceeds `ENTITY_MATCH_THRESHOLD`, the detection is linked to the existing `entity_id` via `ENTITY_SIGHTINGS`, updating `last_seen` and incrementing `sighting_count`.
   - Otherwise, a new canonical entity record is created.

---

## 8. Scalability Approach for Future Multi-Drone Deployment

While Stage 1–N implements the **Unified Drone Cockpit Monolith** for rapid iteration and single-container deployment on **Azure Container Apps**, the module boundaries map cleanly to a future multi-drone production architecture:

| Component | Monolith (Current) | Multi-Drone Production (Future) |
| :--- | :--- | :--- |
| **Video Ingestion** | Local `app/pipeline.py` loop | Per-drone edge/stream workers pushing frames to Azure Service Bus / Event Hubs |
| **Storage** | SQLite (`flytguard.db`) | Azure Database for PostgreSQL partitioned by `drone_id` and `site_id` |
| **Vector Search** | In-memory NumPy cosine similarity | `pgvector` or Azure AI Search for cross-site, multi-million-frame indexing |
| **Entity Registry** | Single-process SQLite + NumPy | Centralized Entity Service with Redis cache for real-time cross-drone handoff |
| **Alert & Safety Engine** | `app/alerts.py` module | Stateless rule-evaluation workers consuming telemetry + detection events |
| **Deployment** | Single Docker container on Azure Container Apps | Horizontally scaled ACA services with KEDA autoscaling on queue depth |
