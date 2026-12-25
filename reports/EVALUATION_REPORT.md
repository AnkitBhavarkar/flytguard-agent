# FlytGuard AI — Evaluation Report

**Evaluation Scripts:** `scripts/evaluate.py` (deterministic benchmark) and `scripts/test_azure_live.py` (live Azure API verification)

---

## 1. Benchmark Dataset (Deterministic / Mock Mode)

- **Evaluation Mode:** `deterministic_simulated_and_mock_embeddings`
- **Total Labelled Frames:** `45` deterministic observations
- **Coverage:**
  - Midnight intrusions at `Main Gate` (`00:01:00`, `02:15:00`, `04:10:00` including low-battery `15%`)
  - Repeat vehicle tracking at `Garage` (blue Ford F150 at `09:15:00` and `14:30:00`, plus static frames)
  - Distinct vehicle separation at `Garage` (white utility van at `10:00:00`)
  - `Generator Yard` baseline anomalies (`11:15:00`, `11:45:00`) and empty baseline frames (`12:00:00`)
  - Daytime `Main Gate` loitering (`16:00:00` to `16:01:20` = `80s >= 60s` threshold)
  - Static evening frames (`motion_score < 0.05`)

> **Provenance Note:** Section 2 and Section 3a evaluate the deterministic pipeline, motion gating, mock-embedding entity registry, and deterministic alert engine on simulated observations. They are **not** real-world drone video accuracy metrics.

---

## 2. Measured Accuracy & Motion-Gating Results (Simulated / Mock)

| Metric | Measured Result |
| :--- | :--- |
| **Total Frames Evaluated** | `45` |
| **Motion-Gated Frames Skipped (`motion_skipped`)** | `34` |
| **Vision-Eligible Frames** | `11` |
| **Vision Calls Saved** | `75.56%` (`34 / 45`) |
| **Object Category Detection (Simulated Only)** | Precision: `1.0`, Recall: `1.0` (`TP=11, FP=0, FN=0`) |
| **Entity Matching Accuracy (Mock Embeddings)** | `1.0` (`11 / 11` observations correctly grouped) |
| **Deterministic Alert Evaluation** | Precision: `1.0`, Recall: `1.0` (`TP=6, FP=0, FN=0`) |

---

## 3. Measured Performance

### 3a. Local Pipeline, SQLite & API Latency (Simulated / Mock)

| Measurement | Observed Value |
| :--- | :--- |
| **45-Frame Scenario Processing Duration** | `5950.57 ms` |
| **SQLite Query Latency (`list_frames` + filtered `query_frames`)** | `31.86 ms` |
| **API Latency — `GET /api/health`** | `28.69 ms` |
| **API Latency — `GET /api/dashboard/summary`** | `41.13 ms` |
| **API Latency — `GET /api/frames`** | `30.69 ms` |
| **API Latency — `GET /api/alerts`** | `25.56 ms` |

### 3b. Live Azure OpenAI API Measurements (`scripts/test_azure_live.py`)

| Capability | Deployment | Latency | Provenance / Output | Test Input Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Vision** | `gpt-4.1-mini-1` | `3307.29 ms` | `state_source="visual_ai"`, `category="vehicle"`, `confidence=1.0` | Synthetic in-memory JPEG |
| **Embeddings** | `text-embedding-3-small` | `1447.28 ms` | `embedding_source="azure_embedding"`, `1536` dimensions | Sample vehicle text description |
| **AI Q&A** | `gpt-4.1-mini-1` | `2441.92 ms` | `answer_source="azure_llm"`, `4` evidence records | Simulated scenario (`scenario_2_midnight_loitering.json`) |

- **Token Usage & Real-World Drone Stream Accuracy:** Not measured in this benchmark; real-world drone video stream precision/recall remains unvalidated.
