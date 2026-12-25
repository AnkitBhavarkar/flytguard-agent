# FlytGuard AI — Feature Specification

**Project:** FlytGuard AI (Agentic AI Drone Security Analyst)  
**Architecture:** Unified Drone Cockpit Monolith (Option A)  
**Target:** FlytBase Agentic AI Engineer Hiring Assignment  

---

## 1. Product Overview & Problem Statement

### Product Overview
**FlytGuard AI** is an agentic AI drone security analyst designed as a unified Mission Control cockpit. It ingests drone patrol video feeds and simulated drone telemetry, indexes every extracted video frame, applies motion-gated vision analysis via Azure OpenAI (`gpt-4o-mini`), maintains cross-frame entity memory, evaluates deterministic security rules, and enables natural-language investigative Q&A over patrol history.

### Problem Statement
Autonomous security drones generate continuous streams of video and telemetry across large properties (warehouses, perimeters, gates, utility yards). Human security operators face three acute challenges:
1. **Alert Fatigue & Missed Context:** Raw motion sensors trigger excessive false positives while failing to connect repeat appearances (e.g., the same vehicle returning hours later).
2. **High Vision API Costs:** Running multimodal LLM vision on every video frame is prohibitively expensive and slow, yet skipping frames entirely breaks auditability.
3. **Unsafe or Unreliable AI Decisions:** Purely generative AI systems can hallucinate detections, misclassify routine daytime activity as intrusions, or recommend unsafe drone actions (such as undocking during critically low battery).

FlytGuard AI solves these problems by combining **complete frame-by-frame indexing**, **motion-gated AI perception**, **stateful entity memory**, **deterministic Python security rules**, and **telemetry-aware safety guardrails**.

---

## 2. Value Proposition for Property Owners

- **24/7 Autonomous Situational Awareness:** Continuous perimeter and asset monitoring across zones (Main Gate, Garage, Generator Yard) without requiring constant human video scrubbing.
- **Cross-Time Entity Continuity:** Recognizes repeat visitors and vehicles across separate patrol windows (e.g., identifying a returning vehicle hours later) rather than treating every sighting as an isolated event.
- **Predictable, Auditable Security Decisions:** All severity classifications and alert triggers are governed by deterministic Python rules—never opaque LLM guesses—ensuring consistent compliance with site security policies.
- **Hardware-Safe Operations:** Drone telemetry (battery percentage, dock status, GPS/zone) is enforced directly in rule evaluation so the system never recommends unsafe undocking or dispatch when battery reserves are low.
- **Cost-Efficient Vision Pipeline:** Motion gating avoids redundant LLM calls on static frames while still indexing every frame in SQLite for full auditability.
- **Natural-Language Investigation:** Security personnel can ask follow-up questions (*"When was the blue Ford F150 first seen?"*, *"Why was the midnight alert marked critical?"*) and receive grounded answers backed by indexed frames and embeddings.

---

## 3. Core Functional Requirements

### FR-1: Frame-by-Frame Indexing, Motion-Gated Vision & Entity Memory
- **Complete Frame Indexing:** Extract video frames at a configured sampling interval and persist a record for **every extracted frame** in SQLite—including static frames where motion gating skips AI vision.
- **Motion Gating:** Use OpenCV frame differencing to detect significant pixel/region motion. Only motion-positive frames (or keyframe/initial frames) are dispatched to Azure OpenAI `gpt-4o-mini` Vision.
- **Honest Provenance:** Frames skipped by motion gating must be explicitly marked as `motion_skipped` (never claimed as independently analyzed by AI). All detections must clearly distinguish between `visual_ai` (actual visual detections from video frames) and `simulated` (synthetic scenario/telemetry injections).
- **Cross-Frame Entity Memory:** Maintain a stateful entity registry that matches newly observed entities (e.g., vehicles, persons) against previously seen entities using structured attributes and `text-embedding-3-small` semantic embeddings via NumPy cosine similarity.

### FR-2: Deterministic Security Rule & Alert Engine
- **Rule-Based Evaluation:** Evaluate every analyzed event against deterministic Python security rules covering:
  - **Time-of-Day & Zone Policies** (e.g., restricted midnight access at Main Gate).
  - **Activity Baseline Deviations** (e.g., unexpected presence in restricted or low-activity zones such as Generator Yard).
  - **Repeat Entity Tracking** (e.g., flagging recurring vehicles across multiple time windows).
- **Telemetry-Aware Safety Guardrails:** Integrate simulated drone telemetry (battery level, dock state, current zone, altitude) into response recommendations. When drone battery is below the safe operational threshold, the engine **must suppress unsafe undocking/launch recommendations** and instead recommend safe alternatives (e.g., remote camera/gate lock check, charging wait, or human guard dispatch).
- **Contextual AI Reasoning:** Use `gpt-4o-mini` to enrich deterministic alerts with human-readable summaries and contextual recommendations, strictly bounded by the deterministic rule outcome and telemetry constraints.

### FR-3: Mission Control Cockpit & Agentic Follow-Up Q&A
- **Single-Page Mission Control Dashboard:** Provide a unified web interface (HTML, Tailwind CSS, JavaScript) displaying:
  - Scenario selector and patrol execution controls.
  - Drone telemetry status panel (battery, dock status, active zone).
  - Frame timeline and entity registry view (showing analyzed vs. motion-skipped frames and provenance).
  - Prioritized security alerts feed with severity, rule rationale, and safety-checked recommendations.
- **Agentic Follow-Up Q&A:** Allow operators to ask natural-language questions about patrol events, entities, timelines, and alerts. The Q&A agent embeds the query with `text-embedding-3-small`, retrieves relevant frame/event records using NumPy cosine similarity, queries structured SQLite entity/alert tables, and synthesizes a grounded answer with `gpt-4o-mini`.

---

## 4. Non-Functional Requirements

| Category | Requirement |
| :--- | :--- |
| **Auditability & Provenance** | Every extracted frame is indexed. Skipped frames are explicitly labeled as motion-gated; simulated detections are strictly separated from actual visual detections. |
| **Determinism & Safety** | Security alert severity and safety-critical drone recommendations (e.g., suppressing undock on low battery) are enforced by deterministic Python logic, not LLM output. |
| **Cost & Latency Efficiency** | Motion gating minimizes redundant Azure OpenAI Vision API calls on static frames while maintaining sub-second local SQLite/NumPy lookups. |
| **Persistence & Reliability** | All frames, telemetry snapshots, entities, alerts, and embeddings persist in SQLite across restarts. |
| **Deployability** | Packaged as a single-container FastAPI monolith using Docker, ready for deployment on Azure Container Apps. |
| **Testability** | Core rule evaluation, entity matching, motion gating, and API endpoints are unit- and integration-tested with `pytest`. |

---

## 5. Primary User Workflows

### Workflow 1: Scenario Ingestion & Automated Patrol Analysis
1. Operator opens the Mission Control dashboard and selects a patrol scenario (e.g., *Repeat Vehicle Tracking*, *Midnight Security Intrusion*, or *Patrol Baseline Anomaly*).
2. Backend ingests the scenario's video feed and simulated drone telemetry stream.
3. OpenCV extracts frames and runs motion gating; every frame is indexed in SQLite.
4. Motion-positive frames are analyzed by `gpt-4o-mini` Vision; detections are embedded via `text-embedding-3-small` and matched against the stateful entity registry.
5. The deterministic alert engine evaluates rules and telemetry, storing any generated alerts.
6. Dashboard updates with the frame index, entity timeline, telemetry state, and alerts.

### Workflow 2: Alert Triage & Safety-Aware Response Review
1. Operator inspects a newly generated alert (e.g., `CRITICAL` intrusion at Main Gate at `00:01`).
2. Operator reviews the deterministic rule that triggered the alert, the provenance tag (`visual_ai` vs. `simulated`), and the linked frame evidence.
3. If the drone's battery is low, the operator sees that undocking is explicitly suppressed with a clear safety explanation and alternative action.

### Workflow 3: Conversational Investigation (Agentic Q&A)
1. Operator enters a follow-up question in the Mission Control Q&A panel (e.g., *"Has the blue Ford F150 been here earlier today?"* or *"What happened in the Generator Yard at 11:15?"*).
2. The Q&A module performs hybrid retrieval: NumPy cosine similarity over stored frame/event embeddings plus structured SQLite queries on the entity registry and alerts.
3. `gpt-4o-mini` generates a concise, citation-backed response referencing exact timestamps, zones, entity IDs, and frame indices.

---

## 6. Demonstration Scenarios

### Scenario 1: Repeat Vehicle Tracking
- **Description:** A **blue Ford F150** appears at the **Garage** at **09:15** and returns at **14:30**.
- **Expected System Behavior:**
  - At `09:15`, vision analysis detects a blue Ford F150 at the Garage and creates a canonical entity record (e.g., `ENT-VEH-001`) with its description and embedding.
  - At `14:30`, the vehicle reappears. Cross-frame entity memory matches the `14:30` sighting to `ENT-VEH-001` rather than creating a duplicate entity.
  - The system logs a repeat-visit event, links both timestamps (`09:15` and `14:30`), and allows the operator to query the vehicle's full visit history via Q&A.

### Scenario 2: Midnight Security Intrusion
- **Description:** A **person** is detected at the **Main Gate** at **00:01**.
- **Expected System Behavior:**
  - Vision analysis (or explicitly tagged scenario input) identifies a person at Main Gate at `00:01`.
  - The deterministic Python alert engine evaluates the after-hours perimeter rule (`00:00–05:00` at `Main Gate`) and generates a **`CRITICAL`** security alert.
  - If drone telemetry reports low battery, any undocking/launch recommendation is suppressed and replaced with a safe containment/dispatch recommendation.

### Scenario 3: Patrol Baseline Anomaly
- **Description:** An unexpected **vehicle or person** appears in the **Generator Yard** at **11:15**, violating the expected activity baseline.
- **Expected System Behavior:**
  - The Generator Yard baseline expects zero unauthorized personnel or vehicle activity during standard autonomous patrol windows.
  - Detection of an unexpected person or vehicle at `11:15` triggers a deterministic **baseline anomaly alert** (`HIGH` / `WARNING` per zone policy).
  - AI contextual reasoning explains why the sighting deviates from the Generator Yard baseline and suggests verification steps aligned with current drone telemetry.
