# FlytGuard AI — Live Azure OpenAI & Cloud Verification

**Script:** `scripts/test_azure_live.py`
**Azure OpenAI Endpoint:** `https://ankitbhavarkar001-3994-resource.openai.azure.com/`
**API Version:** `2024-08-01-preview`
**Mock Flags:** `FLYTGUARD_VISION_MOCK=false`, `FLYTGUARD_EMBEDDING_MOCK=false`, `FLYTGUARD_QA_MOCK=false`

---

## 1. Live Azure OpenAI API Verification Results

All three Azure OpenAI integrations were verified against live deployed models with secrets read strictly from `.env` (never printed or hardcoded):

| Capability | Deployment | Measured Latency | Provenance / Result | Input Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Vision** | `gpt-4.1-mini-1` | `3307.29 ms` | `state_source="visual_ai"`, `category="vehicle"`, `confidence=1.0` | Synthetic in-memory JPEG |
| **Embeddings** | `text-embedding-3-small` | `1447.28 ms` | `embedding_source="azure_embedding"`, `1536` dimensions | Sample text (`"blue Ford F150 pickup truck"`) |
| **AI Q&A** | `gpt-4.1-mini-1` | `2441.92 ms` | `answer_source="azure_llm"`, `4` evidence records | Simulated scenario (`scenario_2_midnight_loitering.json`) in temp SQLite DB |

### Input Scope & Provenance Clarifications
- **Vision:** Verified using a synthetic in-memory JPEG image—not a real-world drone video stream.
- **Embeddings:** Verified using a sample vehicle description string—not production multi-camera traffic.
- **AI Q&A:** Verified in an isolated temporary SQLite database (`scenario_2_midnight_loitering.json`, prepared with mock embeddings for test evidence) and explicitly required `answer_source == "azure_llm"` so deterministic fallback or mock mode could not count as a pass.

---

## 2. Azure Container Apps Live Deployment Verification

- **Resource Group:** `azure-ai-resource-group` (`eastus`)
- **Container Registry:** `flytguardacr3994.azurecr.io/flytguard-ai:v1`
- **Container Apps Environment:** `flytguard-env`
- **Container App:** `flytguard-ai` (port `8000`, external ingress, `AZURE_OPENAI_API_KEY` stored as `secretref:azure-openai-api-key`)
- **Public HTTPS URL:** `https://flytguard-ai.wittybay-710ddffc.eastus.azurecontainerapps.io/`
- **Verified Endpoints:**
  - `GET /api/health` → `200 OK` (`{"status":"healthy","service":"FlytGuard AI","database":"connected","db_path":"data/flytguard.db"}`)
  - `GET /` → `200 OK`
- **CI/CD Pipeline:** `.github/workflows/deploy.yml` configured for automated build, ACR push, and Container App update on push to `main`.
