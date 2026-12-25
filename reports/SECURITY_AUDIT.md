# FlytGuard AI — Security Audit

**Scope:** `app/`, `tests/`, `scripts/`, `Dockerfile`, `.dockerignore`, `.gitignore`, `.env.example`

---

## 1. Security Controls Verified

| Control | Status | Implementation Details |
| :--- | :--- | :--- |
| **API Key Handling** | Pass | Azure keys are read strictly from environment variables (`os.getenv`), never hardcoded, and never returned to the frontend. |
| **`.env` Exclusion from Git & Docker** | Pass | `.env` and `.env.*` (except `.env.example`) are excluded in both `.gitignore` and `.dockerignore`. |
| **Path Traversal Protection** | Pass | `/thumbnails/{file_path:path}` in `app/main.py` resolves paths and enforces `candidate.relative_to(thumbs_root)`, returning `403` on traversal attempts. |
| **Input Validation** | Pass | All API payloads and query parameters use Pydantic models (`BaselineUpsertRequest`, `FollowUpQuestionRequest`) and typed FastAPI `Literal` enums. |
| **SQL Parameterization** | Pass | All `sqlite3` queries in `app/db.py` use parameterized `?` placeholders; foreign keys (`PRAGMA foreign_keys = ON`) are enforced. |
| **Unsafe HTML Rendering** | Pass | `app/static/app.js` uses safe DOM APIs (`document.createElement`, `textContent`, `createTextNode`) with zero `innerHTML` injection of API data. |
| **CORS Configuration** | Hardened | Added `CORSMiddleware` in `app/main.py` restricted to `ALLOWED_ORIGINS` (default `http://localhost:8000,http://127.0.0.1:8000`), `GET`/`POST` only, no wildcard credentials. |
| **Secret-Free Logging** | Pass | Vision, Embedding, and Q&A loggers log deployment names, zones, and exception class names only—never `api_key` or base64 image payloads. |
| **Public Endpoint Exposure** | Advisory | All endpoints are read/advisory or scenario-processing; no autonomous drone flight or hardware control endpoints exist. |

---

## 2. Regression Tests Added

`tests/test_security_reliability.py` verifies:
- `test_cors_allows_configured_origin_and_blocks_unknown`
- `test_concurrent_api_requests_succeed_without_db_lock`
- `test_logs_never_expose_api_key`
