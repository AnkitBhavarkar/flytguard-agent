"""FastAPI REST API and Mission Control static server for FlytGuard AI."""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import threading
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent_qa import answer_security_question, generate_scenario_summary
from app.alerts import (
    AlertConfig,
    acknowledge_alert,
    apply_battery_safety,
    get_alert_evidence,
    list_alerts_for_scenario,
    resolve_alert,
)
from app.db import (
    DEFAULT_DB_PATH,
    get_connection,
    get_entity,
    get_frame_by_id,
    get_dashboard_summary,
    get_latest_telemetry,
    init_db,
    list_all_baselines,
    list_all_entities,
    list_entity_observations,
    list_frames,
    list_scenarios_db,
    list_telemetry,
    query_frames,
    reset_demo_data,
    upsert_patrol_baseline,
)
from app.models import (
    AlertStatus,
    EntityCategory,
    FollowUpQuestionRequest,
    FollowUpQuestionResponse,
    ScenarioSummaryResponse,
    SeverityLevel,
    StateSource,
)
from app.pipeline import DEFAULT_THUMBNAILS_DIR, ingest_text_scenario


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_SCENARIOS_DIR = Path("data/scenarios")


class BaselineUpsertRequest(BaseModel):
    """Validated payload for creating or updating a patrol baseline."""

    zone: str = Field(..., min_length=1)
    day_of_week: str = Field(default="ALL", min_length=1)
    hour_start: int = Field(..., ge=0, le=23)
    hour_end: int = Field(..., ge=0, le=23)
    allowed_categories: list[EntityCategory] = Field(default_factory=list)
    max_dwell_sec: int = Field(default=0, ge=0)
    baseline_notes: str = ""


def _create_app(
    db_path: Path | str = DEFAULT_DB_PATH,
    scenarios_dir: Path | str = DEFAULT_SCENARIOS_DIR,
    thumbnails_dir: Path | str = DEFAULT_THUMBNAILS_DIR,
) -> FastAPI:
    """Create and configure the FlytGuard AI FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        init_db(application.state.db_path)
        Path(application.state.thumbnails_dir).mkdir(parents=True, exist_ok=True)
        yield

    application = FastAPI(
        title="FlytGuard AI — Drone Security Analyst",
        description="Unified Drone Cockpit Monolith REST API",
        version="1.0.0",
        lifespan=lifespan,
    )
    allowed_origins_raw = os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"
    )
    allowed_origins = [
        o.strip() for o in allowed_origins_raw.split(",") if o.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    application.state.db_path = Path(db_path)
    application.state.scenarios_dir = Path(scenarios_dir)
    application.state.thumbnails_dir = Path(thumbnails_dir)
    application.state.processing_lock = threading.Lock()
    application.state.active_scenarios = set()

    if STATIC_DIR.exists():
        application.mount(
            "/static", StaticFiles(directory=str(STATIC_DIR)), name="static"
        )

    def _db(request: Request) -> Path:
        return Path(request.app.state.db_path)

    def _thumbnail_url(thumb_path: Optional[str], thumbs_root: Path) -> Optional[str]:
        if not thumb_path:
            return None
        try:
            p = Path(thumb_path)
            if p.is_absolute():
                rel = p.resolve().relative_to(thumbs_root.resolve())
            else:
                # Normalize paths like data/thumbnails/<scen>/frame.jpg
                parts = p.parts
                if len(parts) >= 2 and parts[0] == "data" and parts[1] == "thumbnails":
                    rel = Path(*parts[2:])
                else:
                    rel = p
            return f"/thumbnails/{rel.as_posix()}"
        except Exception:
            return None

    def _serialize_frame(frame: Any, thumbs_root: Path) -> dict[str, Any]:
        data = frame.model_dump()
        data["thumbnail_url"] = _thumbnail_url(frame.thumbnail_path, thumbs_root)
        return data

    def _load_scenario_catalog(scen_dir: Path) -> dict[str, dict[str, Any]]:
        catalog: dict[str, dict[str, Any]] = {}
        if not scen_dir.exists():
            return catalog
        for path in sorted(scen_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                sid = payload["scenario_id"]
                catalog[sid] = {
                    "scenario_id": sid,
                    "name": payload.get("name", sid),
                    "description": payload.get("description", ""),
                    "frame_count_defined": len(payload.get("frames", [])),
                    "file_path": str(path),
                }
            except Exception:
                continue
        return catalog

    @application.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found.")
        return FileResponse(str(index_path))

    @application.get("/thumbnails/{file_path:path}", include_in_schema=False)
    def serve_thumbnail(file_path: str, request: Request) -> FileResponse:
        thumbs_root = Path(request.app.state.thumbnails_dir).resolve()
        candidate = (thumbs_root / file_path).resolve()
        try:
            candidate.relative_to(thumbs_root)
        except ValueError:
            raise HTTPException(status_code=403, detail="Invalid thumbnail path.")
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Thumbnail not found.")
        return FileResponse(str(candidate))

    @application.get("/api/health")
    def health_check(request: Request) -> dict[str, Any]:
        db_file = _db(request)
        init_db(db_file)
        conn = get_connection(db_file)
        try:
            conn.execute("SELECT 1").fetchone()
        finally:
            conn.close()
        return {
            "status": "healthy",
            "service": "FlytGuard AI",
            "database": "connected",
            "db_path": str(db_file),
        }

    @application.get("/api/dashboard/summary")
    def dashboard_summary(request: Request) -> dict[str, Any]:
        db_file = _db(request)
        counts = get_dashboard_summary(db_path=db_file)
        latest_tel = get_latest_telemetry(db_path=db_file)
        cfg = AlertConfig()
        if latest_tel is not None:
            rec, suppressed = apply_battery_safety(
                latest_tel.battery_pct, latest_tel.dock_state, cfg
            )
            telemetry_payload = latest_tel.model_dump()
            telemetry_payload["undock_suppressed"] = suppressed
            telemetry_payload["safety_recommendation"] = rec
            telemetry_payload["telemetry_source"] = "simulated"
        else:
            telemetry_payload = None
        return {
            "counts": counts,
            "latest_telemetry": telemetry_payload,
        }

    @application.get("/api/scenarios")
    def list_scenarios(request: Request) -> dict[str, Any]:
        db_file = _db(request)
        scen_dir = Path(request.app.state.scenarios_dir)
        catalog = _load_scenario_catalog(scen_dir)
        db_scenarios = {s["id"]: s for s in list_scenarios_db(db_path=db_file)}

        items: list[dict[str, Any]] = []
        for sid, meta in catalog.items():
            frames = list_frames(sid, db_path=db_file)
            alerts = list_alerts_for_scenario(sid, db_path=db_file)
            entities = list_all_entities(scenario_id=sid, db_path=db_file)
            items.append(
                {
                    "scenario_id": sid,
                    "name": meta["name"],
                    "description": meta["description"],
                    "frame_count_defined": meta["frame_count_defined"],
                    "processed": len(frames) > 0,
                    "frames_indexed": len(frames),
                    "entities_registered": len(entities),
                    "alerts_count": len(alerts),
                    "created_at": db_scenarios.get(sid, {}).get("created_at"),
                }
            )
        for sid, db_row in db_scenarios.items():
            if sid not in catalog:
                frames = list_frames(sid, db_path=db_file)
                alerts = list_alerts_for_scenario(sid, db_path=db_file)
                entities = list_all_entities(scenario_id=sid, db_path=db_file)
                items.append(
                    {
                        "scenario_id": sid,
                        "name": db_row["name"],
                        "description": db_row["description"],
                        "frame_count_defined": len(frames),
                        "processed": len(frames) > 0,
                        "frames_indexed": len(frames),
                        "entities_registered": len(entities),
                        "alerts_count": len(alerts),
                        "created_at": db_row.get("created_at"),
                    }
                )
        return {"scenarios": items}

    @application.post("/api/scenarios/{scenario_id}/process")
    def process_scenario(scenario_id: str, request: Request) -> dict[str, Any]:
        db_file = _db(request)
        scen_dir = Path(request.app.state.scenarios_dir)
        catalog = _load_scenario_catalog(scen_dir)
        if scenario_id not in catalog:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Scenario '{scenario_id}' not found.",
            )

        with request.app.state.processing_lock:
            if scenario_id in request.app.state.active_scenarios:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Scenario '{scenario_id}' is already being processed.",
                )
            request.app.state.active_scenarios.add(scenario_id)

        try:
            existing_frames = list_frames(scenario_id, db_path=db_file)
            if existing_frames:
                alerts = list_alerts_for_scenario(scenario_id, db_path=db_file)
                entities = list_all_entities(scenario_id=scenario_id, db_path=db_file)
                return {
                    "scenario_id": scenario_id,
                    "status": "already_processed",
                    "frames_indexed": len(existing_frames),
                    "entities_registered": len(entities),
                    "alerts_generated": len(alerts),
                }

            frames = ingest_text_scenario(
                scenario_path=catalog[scenario_id]["file_path"],
                db_path=db_file,
                enable_entity_memory=True,
                enable_alerts=True,
            )
            alerts = list_alerts_for_scenario(scenario_id, db_path=db_file)
            entities = list_all_entities(scenario_id=scenario_id, db_path=db_file)
            return {
                "scenario_id": scenario_id,
                "status": "processed",
                "frames_indexed": len(frames),
                "entities_registered": len(entities),
                "alerts_generated": len(alerts),
            }
        finally:
            with request.app.state.processing_lock:
                request.app.state.active_scenarios.discard(scenario_id)

    @application.get("/api/frames")
    def get_frames(
        request: Request,
        scenario_id: Optional[str] = None,
        zone: Optional[str] = None,
        category: Optional[EntityCategory] = None,
        entity_id: Optional[str] = None,
        start_ts: Optional[str] = None,
        end_ts: Optional[str] = None,
        state_source: Optional[StateSource] = None,
    ) -> dict[str, Any]:
        db_file = _db(request)
        thumbs_root = Path(request.app.state.thumbnails_dir)
        frames = query_frames(
            scenario_id=scenario_id,
            zone=zone,
            category=category,
            entity_id=entity_id,
            start_ts=start_ts,
            end_ts=end_ts,
            state_source=state_source,
            db_path=db_file,
        )
        return {
            "frames": [_serialize_frame(f, thumbs_root) for f in frames],
            "count": len(frames),
        }

    @application.get("/api/frames/{frame_id}")
    def get_frame_detail(frame_id: int, request: Request) -> dict[str, Any]:
        db_file = _db(request)
        thumbs_root = Path(request.app.state.thumbnails_dir)
        frame = get_frame_by_id(frame_id, db_path=db_file)
        if frame is None:
            raise HTTPException(status_code=404, detail="Frame not found.")

        tel_list = list_telemetry(frame.scenario_id, db_path=db_file)
        matched_tel = next(
            (t for t in tel_list if t.sim_timestamp == frame.sim_timestamp), None
        )
        return {
            "frame": _serialize_frame(frame, thumbs_root),
            "telemetry": matched_tel.model_dump() if matched_tel else None,
        }

    @application.get("/api/entities")
    def get_entities_list(
        request: Request,
        scenario_id: Optional[str] = None,
        category: Optional[EntityCategory] = None,
    ) -> dict[str, Any]:
        db_file = _db(request)
        entities = list_all_entities(
            scenario_id=scenario_id, category=category, db_path=db_file
        )
        payload = [
            e.model_dump(exclude={"embedding"}) for e in entities
        ]
        return {"entities": payload, "count": len(payload)}

    @application.get("/api/entities/{entity_id}")
    def get_entity_detail(entity_id: str, request: Request) -> dict[str, Any]:
        db_file = _db(request)
        entity = get_entity(entity_id, db_path=db_file)
        if entity is None:
            raise HTTPException(status_code=404, detail="Entity not found.")
        observations = list_entity_observations(
            entity.scenario_id, entity_id=entity_id, db_path=db_file
        )
        return {
            "entity": entity.model_dump(exclude={"embedding"}),
            "observations": observations,
        }

    @application.get("/api/alerts")
    def get_alerts_list(
        request: Request,
        scenario_id: Optional[str] = None,
        severity: Optional[SeverityLevel] = None,
        status_filter: Optional[AlertStatus] = Query(default=None, alias="status"),
    ) -> dict[str, Any]:
        db_file = _db(request)
        alerts = list_alerts_for_scenario(
            scenario_id=scenario_id, status=status_filter, db_path=db_file
        )
        if severity is not None:
            alerts = [a for a in alerts if a.severity == severity]
        return {
            "alerts": [a.model_dump() for a in alerts],
            "count": len(alerts),
        }

    @application.get("/api/alerts/{alert_id}/evidence")
    def alert_evidence(alert_id: str, request: Request) -> dict[str, Any]:
        db_file = _db(request)
        thumbs_root = Path(request.app.state.thumbnails_dir)
        res = get_alert_evidence(alert_id, db_path=db_file)
        if res is None:
            raise HTTPException(status_code=404, detail="Alert not found.")
        return {
            "alert": res["alert"].model_dump(),
            "evidence_frames": [
                _serialize_frame(f, thumbs_root) for f in res["evidence_frames"]
            ],
        }

    @application.post("/api/alerts/{alert_id}/acknowledge")
    def ack_alert(alert_id: str, request: Request) -> dict[str, Any]:
        db_file = _db(request)
        updated = acknowledge_alert(alert_id, db_path=db_file)
        if updated is None:
            raise HTTPException(status_code=404, detail="Alert not found.")
        return {"alert": updated.model_dump()}

    @application.post("/api/alerts/{alert_id}/resolve")
    def res_alert(alert_id: str, request: Request) -> dict[str, Any]:
        db_file = _db(request)
        updated = resolve_alert(alert_id, db_path=db_file)
        if updated is None:
            raise HTTPException(status_code=404, detail="Alert not found.")
        return {"alert": updated.model_dump()}

    @application.get("/api/baselines")
    def get_baselines(
        request: Request,
        zone: Optional[str] = None,
    ) -> dict[str, Any]:
        db_file = _db(request)
        baselines = list_all_baselines(zone=zone, db_path=db_file)
        return {"baselines": baselines, "count": len(baselines)}

    @application.post("/api/baselines", status_code=status.HTTP_201_CREATED)
    def create_or_update_baseline(
        payload: BaselineUpsertRequest, request: Request
    ) -> dict[str, Any]:
        db_file = _db(request)
        saved = upsert_patrol_baseline(
            zone=payload.zone.strip(),
            day_of_week=payload.day_of_week.strip(),
            hour_start=payload.hour_start,
            hour_end=payload.hour_end,
            allowed_categories=list(payload.allowed_categories),
            max_dwell_sec=payload.max_dwell_sec,
            baseline_notes=payload.baseline_notes.strip(),
            db_path=db_file,
        )
        return {"baseline": saved}

    @application.post("/api/qa/ask", response_model=FollowUpQuestionResponse)
    def ask_security_analyst(
        payload: FollowUpQuestionRequest, request: Request
    ) -> FollowUpQuestionResponse:
        db_file = _db(request)
        return answer_security_question(
            question=payload.question,
            scenario_id=payload.scenario_id,
            top_k=payload.top_k,
            db_path=db_file,
        )

    @application.get(
        "/api/scenarios/{scenario_id}/summary",
        response_model=ScenarioSummaryResponse,
    )
    def get_scenario_summary(
        scenario_id: str, request: Request
    ) -> ScenarioSummaryResponse:
        db_file = _db(request)
        summary = generate_scenario_summary(scenario_id, db_path=db_file)
        if summary is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Scenario '{scenario_id}' has not been processed or does not exist.",
            )
        return summary

    @application.post("/api/demo/reset")
    def reset_demo(request: Request) -> dict[str, Any]:
        with request.app.state.processing_lock:
            if request.app.state.active_scenarios:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Cannot reset demo data while a scenario is actively processing.",
                )
        cleared = reset_demo_data(db_path=_db(request))
        return {
            "status": "ok",
            "message": "Demo data reset successfully.",
            "cleared": cleared,
        }

    return application


app = _create_app()
