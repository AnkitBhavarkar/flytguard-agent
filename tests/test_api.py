"""Integration tests for the FastAPI REST API and Mission Control static assets."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.main import _create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a FastAPI TestClient backed by an isolated temporary SQLite DB."""
    monkeypatch.setenv("FLYTGUARD_EMBEDDING_MOCK", "true")
    monkeypatch.setenv("FLYTGUARD_VISION_MOCK", "true")
    db_file = tmp_path / "api_test.db"
    thumbs_dir = tmp_path / "thumbnails"
    application = _create_app(
        db_path=db_file,
        scenarios_dir=Path("data/scenarios"),
        thumbnails_dir=thumbs_dir,
    )
    with TestClient(application) as tc:
        yield tc


def test_health_and_empty_dashboard_state(client: TestClient) -> None:
    """Verify health check and clean empty-state responses before processing."""
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["database"] == "connected"

    summary = client.get("/api/dashboard/summary")
    assert summary.status_code == 200
    assert summary.json()["counts"] == {
        "total_frames": 0,
        "total_entities": 0,
        "open_alerts": 0,
        "critical_alerts": 0,
        "processed_scenarios": 0,
    }
    assert summary.json()["latest_telemetry"] is None

    assert client.get("/api/frames").json()["count"] == 0
    assert client.get("/api/entities").json()["count"] == 0
    assert client.get("/api/alerts").json()["count"] == 0
    assert client.get("/api/baselines").json()["count"] == 0


def test_dashboard_root_and_static_assets_and_thumbnail_security(
    client: TestClient,
) -> None:
    """Verify root HTML, static JS/CSS, and thumbnail path traversal protection."""
    root = client.get("/")
    assert root.status_code == 200
    assert "FlytGuard AI — Drone Security Analyst" in root.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200

    js = client.get("/static/app.js")
    assert js.status_code == 200

    traversal = client.get("/thumbnails/..%2F..%2Fapp%2Fdb.py")
    assert traversal.status_code in (403, 404)


def test_scenarios_and_full_processing_workflow(client: TestClient) -> None:
    """Verify scenario listing, processing, frames, entities, alerts, and lifecycle."""
    scen_res = client.get("/api/scenarios")
    assert scen_res.status_code == 200
    ids = {s["scenario_id"] for s in scen_res.json()["scenarios"]}
    assert {
        "scenario_1_repeat_vehicle",
        "scenario_2_midnight_loitering",
        "scenario_3_baseline_anomaly",
    }.issubset(ids)

    # Process Scenario 1 (Repeat Vehicle)
    p1 = client.post("/api/scenarios/scenario_1_repeat_vehicle/process")
    assert p1.status_code == 200
    assert p1.json()["status"] == "processed"
    assert p1.json()["frames_indexed"] == 3
    assert p1.json()["entities_registered"] == 1

    # Re-processing returns already_processed without duplicating
    p1_again = client.post("/api/scenarios/scenario_1_repeat_vehicle/process")
    assert p1_again.status_code == 200
    assert p1_again.json()["status"] == "already_processed"

    # Process Scenario 2 (Midnight Intrusion)
    p2 = client.post("/api/scenarios/scenario_2_midnight_loitering/process")
    assert p2.status_code == 200
    assert p2.json()["alerts_generated"] == 1

    # Frame listing and filtering
    all_frames = client.get("/api/frames").json()
    assert all_frames["count"] == 5

    garage_frames = client.get("/api/frames?zone=Garage").json()
    assert garage_frames["count"] == 3

    skipped_frames = client.get("/api/frames?state_source=motion_skipped").json()
    assert skipped_frames["count"] == 2

    vehicle_frames = client.get("/api/frames?category=vehicle").json()
    assert vehicle_frames["count"] == 3  # includes carried-forward static Garage frame

    first_frame_id = all_frames["frames"][0]["id"]
    frame_detail = client.get(f"/api/frames/{first_frame_id}")
    assert frame_detail.status_code == 200
    assert frame_detail.json()["telemetry"] is not None

    # Entity listing and detail
    entities = client.get("/api/entities?category=vehicle").json()
    assert entities["count"] == 1
    veh_id = entities["entities"][0]["entity_id"]
    ent_detail = client.get(f"/api/entities/{veh_id}")
    assert ent_detail.status_code == 200
    assert ent_detail.json()["entity"]["visit_count"] == 2
    assert len(ent_detail.json()["observations"]) == 2

    # Alert listing, filtering, evidence, acknowledge, resolve
    alerts = client.get("/api/alerts?severity=CRITICAL&status=OPEN").json()
    assert alerts["count"] == 1
    alert_id = alerts["alerts"][0]["alert_id"]

    ev = client.get(f"/api/alerts/{alert_id}/evidence")
    assert ev.status_code == 200
    assert len(ev.json()["evidence_frames"]) == 1

    ack = client.post(f"/api/alerts/{alert_id}/acknowledge")
    assert ack.status_code == 200
    assert ack.json()["alert"]["status"] == "ACKNOWLEDGED"

    res = client.post(f"/api/alerts/{alert_id}/resolve")
    assert res.status_code == 200
    assert res.json()["alert"]["status"] == "RESOLVED"


def test_baselines_and_invalid_inputs(client: TestClient) -> None:
    """Verify baseline creation/listing, Scenario 3 anomaly, and 404/422 handling."""
    bl = client.post(
        "/api/baselines",
        json={
            "zone": "Generator Yard",
            "day_of_week": "ALL",
            "hour_start": 0,
            "hour_end": 23,
            "allowed_categories": [],
            "max_dwell_sec": 0,
            "baseline_notes": "Zero unauthorized activity expected.",
        },
    )
    assert bl.status_code == 201
    assert bl.json()["baseline"]["zone"] == "Generator Yard"

    bl_list = client.get("/api/baselines?zone=Generator%20Yard").json()
    assert bl_list["count"] == 1

    p3 = client.post("/api/scenarios/scenario_3_baseline_anomaly/process")
    assert p3.status_code == 200
    assert p3.json()["alerts_generated"] == 1

    # Invalid baseline hour
    bad_bl = client.post(
        "/api/baselines",
        json={
            "zone": "Garage",
            "hour_start": 25,
            "hour_end": 23,
        },
    )
    assert bad_bl.status_code == 422

    # Missing IDs -> 404
    assert client.post("/api/scenarios/does_not_exist/process").status_code == 404
    assert client.get("/api/frames/999999").status_code == 404
    assert client.get("/api/entities/ENT-MISSING").status_code == 404
    assert client.get("/api/alerts/ALT-MISSING/evidence").status_code == 404
    assert client.post("/api/alerts/ALT-MISSING/acknowledge").status_code == 404
    assert client.post("/api/alerts/ALT-MISSING/resolve").status_code == 404


def test_demo_reset_clears_runtime_data_and_preserves_schema(
    client: TestClient,
) -> None:
    """Verify POST /api/demo/reset clears runtime tables without dropping schema."""
    client.post(
        "/api/baselines",
        json={
            "zone": "Generator Yard",
            "day_of_week": "ALL",
            "hour_start": 0,
            "hour_end": 23,
            "allowed_categories": [],
            "max_dwell_sec": 0,
        },
    )
    client.post("/api/scenarios/scenario_2_midnight_loitering/process")
    assert client.get("/api/dashboard/summary").json()["counts"]["total_frames"] == 2

    reset_res = client.post("/api/demo/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["status"] == "ok"

    counts = client.get("/api/dashboard/summary").json()["counts"]
    assert counts == {
        "total_frames": 0,
        "total_entities": 0,
        "open_alerts": 0,
        "critical_alerts": 0,
        "processed_scenarios": 0,
    }
    assert client.get("/api/baselines").json()["count"] == 0

    # Verify scenarios can be re-processed cleanly after reset
    reproc = client.post("/api/scenarios/scenario_2_midnight_loitering/process")
    assert reproc.status_code == 200
    assert reproc.json()["status"] == "processed"
    assert reproc.json()["frames_indexed"] == 2
