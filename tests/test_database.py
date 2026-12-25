"""Unit tests for SQLite database schema, constraints, and Pydantic models."""

import sqlite3
from pathlib import Path

from pydantic import ValidationError
import pytest

from app.db import (
    get_connection,
    get_entity,
    get_frame,
    get_scenario,
    init_db,
    insert_alert,
    insert_entity,
    insert_event_log,
    insert_frame,
    insert_patrol_baseline,
    insert_scenario,
    insert_telemetry,
    list_alerts,
    list_frames,
    list_telemetry,
)
from app.models import (
    DetectedEntity,
    DroneTelemetry,
    EntityRecord,
    FollowUpQuestionRequest,
    FrameRecord,
    SecurityAlert,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Provide an isolated temporary SQLite database path per test."""
    db_file = tmp_path / "test_flytguard.db"
    init_db(db_file)
    return db_file


def test_database_initializes_and_all_seven_tables_exist(temp_db: Path) -> None:
    """Verify database initializes and creates all seven required tables."""
    expected_tables = {
        "scenarios",
        "frames",
        "entities",
        "telemetry",
        "events_log",
        "alerts",
        "patrol_baseline",
    }
    conn = get_connection(temp_db)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        actual_tables = {row["name"] for row in rows}
    finally:
        conn.close()

    assert expected_tables.issubset(actual_tables)


def test_scenario_insert_and_retrieve(temp_db: Path) -> None:
    """Verify scenario insertion and retrieval."""
    inserted = insert_scenario(
        scenario_id="scen-1",
        name="Repeat Vehicle Tracking",
        description="Blue Ford F150 at Garage at 09:15 and 14:30",
        db_path=temp_db,
    )
    fetched = get_scenario("scen-1", db_path=temp_db)
    assert fetched is not None
    assert fetched["id"] == inserted["id"]
    assert fetched["name"] == "Repeat Vehicle Tracking"
    assert fetched["description"] == "Blue Ford F150 at Garage at 09:15 and 14:30"


def test_frame_store_retrieve_and_json_roundtrip(temp_db: Path) -> None:
    """Verify frame storage, retrieval, and JSON serialization/deserialization."""
    insert_scenario("scen-1", "Test Scenario", db_path=temp_db)
    detected = DetectedEntity(
        category="vehicle",
        canonical_description="blue Ford F150 pickup truck",
        color="blue",
        object_type="Ford F150",
        confidence=0.94,
        identity_source="visual_ai",
    )
    embedding = [0.12, -0.45, 0.88]
    frame = FrameRecord(
        scenario_id="scen-1",
        frame_index=0,
        sim_timestamp="09:15:00",
        zone="Garage",
        altitude_m=15.0,
        gimbal_yaw=90.0,
        battery_pct=82,
        dock_state="airborne",
        motion_score=0.42,
        vlm_called=True,
        state_source="visual_ai",
        raw_description="A blue Ford F150 parked near the garage bay.",
        objects=[detected],
        thumbnail_path="data/scenarios/scen-1/frame_0.jpg",
        embedding=embedding,
    )

    saved = insert_frame(frame, db_path=temp_db)
    assert saved.id is not None

    loaded = get_frame("scen-1", 0, db_path=temp_db)
    assert loaded is not None
    assert loaded.vlm_called is True
    assert loaded.state_source == "visual_ai"
    assert len(loaded.objects) == 1
    assert loaded.objects[0].canonical_description == "blue Ford F150 pickup truck"
    assert loaded.objects[0].confidence == pytest.approx(0.94)
    assert loaded.embedding == pytest.approx(embedding)
    assert len(list_frames("scen-1", db_path=temp_db)) == 1


def test_duplicate_frame_insertion_rejected(temp_db: Path) -> None:
    """Verify duplicate (scenario_id, frame_index) raises IntegrityError."""
    insert_scenario("scen-1", "Test Scenario", db_path=temp_db)
    frame = FrameRecord(
        scenario_id="scen-1",
        frame_index=5,
        sim_timestamp="09:15:05",
        zone="Garage",
        altitude_m=12.0,
        gimbal_yaw=0.0,
        battery_pct=80,
        dock_state="airborne",
        motion_score=0.0,
        vlm_called=False,
        state_source="motion_skipped",
    )
    insert_frame(frame, db_path=temp_db)

    with pytest.raises(sqlite3.IntegrityError):
        insert_frame(frame, db_path=temp_db)


def test_entity_store_and_retrieve(temp_db: Path) -> None:
    """Verify entity persistence and JSON zones_visited roundtrip."""
    insert_scenario("scen-1", "Test Scenario", db_path=temp_db)
    entity = EntityRecord(
        entity_id="ENT-VEH-001",
        scenario_id="scen-1",
        category="vehicle",
        canonical_description="blue Ford F150",
        color="blue",
        object_type="Ford F150",
        first_seen_ts="09:15:00",
        last_seen_ts="14:30:00",
        visit_count=2,
        zones_visited=["Garage", "Main Gate"],
        confidence=0.91,
        identity_source="registry_match",
    )
    saved = insert_entity(entity, db_path=temp_db)
    assert saved.id is not None

    loaded = get_entity("ENT-VEH-001", db_path=temp_db)
    assert loaded is not None
    assert loaded.visit_count == 2
    assert loaded.zones_visited == ["Garage", "Main Gate"]
    assert loaded.identity_source == "registry_match"


def test_alerts_and_telemetry_persist(temp_db: Path) -> None:
    """Verify alerts, telemetry, event logs, and patrol_baseline persist."""
    insert_scenario("scen-2", "Midnight Intrusion", db_path=temp_db)
    frame = insert_frame(
        FrameRecord(
            scenario_id="scen-2",
            frame_index=1,
            sim_timestamp="00:01:00",
            zone="Main Gate",
            altitude_m=0.0,
            gimbal_yaw=180.0,
            battery_pct=18,
            dock_state="docked",
            motion_score=0.75,
            vlm_called=True,
            state_source="visual_ai",
        ),
        db_path=temp_db,
    )

    telemetry = insert_telemetry(
        DroneTelemetry(
            scenario_id="scen-2",
            sim_timestamp="00:01:00",
            latitude=18.5204,
            longitude=73.8567,
            altitude_m=0.0,
            gimbal_yaw=180.0,
            battery_pct=18,
            dock_state="docked",
            zone="Main Gate",
        ),
        db_path=temp_db,
    )
    assert telemetry.id is not None

    alert = insert_alert(
        SecurityAlert(
            scenario_id="scen-2",
            frame_id=frame.id,
            sim_timestamp="00:01:00",
            zone="Main Gate",
            severity="CRITICAL",
            rule_triggered="R-MIDNIGHT-INTRUSION",
            alert_message="Person detected at Main Gate at 00:01.",
            drone_recommendation="Undock suppressed due to low battery (18%).",
            undock_suppressed=True,
        ),
        db_path=temp_db,
    )
    assert alert.id is not None

    event = insert_event_log(
        scenario_id="scen-2",
        frame_id=frame.id,
        sim_timestamp="00:01:00",
        zone="Main Gate",
        category="person",
        log_message="Person detected at Main Gate.",
        db_path=temp_db,
    )
    assert event["id"] is not None

    baseline = insert_patrol_baseline(
        zone="Generator Yard",
        day_of_week="ALL",
        hour_start=0,
        hour_end=23,
        allowed_categories=[],
        max_dwell_sec=0,
        baseline_notes="Zero unauthorized activity expected.",
        db_path=temp_db,
    )
    assert baseline["id"] is not None

    assert len(list_telemetry("scen-2", db_path=temp_db)) == 1
    alerts = list_alerts("scen-2", db_path=temp_db)
    assert len(alerts) == 1
    assert alerts[0].severity == "CRITICAL"
    assert alerts[0].undock_suppressed is True


def test_foreign_key_constraints_enforced(temp_db: Path) -> None:
    """Verify foreign key constraints reject orphan frames, telemetry, and alerts."""
    with pytest.raises(sqlite3.IntegrityError):
        insert_frame(
            FrameRecord(
                scenario_id="missing-scenario",
                frame_index=0,
                sim_timestamp="09:00:00",
                zone="Garage",
                altitude_m=10.0,
                gimbal_yaw=0.0,
                battery_pct=90,
                dock_state="airborne",
                state_source="motion_skipped",
            ),
            db_path=temp_db,
        )

    with pytest.raises(sqlite3.IntegrityError):
        insert_telemetry(
            DroneTelemetry(
                scenario_id="missing-scenario",
                sim_timestamp="09:00:00",
                latitude=0.0,
                longitude=0.0,
                altitude_m=10.0,
                gimbal_yaw=0.0,
                battery_pct=90,
                dock_state="airborne",
                zone="Garage",
            ),
            db_path=temp_db,
        )

    with pytest.raises(sqlite3.IntegrityError):
        insert_alert(
            SecurityAlert(
                scenario_id="missing-scenario",
                sim_timestamp="09:00:00",
                zone="Garage",
                severity="HIGH",
                rule_triggered="R-TEST",
                alert_message="Test",
                drone_recommendation="Hold",
            ),
            db_path=temp_db,
        )


def test_pydantic_validation_rules() -> None:
    """Verify Pydantic validation on battery, altitude, confidence, and enums."""
    with pytest.raises(ValidationError):
        DroneTelemetry(
            scenario_id="s1",
            sim_timestamp="09:00:00",
            latitude=0.0,
            longitude=0.0,
            altitude_m=-1.0,
            gimbal_yaw=0.0,
            battery_pct=50,
            dock_state="docked",
            zone="Garage",
        )

    with pytest.raises(ValidationError):
        DroneTelemetry(
            scenario_id="s1",
            sim_timestamp="09:00:00",
            latitude=0.0,
            longitude=0.0,
            altitude_m=10.0,
            gimbal_yaw=0.0,
            battery_pct=105,
            dock_state="docked",
            zone="Garage",
        )

    with pytest.raises(ValidationError):
        DetectedEntity(
            category="vehicle",
            canonical_description="blue truck",
            confidence=1.2,
        )

    with pytest.raises(ValidationError):
        DetectedEntity(
            category="spaceship",  # type: ignore[arg-type]
            canonical_description="invalid category",
            confidence=0.8,
        )

    with pytest.raises(ValidationError):
        SecurityAlert(
            scenario_id="s1",
            sim_timestamp="00:01:00",
            zone="Main Gate",
            severity="EXTREME",  # type: ignore[arg-type]
            rule_triggered="R1",
            alert_message="msg",
            drone_recommendation="rec",
        )

    with pytest.raises(ValidationError):
        FollowUpQuestionRequest(scenario_id="s1", question="   ")
