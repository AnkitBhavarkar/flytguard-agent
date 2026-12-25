"""Unit and integration tests for the deterministic security alert engine."""

from pathlib import Path

import pytest

from app.alerts import (
    AlertConfig,
    acknowledge_alert,
    apply_battery_safety,
    evaluate_frame_alerts,
    evaluate_scenario_alerts,
    get_alert_evidence,
    list_alerts_for_scenario,
    resolve_alert,
)
from app.db import (
    init_db,
    insert_entity_observation,
    insert_frame,
    insert_patrol_baseline,
    insert_scenario,
)
from app.entity_memory import match_or_register_entity
from app.models import DetectedEntity, DroneTelemetry, FrameRecord
from app.pipeline import ingest_text_scenario


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Provide an isolated temporary SQLite database."""
    db_file = tmp_path / "alerts_test.db"
    init_db(db_file)
    return db_file


def test_repeat_vehicle_scenario_1_produces_zero_alerts(temp_db: Path) -> None:
    """Verify Scenario 1 (09:15 and 14:30 repeat visit) produces zero alerts."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_1_repeat_vehicle.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )
    alerts = list_alerts_for_scenario("scenario_1_repeat_vehicle", db_path=temp_db)
    assert alerts == []


def test_midnight_intrusion_scenario_2(temp_db: Path) -> None:
    """Verify Main Gate 00:01 person triggers CRITICAL alert and not loitering."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_2_midnight_loitering.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )
    alerts = list_alerts_for_scenario("scenario_2_midnight_loitering", db_path=temp_db)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.rule_triggered == "RULE_A_MIDNIGHT_INTRUSION"
    assert alert.severity == "CRITICAL"
    assert alert.zone == "Main Gate"
    assert alert.sim_timestamp == "00:01:00"
    assert alert.undock_suppressed is False
    assert alert.provenance == "simulated"
    assert alert.status == "OPEN"
    assert len(alert.evidence_frame_ids) == 1


def test_daytime_person_does_not_trigger_midnight_intrusion(temp_db: Path) -> None:
    """Verify a person at Main Gate at 14:00 does not trigger midnight intrusion."""
    insert_scenario("s-day", "Daytime Main Gate", db_path=temp_db)
    frame = insert_frame(
        FrameRecord(
            scenario_id="s-day",
            frame_index=0,
            sim_timestamp="14:00:00",
            zone="Main Gate",
            altitude_m=15.0,
            gimbal_yaw=180.0,
            battery_pct=85,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.5,
            vlm_called=True,
            state_source="visual_ai",
            objects=[
                DetectedEntity(
                    category="person",
                    canonical_description="visitor at Main Gate",
                    confidence=0.9,
                    identity_source="visual_ai",
                )
            ],
        ),
        db_path=temp_db,
    )
    res = evaluate_frame_alerts(frame, db_path=temp_db)
    assert res.alerts == []


def test_loitering_below_and_above_threshold_and_motion_skipped(
    temp_db: Path,
) -> None:
    """Verify dwell time uses genuine timestamps and ignores motion_skipped frames."""
    insert_scenario("s-loiter", "Loitering Test", db_path=temp_db)
    person = DetectedEntity(
        category="person",
        canonical_description="person in dark jacket",
        color="dark",
        object_type="person",
        confidence=0.92,
        identity_source="visual_ai",
    )

    f0 = insert_frame(
        FrameRecord(
            scenario_id="s-loiter",
            frame_index=0,
            sim_timestamp="22:00:00",
            zone="Main Gate",
            altitude_m=10.0,
            gimbal_yaw=0.0,
            battery_pct=80,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.6,
            vlm_called=True,
            state_source="visual_ai",
            objects=[person],
        ),
        db_path=temp_db,
    )
    match_res = match_or_register_entity(
        scenario_id="s-loiter",
        detected=person,
        sim_timestamp="22:00:00",
        zone="Main Gate",
        frame_id=f0.id,
        use_mock_embeddings=True,
        db_path=temp_db,
    )

    # 30s later -> below 60s threshold -> no loitering alert
    f1 = insert_frame(
        FrameRecord(
            scenario_id="s-loiter",
            frame_index=1,
            sim_timestamp="22:00:30",
            zone="Main Gate",
            altitude_m=10.0,
            gimbal_yaw=0.0,
            battery_pct=79,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.5,
            vlm_called=True,
            state_source="visual_ai",
            objects=[person],
        ),
        db_path=temp_db,
    )
    match_or_register_entity(
        scenario_id="s-loiter",
        detected=person,
        sim_timestamp="22:00:30",
        zone="Main Gate",
        frame_id=f1.id,
        use_mock_embeddings=True,
        db_path=temp_db,
    )
    res_30 = evaluate_frame_alerts(
        f1, entity_ids=[match_res.entity_id], db_path=temp_db
    )
    assert not any(a.rule_triggered == "RULE_B_LOITERING" for a in res_30.alerts)

    # Motion-skipped frame at 22:02:00 even if linked in observations must NOT count
    f_skip = insert_frame(
        FrameRecord(
            scenario_id="s-loiter",
            frame_index=2,
            sim_timestamp="22:02:00",
            zone="Main Gate",
            altitude_m=10.0,
            gimbal_yaw=0.0,
            battery_pct=78,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.01,
            vlm_called=False,
            state_source="motion_skipped",
            objects=[person],
        ),
        db_path=temp_db,
    )
    insert_entity_observation(
        scenario_id="s-loiter",
        frame_id=f_skip.id,  # type: ignore[arg-type]
        entity_id=match_res.entity_id,
        sim_timestamp="22:02:00",
        zone="Main Gate",
        similarity_score=1.0,
        identity_confidence=0.9,
        identity_source="visual_ai",
        match_reason="test skipped frame",
        is_new_entity=False,
        db_path=temp_db,
    )
    res_skip = evaluate_frame_alerts(
        f_skip, entity_ids=[match_res.entity_id], db_path=temp_db
    )
    assert res_skip.alerts == []
    assert not any(
        a.rule_triggered == "RULE_B_LOITERING"
        for a in list_alerts_for_scenario("s-loiter", db_path=temp_db)
    )

    # Genuine observation at 22:01:15 (75s >= 60s) -> triggers loitering alert
    f2 = insert_frame(
        FrameRecord(
            scenario_id="s-loiter",
            frame_index=3,
            sim_timestamp="22:01:15",
            zone="Main Gate",
            altitude_m=10.0,
            gimbal_yaw=0.0,
            battery_pct=77,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.6,
            vlm_called=True,
            state_source="visual_ai",
            objects=[person],
        ),
        db_path=temp_db,
    )
    match_or_register_entity(
        scenario_id="s-loiter",
        detected=person,
        sim_timestamp="22:01:15",
        zone="Main Gate",
        frame_id=f2.id,
        use_mock_embeddings=True,
        db_path=temp_db,
    )
    res_75 = evaluate_frame_alerts(
        f2, entity_ids=[match_res.entity_id], db_path=temp_db
    )
    loiter_alerts = [a for a in res_75.alerts if a.rule_triggered == "RULE_B_LOITERING"]
    assert len(loiter_alerts) == 1
    assert loiter_alerts[0].provenance == "visual_ai"
    assert len(loiter_alerts[0].evidence_frame_ids) == 3


def test_generator_yard_baseline_anomaly_and_missing_baseline(
    temp_db: Path,
) -> None:
    """Verify baseline anomaly triggers with configured baseline and warns when missing."""
    # Missing baseline: no invented alert, returns warning
    ingest_text_scenario(
        Path("data/scenarios/scenario_3_baseline_anomaly.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=False,
    )
    no_base_res = evaluate_scenario_alerts(
        "scenario_3_baseline_anomaly", db_path=temp_db
    )
    assert no_base_res.alerts == []
    assert any("No patrol baseline configured" in w for w in no_base_res.warnings)

    # Configure Generator Yard baseline: zero person/vehicle activity expected
    insert_patrol_baseline(
        zone="Generator Yard",
        day_of_week="ALL",
        hour_start=0,
        hour_end=23,
        allowed_categories=[],
        max_dwell_sec=0,
        baseline_notes="Restricted utility area; no vehicles or persons expected.",
        db_path=temp_db,
    )
    with_base_res = evaluate_scenario_alerts(
        "scenario_3_baseline_anomaly", db_path=temp_db
    )
    assert len(with_base_res.alerts) == 1
    alert = with_base_res.alerts[0]
    assert alert.rule_triggered == "RULE_C_BASELINE_ANOMALY"
    assert alert.severity == "HIGH"
    assert alert.zone == "Generator Yard"
    assert alert.sim_timestamp == "11:15:00"


def test_battery_safety_low_sufficient_and_missing_telemetry(temp_db: Path) -> None:
    """Verify low battery suppresses undocking while still raising security alert."""
    cfg = AlertConfig(low_battery_threshold_pct=20)

    rec_low, sup_low = apply_battery_safety(15, "DOCKED_CHARGING", cfg)
    assert sup_low is True
    assert "suppressed" in rec_low.lower()

    rec_ok, sup_ok = apply_battery_safety(85, "DOCKED_WATCH", cfg)
    assert sup_ok is False
    assert "sufficient" in rec_ok.lower()

    rec_missing, sup_missing = apply_battery_safety(None, None, cfg)
    assert sup_missing is True
    assert "unavailable" in rec_missing.lower()

    # Security alert is STILL raised when battery is low (e.g. 12%)
    insert_scenario("s-lowbat", "Low Battery Intrusion", db_path=temp_db)
    frame = insert_frame(
        FrameRecord(
            scenario_id="s-lowbat",
            frame_index=0,
            sim_timestamp="01:30:00",
            zone="Main Gate",
            altitude_m=0.0,
            gimbal_yaw=180.0,
            battery_pct=12,
            dock_state="DOCKED_CHARGING",
            motion_score=0.7,
            vlm_called=True,
            state_source="visual_ai",
            objects=[
                DetectedEntity(
                    category="person",
                    canonical_description="person at Main Gate",
                    confidence=0.9,
                    identity_source="visual_ai",
                )
            ],
        ),
        db_path=temp_db,
    )
    tel = DroneTelemetry(
        scenario_id="s-lowbat",
        sim_timestamp="01:30:00",
        latitude=18.52,
        longitude=73.85,
        altitude_m=0.0,
        gimbal_yaw=180.0,
        battery_pct=12,
        dock_state="DOCKED_CHARGING",
        zone="Main Gate",
    )
    res = evaluate_frame_alerts(frame, config=cfg, telemetry=tel, db_path=temp_db)
    assert len(res.alerts) == 1
    assert res.alerts[0].severity == "CRITICAL"
    assert res.alerts[0].undock_suppressed is True
    assert "remain docked" in res.alerts[0].drone_recommendation.lower()


def test_deduplication_evidence_and_lifecycle_and_vision_failed(
    temp_db: Path,
) -> None:
    """Verify deduplication on reprocessing, evidence retrieval, lifecycle, and vision_failed."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_2_midnight_loitering.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )
    # Re-evaluating the same scenario must NOT create duplicate alerts
    evaluate_scenario_alerts("scenario_2_midnight_loitering", db_path=temp_db)
    alerts = list_alerts_for_scenario("scenario_2_midnight_loitering", db_path=temp_db)
    assert len(alerts) == 1

    alert_id = alerts[0].alert_id
    assert alert_id is not None

    evidence = get_alert_evidence(alert_id, db_path=temp_db)
    assert evidence is not None
    assert len(evidence["evidence_frames"]) == 1
    assert evidence["evidence_frames"][0].sim_timestamp == "00:01:00"

    acked = acknowledge_alert(alert_id, db_path=temp_db)
    assert acked is not None and acked.status == "ACKNOWLEDGED"

    resolved = resolve_alert(alert_id, db_path=temp_db)
    assert resolved is not None and resolved.status == "RESOLVED"

    # Vision failure must NEVER create a false confirmed-detection alert
    insert_scenario("s-vfail", "Vision Failed", db_path=temp_db)
    failed_frame = insert_frame(
        FrameRecord(
            scenario_id="s-vfail",
            frame_index=0,
            sim_timestamp="00:05:00",
            zone="Main Gate",
            altitude_m=0.0,
            gimbal_yaw=180.0,
            battery_pct=90,
            dock_state="DOCKED_WATCH",
            motion_score=0.8,
            vlm_called=False,
            state_source="vision_failed",
            objects=[
                DetectedEntity(
                    category="person",
                    canonical_description="unverified",
                    confidence=0.2,
                    identity_source="visual_ai",
                )
            ],
        ),
        db_path=temp_db,
    )
    fail_res = evaluate_frame_alerts(failed_frame, db_path=temp_db)
    assert fail_res.alerts == []
