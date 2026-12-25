"""Deterministic security rule evaluation, battery safety, and alert lifecycle."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app.db import (
    DEFAULT_DB_PATH,
    get_alert,
    get_frames_by_ids,
    get_patrol_baselines,
    insert_alert,
    list_alerts,
    list_entity_observations,
    list_frames,
    list_telemetry,
    update_alert_status,
)
from app.models import (
    AlertStatus,
    DroneTelemetry,
    FrameRecord,
    SecurityAlert,
)


GENUINE_OBSERVATION_SOURCES = {"visual_ai", "mock_vision", "simulated"}


@dataclass
class AlertConfig:
    """Configurable thresholds for deterministic security rules."""

    night_start_hour: int = 0
    night_end_hour: int = 5
    loitering_dwell_sec: int = 60
    max_observation_gap_sec: int = 300
    low_battery_threshold_pct: int = 20
    monitored_night_zones: tuple[str, ...] = (
        "Main Gate",
        "Generator Yard",
        "Perimeter",
    )


@dataclass
class AlertEvaluationResult:
    """Result of evaluating deterministic security rules."""

    alerts: list[SecurityAlert] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _parse_hms_seconds(sim_timestamp: str) -> Optional[int]:
    """Parse HH:MM:SS into seconds since midnight, returning None if invalid."""
    try:
        parts = [int(p) for p in sim_timestamp.strip().split(":")]
        if len(parts) != 3:
            return None
        hh, mm, ss = parts
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            return None
        return hh * 3600 + mm * 60 + ss
    except (ValueError, AttributeError):
        return None


def _extract_hour(sim_timestamp: str) -> Optional[int]:
    """Extract hour (0-23) from HH:MM:SS timestamp."""
    sec = _parse_hms_seconds(sim_timestamp)
    return sec // 3600 if sec is not None else None


def _is_in_hour_window(hour: Optional[int], start_hour: int, end_hour: int) -> bool:
    """Check whether an hour falls in [start_hour, end_hour] (inclusive of start)."""
    if hour is None:
        return False
    if start_hour <= end_hour:
        return start_hour <= hour <= end_hour
    return hour >= start_hour or hour <= end_hour


def _is_in_night_window(
    sim_timestamp: str, night_start_hour: int, night_end_hour: int
) -> bool:
    """Check whether timestamp falls inside the configured night window."""
    hour = _extract_hour(sim_timestamp)
    if hour is None:
        return False
    if night_start_hour < night_end_hour:
        return night_start_hour <= hour < night_end_hour
    return hour >= night_start_hour or hour < night_end_hour


def is_genuine_observation(frame: FrameRecord) -> bool:
    """Return True only for genuine observations (never motion_skipped/failed/pending)."""
    return frame.state_source in GENUINE_OBSERVATION_SOURCES


def apply_battery_safety(
    battery_pct: Optional[int],
    dock_state: Optional[str],
    config: AlertConfig,
) -> tuple[str, bool]:
    """Determine advisory-only drone recommendation and undock suppression flag.

    Never executes drone movement or control commands.
    """
    if battery_pct is None:
        return (
            "Advisory: Drone telemetry unavailable; undocking suppressed. "
            "Remain docked and request human security review.",
            True,
        )

    state_label = dock_state or "UNKNOWN"
    if battery_pct < config.low_battery_threshold_pct:
        return (
            f"Advisory: Drone battery low ({battery_pct}%, state={state_label}). "
            "Undock/launch suppressed; remain docked and charging, and request human review.",
            True,
        )

    return (
        f"Advisory: Drone battery sufficient ({battery_pct}%, state={state_label}). "
        "Operator may review live feed or authorize aerial verification.",
        False,
    )


def evaluate_midnight_intrusion(
    frame: FrameRecord,
    config: AlertConfig,
    telemetry: Optional[DroneTelemetry] = None,
    entity_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[SecurityAlert]:
    """Rule A: Detect person presence in monitored zones during configured night hours."""
    if not is_genuine_observation(frame):
        return None
    if frame.zone not in config.monitored_night_zones:
        return None
    if not _is_in_night_window(
        frame.sim_timestamp, config.night_start_hour, config.night_end_hour
    ):
        return None

    persons = [obj for obj in frame.objects if obj.category == "person"]
    if not persons:
        return None

    bat = telemetry.battery_pct if telemetry is not None else frame.battery_pct
    dock = telemetry.dock_state if telemetry is not None else frame.dock_state
    recommendation, suppressed = apply_battery_safety(bat, dock, config)

    evidence_ids = [frame.id] if frame.id is not None else []
    dedup_key = (
        f"{frame.scenario_id}|RULE_A_MIDNIGHT_INTRUSION|{frame.zone}|"
        f"{entity_id or 'person'}|{frame.sim_timestamp}"
    )
    explanation = (
        f"A person was observed in monitored zone '{frame.zone}' at {frame.sim_timestamp} "
        f"during the restricted night window ({config.night_start_hour:02d}:00-"
        f"{config.night_end_hour:02d}:00), violating after-hours perimeter policy."
    )

    alert = SecurityAlert(
        scenario_id=frame.scenario_id,
        frame_id=frame.id,
        sim_timestamp=frame.sim_timestamp,
        zone=frame.zone,
        alert_type="MIDNIGHT_INTRUSION",
        severity="CRITICAL",
        rule_triggered="RULE_A_MIDNIGHT_INTRUSION",
        title=f"Midnight Intrusion at {frame.zone}",
        explanation=explanation,
        alert_message=explanation,
        entity_id=entity_id,
        evidence_frame_ids=evidence_ids,
        drone_recommendation=recommendation,
        undock_suppressed=suppressed,
        provenance=frame.state_source,
        status="OPEN",
        dedup_key=dedup_key,
    )
    return insert_alert(alert, db_path=db_path)


def evaluate_baseline_anomaly(
    frame: FrameRecord,
    config: AlertConfig,
    telemetry: Optional[DroneTelemetry] = None,
    entity_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> tuple[Optional[SecurityAlert], Optional[str]]:
    """Rule C: Compare genuine observations against configured patrol_baseline rows."""
    if not is_genuine_observation(frame) or not frame.objects:
        return None, None

    hour = _extract_hour(frame.sim_timestamp)
    baselines = get_patrol_baselines(frame.zone, db_path=db_path)
    matching = [
        b
        for b in baselines
        if _is_in_hour_window(hour, b["hour_start"], b["hour_end"])
    ]
    if not matching:
        return (
            None,
            f"No patrol baseline configured for zone '{frame.zone}' at {frame.sim_timestamp}.",
        )

    baseline = matching[0]
    allowed = set(baseline.get("allowed_categories", []))
    violating = [obj for obj in frame.objects if obj.category not in allowed]
    if not violating:
        return None, None

    bat = telemetry.battery_pct if telemetry is not None else frame.battery_pct
    dock = telemetry.dock_state if telemetry is not None else frame.dock_state
    recommendation, suppressed = apply_battery_safety(bat, dock, config)

    violating_cats = sorted({obj.category for obj in violating})
    allowed_desc = ", ".join(sorted(allowed)) if allowed else "none"
    explanation = (
        f"Unexpected {', '.join(violating_cats)} activity observed in '{frame.zone}' at "
        f"{frame.sim_timestamp}. Configured baseline allows: {allowed_desc}."
    )
    evidence_ids = [frame.id] if frame.id is not None else []
    dedup_key = (
        f"{frame.scenario_id}|RULE_C_BASELINE_ANOMALY|{frame.zone}|"
        f"{entity_id or ','.join(violating_cats)}|{frame.sim_timestamp}"
    )

    alert = SecurityAlert(
        scenario_id=frame.scenario_id,
        frame_id=frame.id,
        sim_timestamp=frame.sim_timestamp,
        zone=frame.zone,
        alert_type="BASELINE_ANOMALY",
        severity="HIGH",
        rule_triggered="RULE_C_BASELINE_ANOMALY",
        title=f"Patrol Baseline Anomaly in {frame.zone}",
        explanation=explanation,
        alert_message=explanation,
        entity_id=entity_id,
        evidence_frame_ids=evidence_ids,
        drone_recommendation=recommendation,
        undock_suppressed=suppressed,
        provenance=frame.state_source,
        status="OPEN",
        dedup_key=dedup_key,
    )
    return insert_alert(alert, db_path=db_path), None


def evaluate_loitering_for_scenario(
    scenario_id: str,
    config: AlertConfig,
    telemetry: Optional[DroneTelemetry] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[SecurityAlert]:
    """Rule B: Detect entity dwell time >= loitering_dwell_sec using genuine timestamps."""
    observations = list_entity_observations(scenario_id, db_path=db_path)
    if not observations:
        return []

    frames_by_id = {
        f.id: f
        for f in list_frames(scenario_id, db_path=db_path)
        if f.id is not None and is_genuine_observation(f)
    }

    grouped: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    for obs in observations:
        frame_id = obs.get("frame_id")
        if frame_id is not None and frame_id not in frames_by_id:
            continue
        sec = _parse_hms_seconds(obs.get("sim_timestamp", ""))
        if sec is None:
            continue
        key = (obs["entity_id"], obs["zone"])
        grouped.setdefault(key, []).append((sec, obs))

    created: list[SecurityAlert] = []
    for (entity_id, zone), entries in grouped.items():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda x: x[0])

        # Split observations into contiguous sessions so large timestamp gaps
        # (e.g., separate visits hours apart) are not misclassified as continuous loitering.
        sessions: list[list[tuple[int, dict[str, Any]]]] = [[entries[0]]]
        for entry in entries[1:]:
            prev_sec = sessions[-1][-1][0]
            if entry[0] - prev_sec <= config.max_observation_gap_sec:
                sessions[-1].append(entry)
            else:
                sessions.append([entry])

        for session in sessions:
            if len(session) < 2:
                continue
            min_sec, first_obs = session[0]
            max_sec, last_obs = session[-1]
            dwell_sec = max_sec - min_sec

            if dwell_sec < config.loitering_dwell_sec:
                continue

            evidence_ids = [
                o["frame_id"] for _, o in session if o.get("frame_id") is not None
            ]
            bat = telemetry.battery_pct if telemetry is not None else None
            dock = telemetry.dock_state if telemetry is not None else None
            if bat is None and evidence_ids and evidence_ids[-1] in frames_by_id:
                latest_frame = frames_by_id[evidence_ids[-1]]
                bat = latest_frame.battery_pct
                dock = latest_frame.dock_state

            recommendation, suppressed = apply_battery_safety(bat, dock, config)
            first_ts = first_obs["sim_timestamp"]
            last_ts = last_obs["sim_timestamp"]
            explanation = (
                f"Entity '{entity_id}' remained in '{zone}' for {dwell_sec}s "
                f"({first_ts} to {last_ts}), exceeding the {config.loitering_dwell_sec}s "
                "loitering threshold across genuine observations."
            )
            dedup_key = f"{scenario_id}|RULE_B_LOITERING|{zone}|{entity_id}|{first_ts}"
            provenance = last_obs.get("identity_source", "simulated")
            if provenance == "registry_match":
                provenance = "visual_ai"

            alert = SecurityAlert(
                scenario_id=scenario_id,
                frame_id=evidence_ids[-1] if evidence_ids else None,
                sim_timestamp=last_ts,
                zone=zone,
                alert_type="LOITERING",
                severity="HIGH",
                rule_triggered="RULE_B_LOITERING",
                title=f"Loitering Detected in {zone}",
                explanation=explanation,
                alert_message=explanation,
                entity_id=entity_id,
                evidence_frame_ids=evidence_ids,
                drone_recommendation=recommendation,
                undock_suppressed=suppressed,
                provenance=provenance,
                status="OPEN",
                dedup_key=dedup_key,
            )
            created.append(insert_alert(alert, db_path=db_path))

    return created


def evaluate_frame_alerts(
    frame: FrameRecord,
    config: Optional[AlertConfig] = None,
    telemetry: Optional[DroneTelemetry] = None,
    entity_ids: Optional[list[str]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> AlertEvaluationResult:
    """Evaluate all deterministic rules for a single genuine frame observation."""
    cfg = config or AlertConfig()
    result = AlertEvaluationResult()

    if not is_genuine_observation(frame):
        return result

    primary_entity_id = entity_ids[0] if entity_ids else None

    intrusion = evaluate_midnight_intrusion(
        frame=frame,
        config=cfg,
        telemetry=telemetry,
        entity_id=primary_entity_id,
        db_path=db_path,
    )
    if intrusion is not None:
        result.alerts.append(intrusion)

    anomaly, warning = evaluate_baseline_anomaly(
        frame=frame,
        config=cfg,
        telemetry=telemetry,
        entity_id=primary_entity_id,
        db_path=db_path,
    )
    if warning:
        result.warnings.append(warning)
    if anomaly is not None:
        result.alerts.append(anomaly)

    loitering_alerts = evaluate_loitering_for_scenario(
        scenario_id=frame.scenario_id,
        config=cfg,
        telemetry=telemetry,
        db_path=db_path,
    )
    result.alerts.extend(loitering_alerts)
    return result


def evaluate_scenario_alerts(
    scenario_id: str,
    config: Optional[AlertConfig] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> AlertEvaluationResult:
    """Evaluate all genuine frames and observations for a scenario."""
    cfg = config or AlertConfig()
    frames = list_frames(scenario_id, db_path=db_path)
    telemetry_list = list_telemetry(scenario_id, db_path=db_path)
    tel_by_ts = {t.sim_timestamp: t for t in telemetry_list}
    obs_by_frame: dict[int, list[str]] = {}
    for obs in list_entity_observations(scenario_id, db_path=db_path):
        if obs.get("frame_id") is not None:
            obs_by_frame.setdefault(obs["frame_id"], []).append(obs["entity_id"])

    combined = AlertEvaluationResult()
    seen_alert_ids: set[str] = set()

    for frame in frames:
        if not is_genuine_observation(frame):
            continue
        tel = tel_by_ts.get(frame.sim_timestamp)
        entity_ids = obs_by_frame.get(frame.id, []) if frame.id is not None else []
        res = evaluate_frame_alerts(
            frame=frame,
            config=cfg,
            telemetry=tel,
            entity_ids=entity_ids,
            db_path=db_path,
        )
        combined.warnings.extend(res.warnings)
        for alert in res.alerts:
            key = alert.alert_id or str(alert.id)
            if key not in seen_alert_ids:
                seen_alert_ids.add(key)
                combined.alerts.append(alert)

    return combined


def list_alerts_for_scenario(
    scenario_id: Optional[str] = None,
    status: Optional[AlertStatus] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[SecurityAlert]:
    """List alerts optionally filtered by scenario_id and status."""
    return list_alerts(scenario_id=scenario_id, status=status, db_path=db_path)


def acknowledge_alert(
    alert_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[SecurityAlert]:
    """Transition an alert to ACKNOWLEDGED."""
    return update_alert_status(alert_id, "ACKNOWLEDGED", db_path=db_path)


def resolve_alert(
    alert_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[SecurityAlert]:
    """Transition an alert to RESOLVED."""
    return update_alert_status(alert_id, "RESOLVED", db_path=db_path)


def get_alert_evidence(
    alert_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """Retrieve an alert together with its linked evidence FrameRecord objects."""
    alert = get_alert(alert_id, db_path=db_path)
    if alert is None:
        return None
    frame_ids = list(alert.evidence_frame_ids)
    if alert.frame_id is not None and alert.frame_id not in frame_ids:
        frame_ids.append(alert.frame_id)
    evidence_frames = get_frames_by_ids(frame_ids, db_path=db_path)
    return {"alert": alert, "evidence_frames": evidence_frames}
