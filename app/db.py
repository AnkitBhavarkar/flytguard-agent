"""SQLite database setup and data access helpers for FlytGuard AI."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Optional

from app.models import (
    DetectedEntity,
    DroneTelemetry,
    EntityRecord,
    FrameRecord,
    SecurityAlert,
)


DEFAULT_DB_PATH = Path("data/flytguard.db")


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _serialize_json(value: Any) -> str:
    """Safely serialize a Python value to a JSON string."""
    return json.dumps(value, ensure_ascii=False)


def _deserialize_json(raw: Optional[str], default: Any) -> Any:
    """Safely deserialize a JSON string, returning default when empty."""
    if raw is None or raw == "":
        return default
    return json.loads(raw)


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled, WAL mode, and Row factory."""
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def transaction(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager providing an atomic SQLite transaction."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scenarios (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL CHECK (frame_index >= 0),
    sim_timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    altitude_m REAL NOT NULL CHECK (altitude_m >= 0),
    gimbal_yaw REAL NOT NULL,
    battery_pct INTEGER NOT NULL CHECK (battery_pct BETWEEN 0 AND 100),
    dock_state TEXT NOT NULL,
    motion_score REAL NOT NULL DEFAULT 0.0 CHECK (motion_score >= 0),
    vlm_called INTEGER NOT NULL DEFAULT 0 CHECK (vlm_called IN (0, 1)),
    state_source TEXT NOT NULL CHECK (
        state_source IN (
            'visual_ai',
            'mock_vision',
            'pending_vision',
            'vision_failed',
            'motion_skipped',
            'simulated'
        )
    ),
    raw_description TEXT NOT NULL DEFAULT '',
    objects_json TEXT NOT NULL DEFAULT '[]',
    thumbnail_path TEXT,
    embedding_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (scenario_id, frame_index),
    FOREIGN KEY (scenario_id) REFERENCES scenarios (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id TEXT NOT NULL UNIQUE,
    scenario_id TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('vehicle', 'person', 'animal', 'drone', 'object', 'unknown')),
    canonical_description TEXT NOT NULL,
    color TEXT,
    object_type TEXT,
    first_seen_ts TEXT NOT NULL,
    last_seen_ts TEXT NOT NULL,
    first_seen_zone TEXT,
    last_seen_zone TEXT,
    visit_count INTEGER NOT NULL DEFAULT 1 CHECK (visit_count >= 1),
    zones_visited_json TEXT NOT NULL DEFAULT '[]',
    attributes_json TEXT NOT NULL DEFAULT '{}',
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    identity_source TEXT NOT NULL CHECK (identity_source IN ('visual_ai', 'mock_vision', 'simulated', 'registry_match')),
    embedding_json TEXT,
    embedding_source TEXT NOT NULL DEFAULT 'unavailable' CHECK (
        embedding_source IN ('azure_embedding', 'mock_embedding', 'unavailable')
    ),
    FOREIGN KEY (scenario_id) REFERENCES scenarios (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS entity_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    entity_id TEXT NOT NULL,
    sim_timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    similarity_score REAL NOT NULL CHECK (similarity_score >= 0.0 AND similarity_score <= 1.0),
    identity_confidence REAL NOT NULL CHECK (identity_confidence >= 0.0 AND identity_confidence <= 1.0),
    identity_source TEXT NOT NULL CHECK (identity_source IN ('visual_ai', 'mock_vision', 'simulated', 'registry_match')),
    match_reason TEXT NOT NULL DEFAULT '',
    is_new_entity INTEGER NOT NULL DEFAULT 0 CHECK (is_new_entity IN (0, 1)),
    created_at TEXT NOT NULL,
    FOREIGN KEY (scenario_id) REFERENCES scenarios (id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames (id) ON DELETE CASCADE,
    FOREIGN KEY (entity_id) REFERENCES entities (entity_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    sim_timestamp TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    altitude_m REAL NOT NULL CHECK (altitude_m >= 0),
    gimbal_yaw REAL NOT NULL,
    battery_pct INTEGER NOT NULL CHECK (battery_pct BETWEEN 0 AND 100),
    dock_state TEXT NOT NULL,
    zone TEXT NOT NULL,
    FOREIGN KEY (scenario_id) REFERENCES scenarios (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id TEXT NOT NULL,
    frame_id INTEGER,
    sim_timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    entity_id TEXT,
    category TEXT NOT NULL CHECK (category IN ('vehicle', 'person', 'animal', 'drone', 'object', 'unknown')),
    log_message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (scenario_id) REFERENCES scenarios (id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames (id) ON DELETE CASCADE,
    FOREIGN KEY (entity_id) REFERENCES entities (entity_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT UNIQUE,
    scenario_id TEXT NOT NULL,
    frame_id INTEGER,
    sim_timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    alert_type TEXT NOT NULL DEFAULT 'SECURITY_RULE',
    severity TEXT NOT NULL CHECK (severity IN ('INFO', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    rule_triggered TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    explanation TEXT NOT NULL DEFAULT '',
    alert_message TEXT NOT NULL,
    entity_id TEXT,
    evidence_frame_ids_json TEXT NOT NULL DEFAULT '[]',
    drone_recommendation TEXT NOT NULL,
    undock_suppressed INTEGER NOT NULL DEFAULT 0 CHECK (undock_suppressed IN (0, 1)),
    provenance TEXT NOT NULL DEFAULT 'simulated',
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'ACKNOWLEDGED', 'RESOLVED')),
    dedup_key TEXT UNIQUE,
    created_at TEXT NOT NULL,
    FOREIGN KEY (scenario_id) REFERENCES scenarios (id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS patrol_baseline (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    zone TEXT NOT NULL,
    day_of_week TEXT NOT NULL,
    hour_start INTEGER NOT NULL CHECK (hour_start BETWEEN 0 AND 23),
    hour_end INTEGER NOT NULL CHECK (hour_end BETWEEN 0 AND 23),
    allowed_categories_json TEXT NOT NULL DEFAULT '[]',
    max_dwell_sec INTEGER NOT NULL DEFAULT 0 CHECK (max_dwell_sec >= 0),
    baseline_notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_frames_scenario_id ON frames (scenario_id);
CREATE INDEX IF NOT EXISTS idx_frames_sim_timestamp ON frames (sim_timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames (zone);

CREATE INDEX IF NOT EXISTS idx_entities_scenario_id ON entities (scenario_id);
CREATE INDEX IF NOT EXISTS idx_entities_entity_id ON entities (entity_id);
CREATE INDEX IF NOT EXISTS idx_entities_category ON entities (category);

CREATE INDEX IF NOT EXISTS idx_telemetry_scenario_id ON telemetry (scenario_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_sim_timestamp ON telemetry (sim_timestamp);
CREATE INDEX IF NOT EXISTS idx_telemetry_zone ON telemetry (zone);

CREATE INDEX IF NOT EXISTS idx_events_log_scenario_id ON events_log (scenario_id);
CREATE INDEX IF NOT EXISTS idx_events_log_sim_timestamp ON events_log (sim_timestamp);
CREATE INDEX IF NOT EXISTS idx_events_log_zone ON events_log (zone);
CREATE INDEX IF NOT EXISTS idx_events_log_entity_id ON events_log (entity_id);
CREATE INDEX IF NOT EXISTS idx_events_log_category ON events_log (category);

CREATE INDEX IF NOT EXISTS idx_alerts_scenario_id ON alerts (scenario_id);
CREATE INDEX IF NOT EXISTS idx_alerts_sim_timestamp ON alerts (sim_timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_zone ON alerts (zone);

CREATE INDEX IF NOT EXISTS idx_patrol_baseline_zone ON patrol_baseline (zone);
CREATE INDEX IF NOT EXISTS idx_entity_obs_scenario_id ON entity_observations (scenario_id);
CREATE INDEX IF NOT EXISTS idx_entity_obs_entity_id ON entity_observations (entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_obs_frame_id ON entity_observations (frame_id);
"""


_ENTITY_MIGRATIONS: dict[str, str] = {
    "first_seen_zone": "TEXT",
    "last_seen_zone": "TEXT",
    "attributes_json": "TEXT NOT NULL DEFAULT '{}'",
    "embedding_json": "TEXT",
    "embedding_source": "TEXT NOT NULL DEFAULT 'unavailable'",
}

_ALERT_MIGRATIONS: dict[str, str] = {
    "alert_id": "TEXT",
    "alert_type": "TEXT NOT NULL DEFAULT 'SECURITY_RULE'",
    "title": "TEXT NOT NULL DEFAULT ''",
    "explanation": "TEXT NOT NULL DEFAULT ''",
    "entity_id": "TEXT",
    "evidence_frame_ids_json": "TEXT NOT NULL DEFAULT '[]'",
    "provenance": "TEXT NOT NULL DEFAULT 'simulated'",
    "status": "TEXT NOT NULL DEFAULT 'OPEN'",
    "dedup_key": "TEXT",
}


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Safely add new columns to existing SQLite tables if missing."""
    existing_entity_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(entities)").fetchall()
    }
    for col_name, col_def in _ENTITY_MIGRATIONS.items():
        if col_name not in existing_entity_cols:
            conn.execute(f"ALTER TABLE entities ADD COLUMN {col_name} {col_def}")

    existing_alert_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(alerts)").fetchall()
    }
    for col_name, col_def in _ALERT_MIGRATIONS.items():
        if col_name not in existing_alert_cols:
            conn.execute(f"ALTER TABLE alerts ADD COLUMN {col_name} {col_def}")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_dedup_key ON alerts (dedup_key) "
        "WHERE dedup_key IS NOT NULL"
    )


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Initialize the SQLite database schema, migrations, and indexes automatically."""
    with transaction(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _migrate_schema(conn)


def insert_scenario(
    scenario_id: str,
    name: str,
    description: str = "",
    created_at: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert a scenario record and return it."""
    init_db(db_path)
    ts = created_at or _utc_now_iso()
    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scenarios (id, name, description, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (scenario_id, name, description, ts),
        )
    return {
        "id": scenario_id,
        "name": name,
        "description": description,
        "created_at": ts,
    }


def get_scenario(
    scenario_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """Fetch a scenario record by ID."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, name, description, created_at FROM scenarios WHERE id = ?",
            (scenario_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def insert_frame(
    frame: FrameRecord,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> FrameRecord:
    """Insert a frame record, rejecting duplicate (scenario_id, frame_index)."""
    init_db(db_path)
    created_at = frame.created_at or _utc_now_iso()
    objects_json = _serialize_json([obj.model_dump() for obj in frame.objects])
    embedding_json = (
        _serialize_json(frame.embedding) if frame.embedding is not None else None
    )

    with transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO frames (
                scenario_id, frame_index, sim_timestamp, zone, altitude_m,
                gimbal_yaw, battery_pct, dock_state, motion_score, vlm_called,
                state_source, raw_description, objects_json, thumbnail_path,
                embedding_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                frame.scenario_id,
                frame.frame_index,
                frame.sim_timestamp,
                frame.zone,
                frame.altitude_m,
                frame.gimbal_yaw,
                frame.battery_pct,
                frame.dock_state,
                frame.motion_score,
                int(frame.vlm_called),
                frame.state_source,
                frame.raw_description,
                objects_json,
                frame.thumbnail_path,
                embedding_json,
                created_at,
            ),
        )
        frame_id = cursor.lastrowid

    return frame.model_copy(update={"id": frame_id, "created_at": created_at})


def _row_to_frame(row: sqlite3.Row) -> FrameRecord:
    """Convert a SQLite row into a FrameRecord."""
    raw_objects = _deserialize_json(row["objects_json"], [])
    objects = [DetectedEntity(**obj) for obj in raw_objects]
    embedding = _deserialize_json(row["embedding_json"], None)
    return FrameRecord(
        id=row["id"],
        scenario_id=row["scenario_id"],
        frame_index=row["frame_index"],
        sim_timestamp=row["sim_timestamp"],
        zone=row["zone"],
        altitude_m=row["altitude_m"],
        gimbal_yaw=row["gimbal_yaw"],
        battery_pct=row["battery_pct"],
        dock_state=row["dock_state"],
        motion_score=row["motion_score"],
        vlm_called=bool(row["vlm_called"]),
        state_source=row["state_source"],
        raw_description=row["raw_description"],
        objects=objects,
        thumbnail_path=row["thumbnail_path"],
        embedding=embedding,
        created_at=row["created_at"],
    )


def get_frame(
    scenario_id: str,
    frame_index: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[FrameRecord]:
    """Retrieve a frame by scenario_id and frame_index."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM frames WHERE scenario_id = ? AND frame_index = ?",
            (scenario_id, frame_index),
        ).fetchone()
        return _row_to_frame(row) if row else None
    finally:
        conn.close()


def list_frames(
    scenario_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[FrameRecord]:
    """List all frames for a scenario ordered by frame_index."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM frames WHERE scenario_id = ? ORDER BY frame_index ASC",
            (scenario_id,),
        ).fetchall()
        return [_row_to_frame(row) for row in rows]
    finally:
        conn.close()


def _row_to_entity(row: sqlite3.Row) -> EntityRecord:
    """Convert a SQLite row into an EntityRecord."""
    return EntityRecord(
        id=row["id"],
        entity_id=row["entity_id"],
        scenario_id=row["scenario_id"],
        category=row["category"],
        canonical_description=row["canonical_description"],
        color=row["color"],
        object_type=row["object_type"],
        attributes=_deserialize_json(row["attributes_json"], {}),
        first_seen_ts=row["first_seen_ts"],
        last_seen_ts=row["last_seen_ts"],
        first_seen_zone=row["first_seen_zone"],
        last_seen_zone=row["last_seen_zone"],
        visit_count=row["visit_count"],
        zones_visited=_deserialize_json(row["zones_visited_json"], []),
        confidence=row["confidence"],
        identity_source=row["identity_source"],
        embedding=_deserialize_json(row["embedding_json"], None),
        embedding_source=row["embedding_source"] or "unavailable",
    )


def insert_entity(
    entity: EntityRecord,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> EntityRecord:
    """Insert a canonical entity into the registry."""
    init_db(db_path)
    zones_json = _serialize_json(entity.zones_visited)
    attrs_json = _serialize_json(entity.attributes)
    emb_json = _serialize_json(entity.embedding) if entity.embedding is not None else None
    with transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO entities (
                entity_id, scenario_id, category, canonical_description, color,
                object_type, first_seen_ts, last_seen_ts, first_seen_zone,
                last_seen_zone, visit_count, zones_visited_json, attributes_json,
                confidence, identity_source, embedding_json, embedding_source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entity.entity_id,
                entity.scenario_id,
                entity.category,
                entity.canonical_description,
                entity.color,
                entity.object_type,
                entity.first_seen_ts,
                entity.last_seen_ts,
                entity.first_seen_zone,
                entity.last_seen_zone,
                entity.visit_count,
                zones_json,
                attrs_json,
                entity.confidence,
                entity.identity_source,
                emb_json,
                entity.embedding_source,
            ),
        )
        row_id = cursor.lastrowid
    return entity.model_copy(update={"id": row_id})


def get_entity(
    entity_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[EntityRecord]:
    """Retrieve an entity record by its canonical entity_id."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM entities WHERE entity_id = ?",
            (entity_id,),
        ).fetchone()
        return _row_to_entity(row) if row else None
    finally:
        conn.close()


def list_entities(
    scenario_id: str,
    category: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[EntityRecord]:
    """List entities for a scenario, optionally filtered by category."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        if category is not None:
            rows = conn.execute(
                "SELECT * FROM entities WHERE scenario_id = ? AND category = ? ORDER BY id ASC",
                (scenario_id, category),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM entities WHERE scenario_id = ? ORDER BY id ASC",
                (scenario_id,),
            ).fetchall()
        return [_row_to_entity(row) for row in rows]
    finally:
        conn.close()


def update_entity_observation(
    entity_id: str,
    last_seen_ts: str,
    last_seen_zone: str,
    visit_count: int,
    zones_visited: list[str],
    confidence: float,
    identity_source: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Update an existing entity's observation counters and latest sighting metadata."""
    init_db(db_path)
    zones_json = _serialize_json(zones_visited)
    with transaction(db_path) as conn:
        conn.execute(
            """
            UPDATE entities
            SET last_seen_ts = ?,
                last_seen_zone = ?,
                visit_count = ?,
                zones_visited_json = ?,
                confidence = ?,
                identity_source = ?
            WHERE entity_id = ?
            """,
            (
                last_seen_ts,
                last_seen_zone,
                visit_count,
                zones_json,
                confidence,
                identity_source,
                entity_id,
            ),
        )


def insert_entity_observation(
    scenario_id: str,
    frame_id: int,
    entity_id: str,
    sim_timestamp: str,
    zone: str,
    similarity_score: float,
    identity_confidence: float,
    identity_source: str,
    match_reason: str,
    is_new_entity: bool,
    created_at: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Persist a frame-to-entity observation link."""
    init_db(db_path)
    ts = created_at or _utc_now_iso()
    with transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO entity_observations (
                scenario_id, frame_id, entity_id, sim_timestamp, zone,
                similarity_score, identity_confidence, identity_source,
                match_reason, is_new_entity, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scenario_id,
                frame_id,
                entity_id,
                sim_timestamp,
                zone,
                similarity_score,
                identity_confidence,
                identity_source,
                match_reason,
                int(is_new_entity),
                ts,
            ),
        )
        row_id = cursor.lastrowid
    return {
        "id": row_id,
        "scenario_id": scenario_id,
        "frame_id": frame_id,
        "entity_id": entity_id,
        "sim_timestamp": sim_timestamp,
        "zone": zone,
        "similarity_score": similarity_score,
        "identity_confidence": identity_confidence,
        "identity_source": identity_source,
        "match_reason": match_reason,
        "is_new_entity": is_new_entity,
        "created_at": ts,
    }


def list_entity_observations(
    scenario_id: str,
    entity_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """List frame-to-entity observation links for a scenario."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        if entity_id is not None:
            rows = conn.execute(
                "SELECT * FROM entity_observations WHERE scenario_id = ? AND entity_id = ? ORDER BY id ASC",
                (scenario_id, entity_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM entity_observations WHERE scenario_id = ? ORDER BY id ASC",
                (scenario_id,),
            ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def insert_telemetry(
    telemetry: DroneTelemetry,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> DroneTelemetry:
    """Insert a drone telemetry snapshot."""
    init_db(db_path)
    with transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO telemetry (
                scenario_id, sim_timestamp, latitude, longitude,
                altitude_m, gimbal_yaw, battery_pct, dock_state, zone
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                telemetry.scenario_id,
                telemetry.sim_timestamp,
                telemetry.latitude,
                telemetry.longitude,
                telemetry.altitude_m,
                telemetry.gimbal_yaw,
                telemetry.battery_pct,
                telemetry.dock_state,
                telemetry.zone,
            ),
        )
        row_id = cursor.lastrowid
    return telemetry.model_copy(update={"id": row_id})


def list_telemetry(
    scenario_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[DroneTelemetry]:
    """List telemetry snapshots for a scenario."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM telemetry WHERE scenario_id = ? ORDER BY id ASC",
            (scenario_id,),
        ).fetchall()
        return [DroneTelemetry(**dict(row)) for row in rows]
    finally:
        conn.close()


def insert_event_log(
    scenario_id: str,
    sim_timestamp: str,
    zone: str,
    category: str,
    log_message: str,
    frame_id: Optional[int] = None,
    entity_id: Optional[str] = None,
    created_at: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert an event log entry."""
    init_db(db_path)
    ts = created_at or _utc_now_iso()
    with transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO events_log (
                scenario_id, frame_id, sim_timestamp, zone,
                entity_id, category, log_message, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scenario_id,
                frame_id,
                sim_timestamp,
                zone,
                entity_id,
                category,
                log_message,
                ts,
            ),
        )
        row_id = cursor.lastrowid
    return {
        "id": row_id,
        "scenario_id": scenario_id,
        "frame_id": frame_id,
        "sim_timestamp": sim_timestamp,
        "zone": zone,
        "entity_id": entity_id,
        "category": category,
        "log_message": log_message,
        "created_at": ts,
    }


def _row_to_alert(row: sqlite3.Row) -> SecurityAlert:
    """Convert a SQLite row into a SecurityAlert."""
    evidence_ids = _deserialize_json(row["evidence_frame_ids_json"], [])
    return SecurityAlert(
        id=row["id"],
        alert_id=row["alert_id"],
        scenario_id=row["scenario_id"],
        frame_id=row["frame_id"],
        sim_timestamp=row["sim_timestamp"],
        zone=row["zone"],
        alert_type=row["alert_type"] or "SECURITY_RULE",
        severity=row["severity"],
        rule_triggered=row["rule_triggered"],
        title=row["title"] or "",
        explanation=row["explanation"] or "",
        alert_message=row["alert_message"],
        entity_id=row["entity_id"],
        evidence_frame_ids=evidence_ids,
        drone_recommendation=row["drone_recommendation"],
        undock_suppressed=bool(row["undock_suppressed"]),
        provenance=row["provenance"] or "simulated",
        status=row["status"] or "OPEN",
        dedup_key=row["dedup_key"],
        created_at=row["created_at"],
    )


def insert_alert(
    alert: SecurityAlert,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> SecurityAlert:
    """Insert a security alert record (deduplicating if dedup_key already exists)."""
    init_db(db_path)
    if alert.dedup_key:
        existing = get_alert_by_dedup_key(alert.dedup_key, db_path=db_path)
        if existing is not None:
            return existing

    created_at = alert.created_at or _utc_now_iso()
    evidence_json = _serialize_json(alert.evidence_frame_ids)
    with transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO alerts (
                alert_id, scenario_id, frame_id, sim_timestamp, zone,
                alert_type, severity, rule_triggered, title, explanation,
                alert_message, entity_id, evidence_frame_ids_json,
                drone_recommendation, undock_suppressed, provenance,
                status, dedup_key, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert.alert_id,
                alert.scenario_id,
                alert.frame_id,
                alert.sim_timestamp,
                alert.zone,
                alert.alert_type,
                alert.severity,
                alert.rule_triggered,
                alert.title,
                alert.explanation,
                alert.alert_message,
                alert.entity_id,
                evidence_json,
                alert.drone_recommendation,
                int(alert.undock_suppressed),
                alert.provenance,
                alert.status,
                alert.dedup_key,
                created_at,
            ),
        )
        row_id = cursor.lastrowid
        final_alert_id = alert.alert_id or f"ALT-{row_id:05d}"
        if alert.alert_id is None:
            conn.execute(
                "UPDATE alerts SET alert_id = ? WHERE id = ?",
                (final_alert_id, row_id),
            )
    return alert.model_copy(
        update={"id": row_id, "alert_id": final_alert_id, "created_at": created_at}
    )


def get_alert_by_dedup_key(
    dedup_key: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[SecurityAlert]:
    """Retrieve an alert by its deduplication key."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM alerts WHERE dedup_key = ?",
            (dedup_key,),
        ).fetchone()
        return _row_to_alert(row) if row else None
    finally:
        conn.close()


def get_alert(
    alert_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[SecurityAlert]:
    """Retrieve an alert by its alert_id."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM alerts WHERE alert_id = ?",
            (alert_id,),
        ).fetchone()
        return _row_to_alert(row) if row else None
    finally:
        conn.close()


def update_alert_status(
    alert_id: str,
    status: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[SecurityAlert]:
    """Update an alert's lifecycle status (OPEN, ACKNOWLEDGED, RESOLVED)."""
    init_db(db_path)
    with transaction(db_path) as conn:
        conn.execute(
            "UPDATE alerts SET status = ? WHERE alert_id = ?",
            (status, alert_id),
        )
    return get_alert(alert_id, db_path=db_path)


def list_alerts(
    scenario_id: Optional[str] = None,
    status: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[SecurityAlert]:
    """List security alerts, optionally filtered by scenario_id and/or status."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if scenario_id is not None:
            clauses.append("scenario_id = ?")
            params.append(scenario_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM alerts {where_sql} ORDER BY id ASC",
            tuple(params),
        ).fetchall()
        return [_row_to_alert(row) for row in rows]
    finally:
        conn.close()


def get_frames_by_ids(
    frame_ids: list[int],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[FrameRecord]:
    """Retrieve multiple FrameRecord objects by their primary keys."""
    if not frame_ids:
        return []
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        placeholders = ",".join("?" for _ in frame_ids)
        rows = conn.execute(
            f"SELECT * FROM frames WHERE id IN ({placeholders}) ORDER BY frame_index ASC",
            tuple(frame_ids),
        ).fetchall()
        return [_row_to_frame(row) for row in rows]
    finally:
        conn.close()


def get_patrol_baselines(
    zone: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch configured patrol baseline rules for a zone."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM patrol_baseline WHERE zone = ? ORDER BY id ASC",
            (zone,),
        ).fetchall()
        return [
            {
                "id": row["id"],
                "zone": row["zone"],
                "day_of_week": row["day_of_week"],
                "hour_start": row["hour_start"],
                "hour_end": row["hour_end"],
                "allowed_categories": _deserialize_json(
                    row["allowed_categories_json"], []
                ),
                "max_dwell_sec": row["max_dwell_sec"],
                "baseline_notes": row["baseline_notes"],
            }
            for row in rows
        ]
    finally:
        conn.close()


def list_all_baselines(
    zone: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """List all configured patrol baselines, optionally filtered by zone."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        if zone:
            rows = conn.execute(
                "SELECT * FROM patrol_baseline WHERE zone = ? ORDER BY zone ASC, hour_start ASC",
                (zone,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM patrol_baseline ORDER BY zone ASC, hour_start ASC"
            ).fetchall()
        return [
            {
                "id": row["id"],
                "zone": row["zone"],
                "day_of_week": row["day_of_week"],
                "hour_start": row["hour_start"],
                "hour_end": row["hour_end"],
                "allowed_categories": _deserialize_json(
                    row["allowed_categories_json"], []
                ),
                "max_dwell_sec": row["max_dwell_sec"],
                "baseline_notes": row["baseline_notes"],
            }
            for row in rows
        ]
    finally:
        conn.close()


def upsert_patrol_baseline(
    zone: str,
    day_of_week: str,
    hour_start: int,
    hour_end: int,
    allowed_categories: list[str],
    max_dwell_sec: int = 0,
    baseline_notes: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create or update a patrol baseline for (zone, day_of_week, hour_start, hour_end)."""
    init_db(db_path)
    allowed_json = _serialize_json(allowed_categories)
    with transaction(db_path) as conn:
        existing = conn.execute(
            """
            SELECT id FROM patrol_baseline
            WHERE zone = ? AND day_of_week = ? AND hour_start = ? AND hour_end = ?
            """,
            (zone, day_of_week, hour_start, hour_end),
        ).fetchone()
        if existing:
            row_id = existing["id"]
            conn.execute(
                """
                UPDATE patrol_baseline
                SET allowed_categories_json = ?, max_dwell_sec = ?, baseline_notes = ?
                WHERE id = ?
                """,
                (allowed_json, max_dwell_sec, baseline_notes, row_id),
            )
        else:
            cursor = conn.execute(
                """
                INSERT INTO patrol_baseline (
                    zone, day_of_week, hour_start, hour_end,
                    allowed_categories_json, max_dwell_sec, baseline_notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    zone,
                    day_of_week,
                    hour_start,
                    hour_end,
                    allowed_json,
                    max_dwell_sec,
                    baseline_notes,
                ),
            )
            row_id = cursor.lastrowid
    return {
        "id": row_id,
        "zone": zone,
        "day_of_week": day_of_week,
        "hour_start": hour_start,
        "hour_end": hour_end,
        "allowed_categories": allowed_categories,
        "max_dwell_sec": max_dwell_sec,
        "baseline_notes": baseline_notes,
    }


_DEMO_TABLES_DELETE_ORDER = (
    "entity_observations",
    "events_log",
    "alerts",
    "telemetry",
    "frames",
    "entities",
    "scenarios",
    "patrol_baseline",
)


def reset_demo_data(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Clear runtime demo tables inside a transaction without altering schema."""
    init_db(db_path)
    cleared: dict[str, int] = {}
    with transaction(db_path) as conn:
        for table in _DEMO_TABLES_DELETE_ORDER:
            cur = conn.execute(f"DELETE FROM {table}")
            cleared[table] = int(cur.rowcount)

        seq_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_sequence'"
        ).fetchone()
        if seq_exists:
            placeholders = ",".join("?" for _ in _DEMO_TABLES_DELETE_ORDER)
            conn.execute(
                f"DELETE FROM sqlite_sequence WHERE name IN ({placeholders})",
                _DEMO_TABLES_DELETE_ORDER,
            )
    return cleared


def list_scenarios_db(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """List all scenarios persisted in SQLite."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, name, description, created_at FROM scenarios ORDER BY created_at ASC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_frame_by_id(
    frame_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[FrameRecord]:
    """Retrieve a single FrameRecord by its primary key id."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM frames WHERE id = ?",
            (frame_id,),
        ).fetchone()
        return _row_to_frame(row) if row else None
    finally:
        conn.close()


def query_frames(
    scenario_id: Optional[str] = None,
    zone: Optional[str] = None,
    category: Optional[str] = None,
    entity_id: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    state_source: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[FrameRecord]:
    """Query frames with optional filters for scenario, zone, category, entity, time, provenance."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if scenario_id:
            clauses.append("f.scenario_id = ?")
            params.append(scenario_id)
        if zone:
            clauses.append("f.zone = ?")
            params.append(zone)
        if start_ts:
            clauses.append("f.sim_timestamp >= ?")
            params.append(start_ts)
        if end_ts:
            clauses.append("f.sim_timestamp <= ?")
            params.append(end_ts)
        if state_source:
            clauses.append("f.state_source = ?")
            params.append(state_source)
        if entity_id:
            clauses.append(
                "EXISTS (SELECT 1 FROM entity_observations eo "
                "WHERE eo.frame_id = f.id AND eo.entity_id = ?)"
            )
            params.append(entity_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT f.* FROM frames f {where_sql} ORDER BY f.id DESC",
            tuple(params),
        ).fetchall()
        frames = [_row_to_frame(row) for row in rows]
        if category:
            frames = [
                fr
                for fr in frames
                if any(obj.category == category for obj in fr.objects)
            ]
        return frames
    finally:
        conn.close()


def list_all_entities(
    scenario_id: Optional[str] = None,
    category: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[EntityRecord]:
    """List entities across all or a specific scenario."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if scenario_id:
            clauses.append("scenario_id = ?")
            params.append(scenario_id)
        if category:
            clauses.append("category = ?")
            params.append(category)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM entities {where_sql} ORDER BY id DESC",
            tuple(params),
        ).fetchall()
        return [_row_to_entity(row) for row in rows]
    finally:
        conn.close()


def get_latest_telemetry(
    scenario_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[DroneTelemetry]:
    """Return the most recently recorded telemetry snapshot."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        if scenario_id:
            row = conn.execute(
                "SELECT * FROM telemetry WHERE scenario_id = ? ORDER BY id DESC LIMIT 1",
                (scenario_id,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM telemetry ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return DroneTelemetry(**dict(row)) if row else None
    finally:
        conn.close()


def get_dashboard_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Compute aggregate counts for the Mission Control overview."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        total_frames = conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
        total_entities = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        open_alerts = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE status = 'OPEN'"
        ).fetchone()[0]
        critical_alerts = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE severity = 'CRITICAL' AND status != 'RESOLVED'"
        ).fetchone()[0]
        processed_scenarios = conn.execute(
            "SELECT COUNT(DISTINCT scenario_id) FROM frames"
        ).fetchone()[0]
        return {
            "total_frames": int(total_frames),
            "total_entities": int(total_entities),
            "open_alerts": int(open_alerts),
            "critical_alerts": int(critical_alerts),
            "processed_scenarios": int(processed_scenarios),
        }
    finally:
        conn.close()


def insert_patrol_baseline(
    zone: str,
    day_of_week: str,
    hour_start: int,
    hour_end: int,
    allowed_categories: list[str],
    max_dwell_sec: int = 0,
    baseline_notes: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert a patrol activity baseline rule for a zone."""
    init_db(db_path)
    allowed_json = _serialize_json(allowed_categories)
    with transaction(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO patrol_baseline (
                zone, day_of_week, hour_start, hour_end,
                allowed_categories_json, max_dwell_sec, baseline_notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                zone,
                day_of_week,
                hour_start,
                hour_end,
                allowed_json,
                max_dwell_sec,
                baseline_notes,
            ),
        )
        row_id = cursor.lastrowid
    return {
        "id": row_id,
        "zone": zone,
        "day_of_week": day_of_week,
        "hour_start": hour_start,
        "hour_end": hour_end,
        "allowed_categories": allowed_categories,
        "max_dwell_sec": max_dwell_sec,
        "baseline_notes": baseline_notes,
    }


_DEMO_TABLES_DELETE_ORDER = (
    "entity_observations",
    "events_log",
    "alerts",
    "telemetry",
    "frames",
    "entities",
    "scenarios",
    "patrol_baseline",
)


def reset_demo_data(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Clear runtime demo tables inside a transaction without altering schema."""
    init_db(db_path)
    cleared: dict[str, int] = {}
    with transaction(db_path) as conn:
        for table in _DEMO_TABLES_DELETE_ORDER:
            cur = conn.execute(f"DELETE FROM {table}")
            cleared[table] = int(cur.rowcount)

        seq_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_sequence'"
        ).fetchone()
        if seq_exists:
            placeholders = ",".join("?" for _ in _DEMO_TABLES_DELETE_ORDER)
            conn.execute(
                f"DELETE FROM sqlite_sequence WHERE name IN ({placeholders})",
                _DEMO_TABLES_DELETE_ORDER,
            )
    return cleared
