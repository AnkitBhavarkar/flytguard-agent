"""Video processing, simulated telemetry, and motion-gating pipeline for FlytGuard AI."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from app.alerts import (
    AlertConfig,
    evaluate_frame_alerts,
    is_genuine_observation,
)
from app.db import (
    DEFAULT_DB_PATH,
    get_scenario,
    init_db,
    insert_event_log,
    insert_frame,
    insert_scenario,
    insert_telemetry,
)
from app.entity_memory import (
    DEFAULT_SIMILARITY_THRESHOLD,
    EmbeddingConfig,
    match_or_register_entity,
)
from app.models import (
    DetectedEntity,
    DroneTelemetry,
    FrameAnalysis,
    FrameRecord,
    StateSource,
)
from app.vision import (
    VisionAnalysisError,
    VisionConfig,
    VisionConfigurationError,
    analyze_frame_with_vision,
)

logger = logging.getLogger(__name__)


DEFAULT_SAMPLE_INTERVAL_SEC = 2.0
DEFAULT_MOTION_THRESHOLD = 0.05
DEFAULT_THUMBNAILS_DIR = Path("data/thumbnails")


class VideoProcessingError(Exception):
    """Raised when a video file is missing, unreadable, or invalid."""


@dataclass
class MotionGateResult:
    """Outcome of motion gating for a single frame."""

    requires_visual_analysis: bool
    analysis: FrameAnalysis


def _add_seconds_to_hms(base_hms: str, offset_sec: float) -> str:
    """Add fractional seconds to an HH:MM:SS timestamp string."""
    base_dt = datetime.strptime(base_hms, "%H:%M:%S")
    target_dt = base_dt + timedelta(seconds=offset_sec)
    return target_dt.strftime("%H:%M:%S")


def _hms_to_seconds(hms: str) -> int:
    """Convert an HH:MM:SS timestamp string to seconds since midnight."""
    parts = [int(p) for p in hms.split(":")]
    if len(parts) != 3:
        raise ValueError(f"Invalid HH:MM:SS timestamp: {hms}")
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def generate_simulated_telemetry(
    scenario_id: str,
    sim_timestamp: str,
    zone: str = "Main Gate",
    latitude: float = 18.5204,
    longitude: float = 73.8567,
    altitude_m: float = 15.0,
    gimbal_yaw: float = 90.0,
    battery_pct: int = 90,
    dock_state: str = "AIRBORNE_PATROL",
) -> DroneTelemetry:
    """Create and validate a simulated DroneTelemetry snapshot."""
    return DroneTelemetry(
        scenario_id=scenario_id,
        sim_timestamp=sim_timestamp,
        latitude=latitude,
        longitude=longitude,
        altitude_m=altitude_m,
        gimbal_yaw=gimbal_yaw,
        battery_pct=battery_pct,
        dock_state=dock_state,
        zone=zone,
    )


def synchronize_telemetry(
    sim_timestamp: str,
    telemetry_stream: list[DroneTelemetry],
) -> DroneTelemetry:
    """Return the telemetry snapshot closest in time to sim_timestamp."""
    if not telemetry_stream:
        raise ValueError("telemetry_stream must not be empty")
    target_sec = _hms_to_seconds(sim_timestamp)
    return min(
        telemetry_stream,
        key=lambda t: abs(_hms_to_seconds(t.sim_timestamp) - target_sec),
    )


def calculate_motion_score(
    prev_gray_blur: Optional[np.ndarray],
    curr_frame: np.ndarray,
    pixel_diff_threshold: int = 25,
) -> tuple[float, np.ndarray]:
    """Compute normalized motion score [0.0, 1.0] via grayscale, GaussianBlur, and absdiff.

    Returns (motion_score, curr_gray_blur) so the caller can reuse the blurred
    grayscale frame for the next step.
    """
    gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    curr_blur = cv2.GaussianBlur(gray, (21, 21), 0)

    if prev_gray_blur is None:
        return 1.0, curr_blur

    frame_delta = cv2.absdiff(prev_gray_blur, curr_blur)
    _, thresh = cv2.threshold(frame_delta, pixel_diff_threshold, 255, cv2.THRESH_BINARY)
    changed_pixels = int(np.count_nonzero(thresh))
    total_pixels = int(thresh.size)
    score = changed_pixels / total_pixels if total_pixels > 0 else 0.0
    return round(float(score), 6), curr_blur


def apply_motion_gating(
    motion_score: float,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    previous_state: Optional[FrameAnalysis] = None,
    active_description: str = "",
    active_objects: Optional[list[DetectedEntity]] = None,
    active_state_source: StateSource = "simulated",
) -> MotionGateResult:
    """Apply motion gating to decide whether a frame needs visual analysis.

    Frames below the threshold copy forward the previous known scene state and
    are explicitly marked with state_source='motion_skipped' and vlm_called=False.
    """
    if motion_score >= motion_threshold:
        analysis = FrameAnalysis(
            raw_description=active_description,
            objects=list(active_objects or []),
            vlm_called=False,
            state_source=active_state_source,
            motion_score=motion_score,
        )
        return MotionGateResult(requires_visual_analysis=True, analysis=analysis)

    carried_desc = previous_state.raw_description if previous_state else ""
    carried_objs = list(previous_state.objects) if previous_state else []
    analysis = FrameAnalysis(
        raw_description=carried_desc,
        objects=carried_objs,
        vlm_called=False,
        state_source="motion_skipped",
        motion_score=motion_score,
    )
    return MotionGateResult(requires_visual_analysis=False, analysis=analysis)


def _save_thumbnail(
    frame: np.ndarray,
    scenario_id: str,
    frame_index: int,
    thumbnails_dir: Path,
) -> str:
    """Save a JPEG thumbnail for an extracted frame and return its path string."""
    target_dir = thumbnails_dir / scenario_id
    target_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = target_dir / f"frame_{frame_index:04d}.jpg"
    cv2.imwrite(str(thumb_path), frame)
    return str(thumb_path)


def _ensure_scenario_exists(
    scenario_id: str,
    name: str,
    description: str,
    db_path: Path | str,
) -> None:
    """Insert the scenario if it does not already exist."""
    if get_scenario(scenario_id, db_path=db_path) is None:
        insert_scenario(
            scenario_id=scenario_id,
            name=name,
            description=description,
            db_path=db_path,
        )


def _process_frame_entities(
    persisted: FrameRecord,
    enable_entity_memory: bool,
    similarity_threshold: float,
    embedding_config: Optional[EmbeddingConfig],
    embedding_client: Optional[Any],
    use_mock_embeddings: Optional[bool],
    db_path: Path | str,
) -> list[str]:
    """Run entity matching only for genuine new observations (never motion_skipped)."""
    if not enable_entity_memory:
        return []
    if persisted.state_source not in {"visual_ai", "mock_vision", "simulated"}:
        return []
    if not persisted.objects:
        return []

    matched_ids: list[str] = []
    for detected in persisted.objects:
        try:
            res = match_or_register_entity(
                scenario_id=persisted.scenario_id,
                detected=detected,
                sim_timestamp=persisted.sim_timestamp,
                zone=persisted.zone,
                frame_id=persisted.id,
                similarity_threshold=similarity_threshold,
                embedding_config=embedding_config,
                embedding_client=embedding_client,
                use_mock_embeddings=use_mock_embeddings,
                db_path=db_path,
            )
            matched_ids.append(res.entity_id)
        except Exception as exc:
            logger.warning(
                "Entity matching failed for scenario=%s frame=%d: %s",
                persisted.scenario_id,
                persisted.frame_index,
                exc,
            )
    return matched_ids


def _process_frame_alerts(
    persisted: FrameRecord,
    telemetry: DroneTelemetry,
    entity_ids: list[str],
    enable_alerts: bool,
    alert_config: Optional[AlertConfig],
    db_path: Path | str,
) -> None:
    """Evaluate deterministic security rules only for genuine observations."""
    if not enable_alerts or not is_genuine_observation(persisted):
        return
    try:
        evaluate_frame_alerts(
            frame=persisted,
            config=alert_config,
            telemetry=telemetry,
            entity_ids=entity_ids,
            db_path=db_path,
        )
    except Exception as exc:
        logger.warning(
            "Alert evaluation failed for scenario=%s frame=%d: %s",
            persisted.scenario_id,
            persisted.frame_index,
            exc,
        )


def process_video_file(
    video_path: Path | str,
    scenario_id: str,
    scenario_name: Optional[str] = None,
    scenario_description: str = "",
    sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    start_timestamp: str = "09:00:00",
    telemetry_stream: Optional[list[DroneTelemetry]] = None,
    default_zone: str = "Main Gate",
    thumbnails_dir: Path | str = DEFAULT_THUMBNAILS_DIR,
    db_path: Path | str = DEFAULT_DB_PATH,
    enable_vision: bool = False,
    use_mock_vision: Optional[bool] = None,
    vision_config: Optional[VisionConfig] = None,
    vision_client: Optional[Any] = None,
    enable_entity_memory: bool = False,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    embedding_config: Optional[EmbeddingConfig] = None,
    embedding_client: Optional[Any] = None,
    use_mock_embeddings: Optional[bool] = None,
    enable_alerts: bool = False,
    alert_config: Optional[AlertConfig] = None,
) -> list[FrameRecord]:
    """Extract frames from an MP4 video, apply motion gating, and persist all frames."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoProcessingError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoProcessingError(f"Unable to open video file: {path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 1.0
        frame_step = max(1, int(round(fps * sample_interval_sec)))

        init_db(db_path)
        _ensure_scenario_exists(
            scenario_id=scenario_id,
            name=scenario_name or scenario_id,
            description=scenario_description,
            db_path=db_path,
        )

        saved_frames: list[FrameRecord] = []
        prev_blur: Optional[np.ndarray] = None
        previous_state: Optional[FrameAnalysis] = None
        raw_idx = 0
        extracted_idx = 0
        thumb_root = Path(thumbnails_dir)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if raw_idx % frame_step == 0:
                offset_sec = raw_idx / fps
                sim_ts = _add_seconds_to_hms(start_timestamp, offset_sec)

                if telemetry_stream:
                    tel = synchronize_telemetry(sim_ts, telemetry_stream)
                    tel = tel.model_copy(update={"sim_timestamp": sim_ts})
                else:
                    tel = generate_simulated_telemetry(
                        scenario_id=scenario_id,
                        sim_timestamp=sim_ts,
                        zone=default_zone,
                    )

                motion_score, prev_blur = calculate_motion_score(prev_blur, frame)
                thumb_path = _save_thumbnail(frame, scenario_id, extracted_idx, thumb_root)

                gate = apply_motion_gating(
                    motion_score=motion_score,
                    motion_threshold=motion_threshold,
                    previous_state=previous_state,
                    active_description=(
                        f"Motion detected at {tel.zone} ({sim_ts}); awaiting AI vision analysis."
                    ),
                    active_objects=[],
                    active_state_source="pending_vision",
                )

                analysis = gate.analysis
                if gate.requires_visual_analysis and enable_vision:
                    try:
                        vision_res = analyze_frame_with_vision(
                            image=thumb_path,
                            sim_timestamp=sim_ts,
                            zone=tel.zone,
                            telemetry=tel,
                            config=vision_config,
                            client=vision_client,
                            use_mock=use_mock_vision,
                        )
                        analysis = FrameAnalysis(
                            raw_description=vision_res.description,
                            objects=vision_res.objects,
                            vlm_called=vision_res.vlm_called,
                            state_source=vision_res.state_source,
                            motion_score=motion_score,
                        )
                        previous_state = analysis
                    except (VisionAnalysisError, VisionConfigurationError) as exc:
                        logger.warning(
                            "Vision analysis failed for scenario=%s frame=%d: %s",
                            scenario_id,
                            extracted_idx,
                            exc,
                        )
                        analysis = FrameAnalysis(
                            raw_description=(
                                f"Vision analysis unavailable at {tel.zone} ({sim_ts}); "
                                "frame indexed without AI analysis."
                            ),
                            objects=[],
                            vlm_called=False,
                            state_source="vision_failed",
                            motion_score=motion_score,
                        )
                elif gate.requires_visual_analysis:
                    previous_state = analysis

                record = FrameRecord(
                    scenario_id=scenario_id,
                    frame_index=extracted_idx,
                    sim_timestamp=sim_ts,
                    zone=tel.zone,
                    altitude_m=tel.altitude_m,
                    gimbal_yaw=tel.gimbal_yaw,
                    battery_pct=tel.battery_pct,
                    dock_state=tel.dock_state,
                    motion_score=motion_score,
                    vlm_called=analysis.vlm_called,
                    state_source=analysis.state_source,
                    raw_description=analysis.raw_description,
                    objects=analysis.objects,
                    thumbnail_path=thumb_path,
                )
                persisted = insert_frame(record, db_path=db_path)
                insert_telemetry(tel, db_path=db_path)
                insert_event_log(
                    scenario_id=scenario_id,
                    frame_id=persisted.id,
                    sim_timestamp=sim_ts,
                    zone=tel.zone,
                    category="unknown",
                    log_message=(
                        f"Frame {extracted_idx} indexed "
                        f"(motion={motion_score:.4f}, source={persisted.state_source})."
                    ),
                    db_path=db_path,
                )
                entity_ids = _process_frame_entities(
                    persisted=persisted,
                    enable_entity_memory=enable_entity_memory,
                    similarity_threshold=similarity_threshold,
                    embedding_config=embedding_config,
                    embedding_client=embedding_client,
                    use_mock_embeddings=use_mock_embeddings,
                    db_path=db_path,
                )
                _process_frame_alerts(
                    persisted=persisted,
                    telemetry=tel,
                    entity_ids=entity_ids,
                    enable_alerts=enable_alerts,
                    alert_config=alert_config,
                    db_path=db_path,
                )
                saved_frames.append(persisted)
                extracted_idx += 1

            raw_idx += 1

        if extracted_idx == 0:
            raise VideoProcessingError(f"Video contains no readable frames: {path}")

        return saved_frames
    finally:
        cap.release()


def ingest_text_scenario(
    scenario_path: Path | str,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    db_path: Path | str = DEFAULT_DB_PATH,
    enable_entity_memory: bool = False,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    embedding_config: Optional[EmbeddingConfig] = None,
    embedding_client: Optional[Any] = None,
    use_mock_embeddings: Optional[bool] = None,
    enable_alerts: bool = False,
    alert_config: Optional[AlertConfig] = None,
) -> list[FrameRecord]:
    """Ingest a deterministic JSON text-based scenario into SQLite."""
    path = Path(scenario_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Scenario file not found: {path}")

    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    scenario_id = payload["scenario_id"]
    scenario_name = payload.get("name", scenario_id)
    scenario_desc = payload.get("description", "")

    init_db(db_path)
    _ensure_scenario_exists(
        scenario_id=scenario_id,
        name=scenario_name,
        description=scenario_desc,
        db_path=db_path,
    )

    saved_frames: list[FrameRecord] = []
    previous_state: Optional[FrameAnalysis] = None

    for item in payload.get("frames", []):
        tel_raw = item["telemetry"]
        tel = DroneTelemetry(
            scenario_id=scenario_id,
            sim_timestamp=item["sim_timestamp"],
            latitude=tel_raw["latitude"],
            longitude=tel_raw["longitude"],
            altitude_m=tel_raw["altitude_m"],
            gimbal_yaw=tel_raw["gimbal_yaw"],
            battery_pct=tel_raw["battery_pct"],
            dock_state=tel_raw["dock_state"],
            zone=tel_raw.get("zone", item["zone"]),
        )
        sim_objects = [
            DetectedEntity(**obj) for obj in item.get("simulated_objects", [])
        ]
        motion_score = float(item.get("motion_score", 0.0))

        gate = apply_motion_gating(
            motion_score=motion_score,
            motion_threshold=motion_threshold,
            previous_state=previous_state,
            active_description=item.get("frame_description", ""),
            active_objects=sim_objects,
            active_state_source="simulated",
        )
        if gate.requires_visual_analysis:
            previous_state = gate.analysis

        record = FrameRecord(
            scenario_id=scenario_id,
            frame_index=item["frame_index"],
            sim_timestamp=item["sim_timestamp"],
            zone=item["zone"],
            altitude_m=tel.altitude_m,
            gimbal_yaw=tel.gimbal_yaw,
            battery_pct=tel.battery_pct,
            dock_state=tel.dock_state,
            motion_score=motion_score,
            vlm_called=gate.analysis.vlm_called,
            state_source=gate.analysis.state_source,
            raw_description=gate.analysis.raw_description,
            objects=gate.analysis.objects,
            thumbnail_path=item.get("thumbnail_path"),
        )
        persisted = insert_frame(record, db_path=db_path)
        insert_telemetry(tel, db_path=db_path)
        primary_category = (
            persisted.objects[0].category if persisted.objects else "unknown"
        )
        insert_event_log(
            scenario_id=scenario_id,
            frame_id=persisted.id,
            sim_timestamp=persisted.sim_timestamp,
            zone=persisted.zone,
            category=primary_category,
            log_message=(
                f"Simulated frame {persisted.frame_index} indexed "
                f"(source={persisted.state_source})."
            ),
            db_path=db_path,
        )
        entity_ids = _process_frame_entities(
            persisted=persisted,
            enable_entity_memory=enable_entity_memory,
            similarity_threshold=similarity_threshold,
            embedding_config=embedding_config,
            embedding_client=embedding_client,
            use_mock_embeddings=use_mock_embeddings,
            db_path=db_path,
        )
        _process_frame_alerts(
            persisted=persisted,
            telemetry=tel,
            entity_ids=entity_ids,
            enable_alerts=enable_alerts,
            alert_config=alert_config,
            db_path=db_path,
        )
        saved_frames.append(persisted)

    return saved_frames
