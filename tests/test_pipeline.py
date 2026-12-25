"""Unit and integration tests for the video processing and telemetry pipeline."""

from pathlib import Path

import cv2
import numpy as np
from pydantic import ValidationError
import pytest

from app.db import init_db, list_frames, list_telemetry
from app.models import DetectedEntity, FrameAnalysis
from app.pipeline import (
    VideoProcessingError,
    apply_motion_gating,
    calculate_motion_score,
    generate_simulated_telemetry,
    ingest_text_scenario,
    process_video_file,
    synchronize_telemetry,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Provide an isolated temporary SQLite database."""
    db_file = tmp_path / "pipeline_test.db"
    init_db(db_file)
    return db_file


def _create_synthetic_mp4(video_path: Path, fps: int = 5) -> Path:
    """Generate a deterministic 6-second MP4:
    - 0s..2s (frames 0..9): static dark background
    - 2s..4s (frames 10..19): static dark background (same as frame 0 -> static at 2s)
    - 4s..6s (frames 20..29): large bright white rectangle (motion at 4s)
    """
    width, height = 160, 120
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))
    assert writer.isOpened(), "Failed to initialize synthetic VideoWriter"

    try:
        static_frame = np.zeros((height, width, 3), dtype=np.uint8)
        motion_frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(motion_frame, (20, 20), (140, 100), (255, 255, 255), -1)

        for idx in range(fps * 6):
            if idx < fps * 4:
                writer.write(static_frame)
            else:
                writer.write(motion_frame)
    finally:
        writer.release()

    return video_path


def test_telemetry_validation() -> None:
    """Verify valid simulated telemetry and Pydantic rejection of invalid values."""
    valid = generate_simulated_telemetry(
        scenario_id="scen-tel",
        sim_timestamp="09:15:00",
        zone="Garage",
        battery_pct=85,
        altitude_m=15.0,
    )
    assert valid.battery_pct == 85
    assert valid.zone == "Garage"

    with pytest.raises(ValidationError):
        generate_simulated_telemetry(
            scenario_id="scen-tel",
            sim_timestamp="09:15:00",
            battery_pct=120,
        )

    with pytest.raises(ValidationError):
        generate_simulated_telemetry(
            scenario_id="scen-tel",
            sim_timestamp="09:15:00",
            altitude_m=-5.0,
        )


def test_motion_score_calculation() -> None:
    """Verify motion score is 0 for identical frames and high for changed frames."""
    frame_a = np.zeros((120, 160, 3), dtype=np.uint8)
    frame_b = frame_a.copy()
    frame_c = frame_a.copy()
    cv2.rectangle(frame_c, (20, 20), (140, 100), (255, 255, 255), -1)

    initial_score, blur_a = calculate_motion_score(None, frame_a)
    assert initial_score == 1.0

    static_score, blur_b = calculate_motion_score(blur_a, frame_b)
    assert static_score == 0.0

    motion_score, _ = calculate_motion_score(blur_b, frame_c)
    assert motion_score > 0.20


def test_motion_gating_and_carry_forward_state() -> None:
    """Verify motion_skipped frames carry forward state without claiming AI analysis."""
    prev = FrameAnalysis(
        raw_description="Blue Ford F150 parked at Garage.",
        objects=[
            DetectedEntity(
                category="vehicle",
                canonical_description="blue Ford F150",
                color="blue",
                object_type="Ford F150",
                confidence=0.95,
                identity_source="simulated",
            )
        ],
        vlm_called=False,
        state_source="simulated",
        motion_score=0.45,
    )

    skipped = apply_motion_gating(
        motion_score=0.01,
        motion_threshold=0.05,
        previous_state=prev,
    )
    assert skipped.requires_visual_analysis is False
    assert skipped.analysis.vlm_called is False
    assert skipped.analysis.state_source == "motion_skipped"
    assert skipped.analysis.raw_description == "Blue Ford F150 parked at Garage."
    assert len(skipped.analysis.objects) == 1

    active = apply_motion_gating(
        motion_score=0.30,
        motion_threshold=0.05,
        previous_state=prev,
        active_description="New vehicle entering Garage.",
        active_objects=[],
        active_state_source="simulated",
    )
    assert active.requires_visual_analysis is True
    assert active.analysis.vlm_called is False
    assert active.analysis.state_source == "simulated"
    assert active.analysis.raw_description == "New vehicle entering Garage."


def test_video_extraction_indexing_and_telemetry_sync(
    tmp_path: Path, temp_db: Path
) -> None:
    """Verify MP4 extraction, thumbnails, motion gating, DB indexing, and telemetry sync."""
    video_path = _create_synthetic_mp4(tmp_path / "patrol.mp4", fps=5)
    thumbs_dir = tmp_path / "thumbnails"

    telemetry_stream = [
        generate_simulated_telemetry(
            scenario_id="vid-scen",
            sim_timestamp="09:00:00",
            zone="Main Gate",
            battery_pct=95,
        ),
        generate_simulated_telemetry(
            scenario_id="vid-scen",
            sim_timestamp="09:00:02",
            zone="Main Gate",
            battery_pct=94,
        ),
        generate_simulated_telemetry(
            scenario_id="vid-scen",
            sim_timestamp="09:00:04",
            zone="Garage",
            battery_pct=92,
        ),
    ]

    # Quick direct sync check
    synced = synchronize_telemetry("09:00:04", telemetry_stream)
    assert synced.zone == "Garage"
    assert synced.battery_pct == 92

    frames = process_video_file(
        video_path=video_path,
        scenario_id="vid-scen",
        sample_interval_sec=2.0,
        motion_threshold=0.05,
        start_timestamp="09:00:00",
        telemetry_stream=telemetry_stream,
        thumbnails_dir=thumbs_dir,
        db_path=temp_db,
    )

    # 6s video at 2s interval -> 3 extracted frames (0s, 2s, 4s)
    assert len(frames) == 3
    assert [f.sim_timestamp for f in frames] == ["09:00:00", "09:00:02", "09:00:04"]
    assert [f.battery_pct for f in frames] == [95, 94, 92]
    assert [f.zone for f in frames] == ["Main Gate", "Main Gate", "Garage"]

    # Frame 0: initial keyframe (motion=1.0 -> pending_vision when Vision disabled)
    # Frame 1: static (motion < 0.05 -> motion_skipped, carried forward)
    # Frame 2: white rectangle appeared (motion > 0.05 -> pending_vision)
    assert frames[0].state_source == "pending_vision"
    assert frames[1].state_source == "motion_skipped"
    assert frames[2].state_source == "pending_vision"
    assert all(f.vlm_called is False for f in frames)

    # All thumbnails exist
    for frame in frames:
        assert frame.thumbnail_path is not None
        assert Path(frame.thumbnail_path).exists()

    # Every frame (including motion_skipped) is persisted in SQLite
    db_frames = list_frames("vid-scen", db_path=temp_db)
    assert len(db_frames) == 3
    assert len(list_telemetry("vid-scen", db_path=temp_db)) == 3


def test_text_based_scenarios_ingestion(temp_db: Path) -> None:
    """Verify all three JSON scenarios ingest cleanly with expected provenance."""
    scenarios_dir = Path("data/scenarios")

    s1_frames = ingest_text_scenario(
        scenarios_dir / "scenario_1_repeat_vehicle.json", db_path=temp_db
    )
    assert len(s1_frames) == 3
    assert s1_frames[0].sim_timestamp == "09:15:00"
    assert s1_frames[0].state_source == "simulated"
    assert s1_frames[1].state_source == "motion_skipped"
    # Carried forward description from frame 0
    assert "Ford F150" in s1_frames[1].raw_description
    assert s1_frames[2].sim_timestamp == "14:30:00"
    assert s1_frames[2].state_source == "simulated"

    s2_frames = ingest_text_scenario(
        scenarios_dir / "scenario_2_midnight_loitering.json", db_path=temp_db
    )
    assert len(s2_frames) == 2
    assert s2_frames[1].sim_timestamp == "00:01:00"
    assert s2_frames[1].zone == "Main Gate"
    assert s2_frames[1].battery_pct == 92
    assert s2_frames[1].dock_state == "DOCKED_WATCH"
    assert s2_frames[1].objects[0].category == "person"

    s3_frames = ingest_text_scenario(
        scenarios_dir / "scenario_3_baseline_anomaly.json", db_path=temp_db
    )
    assert len(s3_frames) == 2
    assert s3_frames[1].sim_timestamp == "11:15:00"
    assert s3_frames[1].zone == "Generator Yard"
    assert len(s3_frames[1].objects) == 2


def test_missing_or_invalid_video_handling(tmp_path: Path, temp_db: Path) -> None:
    """Verify missing and unreadable video files raise VideoProcessingError gracefully."""
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(VideoProcessingError, match="not found"):
        process_video_file(missing, scenario_id="err-1", db_path=temp_db)

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a valid mp4 file")
    with pytest.raises(VideoProcessingError):
        process_video_file(corrupt, scenario_id="err-2", db_path=temp_db)
