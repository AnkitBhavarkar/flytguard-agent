"""Unit and integration tests for Azure OpenAI Vision and motion-gated pipeline."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import httpx
import numpy as np
from openai import APITimeoutError, AuthenticationError, RateLimitError
import pytest

from app.db import init_db, list_frames
from app.pipeline import ingest_text_scenario, process_video_file
from app.vision import (
    VisionAnalysisError,
    VisionConfig,
    VisionConfigurationError,
    analyze_frame_with_vision,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Provide an isolated temporary SQLite database."""
    db_file = tmp_path / "vision_test.db"
    init_db(db_file)
    return db_file


def _create_sample_image(path: Path) -> Path:
    """Create a small valid JPEG image for testing."""
    img = np.zeros((80, 120, 3), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (60, 60), (200, 100, 50), -1)
    cv2.imwrite(str(path), img)
    return path


def _create_synthetic_mp4(video_path: Path, fps: int = 5) -> Path:
    """Create a 6s MP4: frame 0s (initial), 2s (static), 4s (motion)."""
    width, height = 160, 120
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))
    assert writer.isOpened()
    try:
        static_frame = np.zeros((height, width, 3), dtype=np.uint8)
        motion_frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(motion_frame, (20, 20), (140, 100), (255, 255, 255), -1)
        for idx in range(fps * 6):
            writer.write(static_frame if idx < fps * 4 else motion_frame)
    finally:
        writer.release()
    return video_path


def _make_mock_openai_client(content: str) -> MagicMock:
    """Create a mocked AzureOpenAI client returning the given message content."""
    client = MagicMock()
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return client


def _valid_vision_json(zone: str = "Garage") -> str:
    """Return a valid structured JSON string matching VisionAnalysisResult."""
    return json.dumps(
        {
            "objects": [
                {
                    "category": "vehicle",
                    "canonical_description": "blue Ford F150 pickup truck",
                    "color": "blue",
                    "object_type": "Ford F150",
                    "confidence": 0.93,
                }
            ],
            "category": "vehicle",
            "description": "A blue Ford F150 pickup truck is parked in the garage.",
            "confidence": 0.93,
            "activity": "parked",
            "zone": zone,
            "risk_indicators": [],
            "reasoning_summary": "Vehicle clearly visible in bay with no perimeter breach.",
        }
    )


def _valid_config() -> VisionConfig:
    """Return a non-secret test VisionConfig."""
    return VisionConfig(
        endpoint="https://example.openai.azure.com/",
        api_key="test-placeholder-key",
        api_version="2024-08-01-preview",
        vision_deployment="gpt-4o-mini",
        mock_mode=False,
        timeout_sec=5.0,
        max_retries=1,
        retry_backoff_sec=0.0,
    )


def test_mock_vision_response_validation(tmp_path: Path) -> None:
    """Verify explicit mock mode never claims real AI analysis."""
    img = _create_sample_image(tmp_path / "frame.jpg")
    result = analyze_frame_with_vision(
        image=img,
        sim_timestamp="09:15:00",
        zone="Garage",
        use_mock=True,
    )
    assert result.state_source == "mock_vision"
    assert result.vlm_called is False
    assert result.zone == "Garage"
    assert "mock" in result.description.lower()


def test_correct_structured_output_from_mocked_azure(tmp_path: Path) -> None:
    """Verify valid Azure OpenAI JSON output parses into VisionAnalysisResult."""
    img = _create_sample_image(tmp_path / "frame.jpg")
    client = _make_mock_openai_client(_valid_vision_json("Garage"))

    result = analyze_frame_with_vision(
        image=img,
        sim_timestamp="09:15:00",
        zone="Garage",
        config=_valid_config(),
        client=client,
        use_mock=False,
    )
    assert result.state_source == "visual_ai"
    assert result.vlm_called is True
    assert result.category == "vehicle"
    assert len(result.objects) == 1
    assert result.objects[0].identity_source == "visual_ai"
    assert result.objects[0].object_type == "Ford F150"
    assert client.chat.completions.create.call_count == 1


def test_invalid_model_response_raises_vision_error(tmp_path: Path) -> None:
    """Verify invalid JSON or invalid schema raises VisionAnalysisError."""
    img = _create_sample_image(tmp_path / "frame.jpg")

    bad_json_client = _make_mock_openai_client("not valid json {{{")
    with pytest.raises(VisionAnalysisError, match="Invalid Vision model response"):
        analyze_frame_with_vision(
            image=img,
            sim_timestamp="09:15:00",
            zone="Garage",
            config=_valid_config(),
            client=bad_json_client,
            use_mock=False,
        )

    bad_schema_client = _make_mock_openai_client(
        json.dumps({"category": "invalid_cat", "confidence": 2.5})
    )
    with pytest.raises(VisionAnalysisError):
        analyze_frame_with_vision(
            image=img,
            sim_timestamp="09:15:00",
            zone="Garage",
            config=_valid_config(),
            client=bad_schema_client,
            use_mock=False,
        )


def test_azure_api_failure_retries_and_auth_error(tmp_path: Path) -> None:
    """Verify transient errors retry up to max_retries and auth errors fail fast."""
    img = _create_sample_image(tmp_path / "frame.jpg")
    req = httpx.Request("POST", "https://example.openai.azure.com/")
    resp = httpx.Response(429, request=req)

    # RateLimitError retries once (max_retries=1 -> 2 total attempts)
    rate_client = MagicMock()
    rate_client.chat.completions.create.side_effect = RateLimitError(
        "rate limited", response=resp, body=None
    )
    with pytest.raises(VisionAnalysisError, match="failed after 2 attempts"):
        analyze_frame_with_vision(
            image=img,
            sim_timestamp="09:15:00",
            zone="Garage",
            config=_valid_config(),
            client=rate_client,
            use_mock=False,
        )
    assert rate_client.chat.completions.create.call_count == 2

    # AuthenticationError fails immediately without retry
    auth_resp = httpx.Response(401, request=req)
    auth_client = MagicMock()
    auth_client.chat.completions.create.side_effect = AuthenticationError(
        "bad key", response=auth_resp, body=None
    )
    with pytest.raises(VisionAnalysisError, match="AuthenticationError"):
        analyze_frame_with_vision(
            image=img,
            sim_timestamp="09:15:00",
            zone="Garage",
            config=_valid_config(),
            client=auth_client,
            use_mock=False,
        )
    assert auth_client.chat.completions.create.call_count == 1


def test_missing_configuration_raises_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing Azure env vars raise VisionConfigurationError when not in mock mode."""
    img = _create_sample_image(tmp_path / "frame.jpg")
    for var in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_VISION_DEPLOYMENT",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FLYTGUARD_VISION_MOCK", "false")

    cfg = VisionConfig.from_env(load_env_file=False)
    with pytest.raises(VisionConfigurationError, match="Missing required Azure OpenAI"):
        analyze_frame_with_vision(
            image=img,
            sim_timestamp="09:15:00",
            zone="Garage",
            config=cfg,
            use_mock=False,
        )


def test_motion_gated_vision_skips_static_frames(
    tmp_path: Path, temp_db: Path
) -> None:
    """Verify motion frames call Vision, while static frames skip Vision and carry forward."""
    video_path = _create_synthetic_mp4(tmp_path / "patrol.mp4", fps=5)
    client = _make_mock_openai_client(_valid_vision_json("Main Gate"))

    frames = process_video_file(
        video_path=video_path,
        scenario_id="vis-gated",
        sample_interval_sec=2.0,
        motion_threshold=0.05,
        thumbnails_dir=tmp_path / "thumbs",
        db_path=temp_db,
        enable_vision=True,
        use_mock_vision=False,
        vision_config=_valid_config(),
        vision_client=client,
    )

    assert len(frames) == 3
    # Frame 0 (motion) -> visual_ai, vlm_called=True
    assert frames[0].state_source == "visual_ai"
    assert frames[0].vlm_called is True
    assert len(frames[0].objects) == 1

    # Frame 1 (static) -> motion_skipped, vlm_called=False, carried forward
    assert frames[1].state_source == "motion_skipped"
    assert frames[1].vlm_called is False
    assert "Ford F150" in frames[1].raw_description

    # Frame 2 (motion) -> visual_ai, vlm_called=True
    assert frames[2].state_source == "visual_ai"
    assert frames[2].vlm_called is True

    # Vision API called exactly twice (frame 0 and frame 2), never for static frame 1
    assert client.chat.completions.create.call_count == 2


def test_failed_vision_call_preserves_indexed_frame(
    tmp_path: Path, temp_db: Path
) -> None:
    """Verify Vision failure does not lose or delete the indexed frame in SQLite."""
    video_path = _create_synthetic_mp4(tmp_path / "patrol_fail.mp4", fps=5)
    req = httpx.Request("POST", "https://example.openai.azure.com/")

    failing_client = MagicMock()
    failing_client.chat.completions.create.side_effect = APITimeoutError(request=req)

    frames = process_video_file(
        video_path=video_path,
        scenario_id="vis-fail",
        sample_interval_sec=2.0,
        motion_threshold=0.05,
        thumbnails_dir=tmp_path / "thumbs",
        db_path=temp_db,
        enable_vision=True,
        use_mock_vision=False,
        vision_config=_valid_config(),
        vision_client=failing_client,
    )

    assert len(frames) == 3
    assert frames[0].state_source == "vision_failed"
    assert frames[0].vlm_called is False
    assert frames[1].state_source == "motion_skipped"
    assert frames[2].state_source == "vision_failed"

    db_frames = list_frames("vis-fail", db_path=temp_db)
    assert len(db_frames) == 3


def test_provenance_distinguishes_simulated_and_real_video_frames(
    tmp_path: Path, temp_db: Path
) -> None:
    """Verify real video frames are never labeled 'simulated', unlike text scenarios."""
    video_path = _create_synthetic_mp4(tmp_path / "real_vid.mp4", fps=5)
    real_frames = process_video_file(
        video_path=video_path,
        scenario_id="real-vid",
        thumbnails_dir=tmp_path / "thumbs",
        db_path=temp_db,
        enable_vision=False,
    )
    assert all(f.state_source != "simulated" for f in real_frames)
    assert real_frames[0].state_source == "pending_vision"

    sim_frames = ingest_text_scenario(
        Path("data/scenarios/scenario_1_repeat_vehicle.json"),
        db_path=temp_db,
    )
    assert sim_frames[0].state_source == "simulated"
    assert sim_frames[1].state_source == "motion_skipped"
