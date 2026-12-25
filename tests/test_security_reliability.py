"""Security and reliability regression tests for FlytGuard AI."""

from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.main import _create_app
from app.vision import VisionConfig, analyze_frame_with_vision


def test_cors_allows_configured_origin_and_blocks_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CORS restricts origins to configured values."""
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://127.0.0.1:8000")
    app = _create_app(
        db_path=tmp_path / "cors.db",
        scenarios_dir=Path("data/scenarios"),
        thumbnails_dir=tmp_path / "thumbs",
    )
    with TestClient(app) as tc:
        ok = tc.get("/api/health", headers={"Origin": "http://127.0.0.1:8000"})
        assert ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

        blocked = tc.get("/api/health", headers={"Origin": "https://evil.example.com"})
        assert blocked.headers.get("access-control-allow-origin") is None


def test_concurrent_api_requests_succeed_without_db_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify simultaneous API reads/writes succeed under SQLite WAL mode."""
    monkeypatch.setenv("FLYTGUARD_EMBEDDING_MOCK", "true")
    monkeypatch.setenv("FLYTGUARD_QA_MOCK", "true")
    app = _create_app(
        db_path=tmp_path / "concurrent.db",
        scenarios_dir=Path("data/scenarios"),
        thumbnails_dir=tmp_path / "thumbs",
    )
    with TestClient(app) as tc:
        tc.post("/api/scenarios/scenario_2_midnight_loitering/process")

        def _hit_endpoint(idx: int) -> int:
            if idx % 2 == 0:
                return tc.get("/api/dashboard/summary").status_code
            return tc.get("/api/alerts").status_code

        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(_hit_endpoint, range(16)))
        assert all(code == 200 for code in statuses)


def test_logs_never_expose_api_key(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify secret API keys never appear in application logs."""
    secret = "super-secret-azure-key-99999"
    img = tmp_path / "img.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0test")
    cfg = VisionConfig(
        endpoint="https://example.openai.azure.com/",
        api_key=secret,
        api_version="2024-08-01-preview",
        vision_deployment="gpt-4o-mini",
        mock_mode=True,
    )
    with caplog.at_level(logging.INFO):
        analyze_frame_with_vision(
            image=img,
            sim_timestamp="09:00:00",
            zone="Garage",
            config=cfg,
            use_mock=True,
        )
    assert secret not in caplog.text
