"""Unit and integration tests for grounded Security Analyst Q&A and scenario summaries."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import httpx
from openai import APITimeoutError
import pytest

from app.agent_qa import (
    QAConfig,
    answer_security_question,
    generate_scenario_summary,
    retrieve_grounded_evidence,
)
from app.db import init_db, insert_frame, insert_scenario
from app.main import _create_app
from app.models import DetectedEntity, FrameRecord
from app.pipeline import ingest_text_scenario


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Provide an isolated temporary SQLite database."""
    db_file = tmp_path / "qa_test.db"
    init_db(db_file)
    return db_file


def test_repeat_vehicle_and_unknown_information_and_mock_llm(temp_db: Path) -> None:
    """Verify repeat vehicle Q&A, unknown query refusal, and mock LLM mode."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_1_repeat_vehicle.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )

    res = answer_security_question(
        question="Was the blue Ford F150 seen more than once at Garage?",
        scenario_id="scenario_1_repeat_vehicle",
        use_mock=True,
        db_path=temp_db,
    )
    assert res.answer_source == "mock_llm"
    assert "09:15:00" in res.answer
    assert "14:30:00" in res.answer
    assert "Garage" in res.answer
    assert any(ev.record_type == "entity" and ev.provenance == "simulated" for ev in res.evidence)

    unknown = answer_security_question(
        question="Was a red helicopter spotted on the roof?",
        scenario_id="scenario_1_repeat_vehicle",
        use_mock=True,
        db_path=temp_db,
    )
    assert "unavailable" in unknown.answer.lower()


def test_midnight_alert_question_and_explanation(temp_db: Path) -> None:
    """Verify midnight alert Q&A returns severity, explanation, recommendation, and evidence."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_2_midnight_loitering.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )

    res = answer_security_question(
        question="Why was the midnight alert triggered at Main Gate and what is recommended?",
        scenario_id="scenario_2_midnight_loitering",
        use_mock=True,
        db_path=temp_db,
    )
    assert "CRITICAL" in res.answer
    assert "00:01:00" in res.answer
    assert "Main Gate" in res.answer
    assert any(ev.record_type == "alert" for ev in res.evidence)


def test_provenance_and_exclusion_of_motion_skipped_and_vision_failed(
    temp_db: Path,
) -> None:
    """Verify motion_skipped and vision_failed frames are excluded from detection evidence."""
    insert_scenario("s-prov", "Provenance Test", db_path=temp_db)
    insert_frame(
        FrameRecord(
            scenario_id="s-prov",
            frame_index=0,
            sim_timestamp="10:00:00",
            zone="Main Gate",
            altitude_m=15.0,
            gimbal_yaw=0.0,
            battery_pct=88,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.6,
            vlm_called=True,
            state_source="visual_ai",
            raw_description="Real AI saw a silver sedan.",
            objects=[
                DetectedEntity(
                    category="vehicle",
                    canonical_description="silver sedan",
                    color="silver",
                    object_type="sedan",
                    confidence=0.9,
                    identity_source="visual_ai",
                )
            ],
        ),
        db_path=temp_db,
    )
    insert_frame(
        FrameRecord(
            scenario_id="s-prov",
            frame_index=1,
            sim_timestamp="10:00:02",
            zone="Main Gate",
            altitude_m=15.0,
            gimbal_yaw=0.0,
            battery_pct=88,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.01,
            vlm_called=False,
            state_source="motion_skipped",
            raw_description="Carried forward silver sedan.",
        ),
        db_path=temp_db,
    )
    insert_frame(
        FrameRecord(
            scenario_id="s-prov",
            frame_index=2,
            sim_timestamp="10:00:04",
            zone="Main Gate",
            altitude_m=15.0,
            gimbal_yaw=0.0,
            battery_pct=87,
            dock_state="AIRBORNE_PATROL",
            motion_score=0.7,
            vlm_called=False,
            state_source="vision_failed",
            raw_description="Vision failed.",
        ),
        db_path=temp_db,
    )

    ctx = retrieve_grounded_evidence(
        question="What vehicles were seen at Main Gate?",
        scenario_id="s-prov",
        db_path=temp_db,
    )
    assert len(ctx.genuine_frames) == 1
    assert ctx.genuine_frames[0].state_source == "visual_ai"
    assert ctx.motion_skipped_count == 1
    assert ctx.vision_failed_count == 1
    assert any("motion_skipped" in n for n in ctx.provenance_notes)
    assert any("vision_failed" in n for n in ctx.provenance_notes)


def test_azure_llm_and_unavailable_fallback(
    temp_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify mocked Azure LLM path and deterministic fallback on missing config or timeout."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_2_midnight_loitering.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )

    # 1. Missing Azure config -> deterministic_fallback
    for var in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_CHAT_DEPLOYMENT",
        "AZURE_OPENAI_VISION_DEPLOYMENT",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg_missing = QAConfig.from_env(load_env_file=False)
    res_missing = answer_security_question(
        question="What alert occurred at Main Gate?",
        scenario_id="scenario_2_midnight_loitering",
        config=cfg_missing,
        use_mock=False,
        db_path=temp_db,
    )
    assert res_missing.answer_source == "deterministic_fallback"
    assert "00:01:00" in res_missing.answer

    # 2. Mocked Azure LLM success
    cfg_valid = QAConfig(
        endpoint="https://example.openai.azure.com/",
        api_key="test-key",
        api_version="2024-08-01-preview",
        chat_deployment="gpt-4o-mini",
    )
    ok_client = MagicMock()
    ok_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="A simulated person was observed at Main Gate at 00:01:00, triggering CRITICAL alert ALT-00001."
                )
            )
        ]
    )
    res_ok = answer_security_question(
        question="What alert occurred at Main Gate?",
        scenario_id="scenario_2_midnight_loitering",
        config=cfg_valid,
        client=ok_client,
        use_mock=False,
        db_path=temp_db,
    )
    assert res_ok.answer_source == "azure_llm"
    assert "ALT-00001" in res_ok.answer

    # 3. API timeout -> deterministic_fallback
    fail_client = MagicMock()
    req = httpx.Request("POST", "https://example.openai.azure.com/")
    fail_client.chat.completions.create.side_effect = APITimeoutError(request=req)
    res_fail = answer_security_question(
        question="What alert occurred at Main Gate?",
        scenario_id="scenario_2_midnight_loitering",
        config=cfg_valid,
        client=fail_client,
        use_mock=False,
        db_path=temp_db,
    )
    assert res_fail.answer_source == "deterministic_fallback"
    assert "CRITICAL" in res_fail.answer


def test_scenario_summaries_with_and_without_alerts(temp_db: Path) -> None:
    """Verify one-sentence summaries reflect actual alerts and never invent alerts."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_1_repeat_vehicle.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )
    s1 = generate_scenario_summary("scenario_1_repeat_vehicle", db_path=temp_db)
    assert s1 is not None
    assert s1.alerts_count == 0
    assert "0 security alerts" in s1.summary

    ingest_text_scenario(
        Path("data/scenarios/scenario_2_midnight_loitering.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
        enable_alerts=True,
    )
    s2 = generate_scenario_summary("scenario_2_midnight_loitering", db_path=temp_db)
    assert s2 is not None
    assert s2.alerts_count == 1
    assert "CRITICAL" in s2.summary
    assert "00:01:00" in s2.summary


def test_qa_and_summary_rest_api_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify POST /api/qa/ask and GET /api/scenarios/{id}/summary integration."""
    monkeypatch.setenv("FLYTGUARD_EMBEDDING_MOCK", "true")
    monkeypatch.setenv("FLYTGUARD_QA_MOCK", "true")

    app = _create_app(
        db_path=tmp_path / "qa_api.db",
        scenarios_dir=Path("data/scenarios"),
        thumbnails_dir=tmp_path / "thumbs",
    )
    with TestClient(app) as tc:
        assert tc.get("/api/scenarios/unknown_scen/summary").status_code == 404

        tc.post("/api/scenarios/scenario_2_midnight_loitering/process")
        sum_res = tc.get("/api/scenarios/scenario_2_midnight_loitering/summary")
        assert sum_res.status_code == 200
        assert sum_res.json()["alerts_count"] == 1

        qa_res = tc.post(
            "/api/qa/ask",
            json={
                "scenario_id": "scenario_2_midnight_loitering",
                "question": "What happened at Main Gate?",
                "top_k": 5,
            },
        )
        assert qa_res.status_code == 200
        body = qa_res.json()
        assert body["answer_source"] == "mock_llm"
        assert "Main Gate" in body["answer"]
        assert len(body["evidence"]) >= 1
