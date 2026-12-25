"""Safe live Azure OpenAI connectivity test for Vision, Embeddings, and Chat Q&A.

Reads configuration exclusively from environment variables / .env.
Never prints, logs, or exposes API keys.
"""

from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent_qa import QAConfig, answer_security_question
from app.db import init_db
from app.entity_memory import (
    EmbeddingConfig,
    EmbeddingConfigurationError,
    EmbeddingGenerationError,
    generate_entity_embedding,
)
from app.pipeline import ingest_text_scenario
from app.vision import (
    VisionAnalysisError,
    VisionConfig,
    VisionConfigurationError,
    analyze_frame_with_vision,
)


def _make_test_jpeg_bytes() -> bytes:
    """Create a small synthetic JPEG image in memory for Vision connectivity testing."""
    img = np.zeros((80, 120, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (100, 60), (200, 100, 40), -1)
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("Failed to encode synthetic test JPEG")
    return buf.tobytes()


def run_live_qa_check(q_cfg: QAConfig) -> int:
    """Verify live Azure OpenAI Chat Q&A using a temporary SQLite database."""
    if not q_cfg.is_azure_configured():
        print("[FAIL] Q&A: Azure OpenAI Q&A configuration is incomplete.")
        return 1
    if q_cfg.mock_mode:
        print("[FAIL] Q&A: FLYTGUARD_QA_MOCK is enabled; disable it for live testing.")
        return 1

    scenario_path = PROJECT_ROOT / "data" / "scenarios" / "scenario_2_midnight_loitering.json"
    with tempfile.TemporaryDirectory() as td:
        tmp_db = Path(td) / "live_qa.db"
        init_db(tmp_db)
        ingest_text_scenario(
            scenario_path,
            db_path=tmp_db,
            enable_entity_memory=True,
            use_mock_embeddings=True,
            enable_alerts=True,
        )

        t0 = time.perf_counter()
        res = answer_security_question(
            question="Why was the midnight alert triggered at Main Gate?",
            scenario_id="scenario_2_midnight_loitering",
            config=q_cfg,
            use_mock=False,
            db_path=tmp_db,
        )
        qa_ms = round((time.perf_counter() - t0) * 1000, 2)

        if res.answer_source != "azure_llm":
            print(
                f"[FAIL] Q&A: Expected answer_source='azure_llm', "
                f"got '{res.answer_source}' (latency={qa_ms}ms)."
            )
            return 1

        print(
            f"[PASS] Q&A: latency={qa_ms}ms answer_source={res.answer_source} "
            f"evidence_count={len(res.evidence)}"
        )
        print(f"Q&A Answer: {res.answer}")
        return 0


def main() -> int:
    """Run live connectivity checks against configured Azure OpenAI deployments."""
    v_cfg = VisionConfig.from_env(load_env_file=True)
    e_cfg = EmbeddingConfig.from_env(load_env_file=True)
    q_cfg = QAConfig.from_env(load_env_file=True)

    print("=== FlytGuard AI Live Azure Connectivity Check ===")
    print(f"Endpoint: {v_cfg.endpoint or '<MISSING>'}")
    print(f"API Version: {v_cfg.api_version or '<MISSING>'}")
    print(f"Vision Deployment: {v_cfg.vision_deployment or '<MISSING>'}")
    print(f"Embedding Deployment: {e_cfg.embedding_deployment or '<MISSING>'}")
    print(f"Q&A Chat Deployment: {q_cfg.chat_deployment or '<MISSING>'}")
    print(
        f"Mock Flags: vision={v_cfg.mock_mode}, embedding={e_cfg.mock_mode}, qa={q_cfg.mock_mode}"
    )

    if v_cfg.mock_mode or e_cfg.mock_mode or q_cfg.mock_mode:
        print("ERROR: Disable mock mode (set FLYTGUARD_*_MOCK=false) before live testing.")
        return 1

    # 1. Test Vision (Chat + Image)
    try:
        t0 = time.perf_counter()
        v_res = analyze_frame_with_vision(
            image=_make_test_jpeg_bytes(),
            sim_timestamp="12:00:00",
            zone="Garage",
            config=v_cfg,
            use_mock=False,
        )
        v_ms = round((time.perf_counter() - t0) * 1000, 2)
        print(
            f"[PASS] Vision: latency={v_ms}ms source={v_res.state_source} "
            f"vlm_called={v_res.vlm_called} category={v_res.category} "
            f"confidence={v_res.confidence}"
        )
    except (VisionConfigurationError, VisionAnalysisError) as exc:
        print(f"[FAIL] Vision: {exc}")
        return 1

    # 2. Test Embeddings
    try:
        t1 = time.perf_counter()
        vec, emb_src = generate_entity_embedding(
            description="blue Ford F150 pickup truck",
            attributes={"color": "blue", "object_type": "Ford F150"},
            category="vehicle",
            config=e_cfg,
            use_mock=False,
            raise_on_error=True,
        )
        e_ms = round((time.perf_counter() - t1) * 1000, 2)
        dim = len(vec) if vec else 0
        print(f"[PASS] Embeddings: latency={e_ms}ms source={emb_src} dim={dim}")
    except (EmbeddingConfigurationError, EmbeddingGenerationError) as exc:
        print(f"[FAIL] Embeddings: {exc}")
        return 1

    # 3. Test Grounded Q&A (Chat Deployment)
    if run_live_qa_check(q_cfg) != 0:
        return 1

    print("=== All Live Azure OpenAI Checks Passed ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
