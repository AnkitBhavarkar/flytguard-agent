"""Reproducible evaluation benchmark for FlytGuard AI (45 labelled observations)."""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from fastapi.testclient import TestClient

# Ensure project root is importable when invoked as `python scripts/evaluate.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.alerts import list_alerts_for_scenario
from app.db import init_db, insert_patrol_baseline, list_frames, query_frames
from app.entity_memory import EmbeddingConfig
from app.main import _create_app
from app.pipeline import ingest_text_scenario
from app.vision import VisionConfig


def _build_45_frame_benchmark_dataset() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a deterministic 45-frame labelled dataset covering all core rules."""
    frames: list[dict[str, Any]] = []
    truth: list[dict[str, Any]] = []

    def add_frame(
        idx: int,
        ts: str,
        zone: str,
        motion: float,
        battery: int,
        dock: str,
        desc: str,
        objs: list[dict[str, Any]],
        expected_entity_group: str | None,
        expected_alert_rule: str | None,
    ) -> None:
        frames.append(
            {
                "frame_index": idx,
                "sim_timestamp": ts,
                "zone": zone,
                "telemetry": {
                    "latitude": 18.5204,
                    "longitude": 73.8567,
                    "altitude_m": 0.0 if dock == "DOCKED_WATCH" else 18.0,
                    "gimbal_yaw": 90.0,
                    "battery_pct": battery,
                    "dock_state": dock,
                    "zone": zone,
                },
                "frame_description": desc,
                "simulated_objects": objs,
                "motion_score": motion,
            }
        )
        truth.append(
            {
                "frame_index": idx,
                "expected_motion_skipped": motion < 0.05,
                "expected_categories": sorted([o["category"] for o in objs]),
                "expected_entity_group": expected_entity_group,
                "expected_alert_rule": expected_alert_rule,
            }
        )

    f150 = {
        "category": "vehicle",
        "canonical_description": "blue Ford F150 pickup truck",
        "color": "blue",
        "object_type": "Ford F150",
        "confidence": 0.95,
        "identity_source": "simulated",
    }
    white_van = {
        "category": "vehicle",
        "canonical_description": "white utility van",
        "color": "white",
        "object_type": "utility van",
        "confidence": 0.91,
        "identity_source": "simulated",
    }
    person_dark = {
        "category": "person",
        "canonical_description": "person wearing dark jacket",
        "color": "dark",
        "object_type": "person",
        "confidence": 0.92,
        "identity_source": "simulated",
    }
    person_vest = {
        "category": "person",
        "canonical_description": "person in safety vest",
        "color": "yellow",
        "object_type": "person",
        "confidence": 0.90,
        "identity_source": "simulated",
    }

    idx = 0
    # 1. Midnight intrusion at Main Gate (frames 0..4: 3 genuine, 2 static)
    add_frame(idx, "00:01:00", "Main Gate", 0.65, 92, "DOCKED_WATCH", "Person near Main Gate.", [person_dark], "P_DARK", "RULE_A_MIDNIGHT_INTRUSION"); idx += 1
    add_frame(idx, "00:01:02", "Main Gate", 0.01, 92, "DOCKED_WATCH", "Static frame.", [], None, None); idx += 1
    add_frame(idx, "02:15:00", "Main Gate", 0.55, 88, "DOCKED_WATCH", "Person near Main Gate.", [person_dark], "P_DARK", "RULE_A_MIDNIGHT_INTRUSION"); idx += 1
    add_frame(idx, "03:45:00", "Main Gate", 0.02, 86, "DOCKED_WATCH", "Static frame.", [], None, None); idx += 1
    add_frame(idx, "04:10:00", "Main Gate", 0.60, 15, "DOCKED_CHARGING", "Person at Main Gate (low battery).", [person_dark], "P_DARK", "RULE_A_MIDNIGHT_INTRUSION"); idx += 1

    # 2. Repeat blue Ford F150 at Garage (09:15 & 14:30) + static frames (frames 5..14)
    add_frame(idx, "09:15:00", "Garage", 0.48, 88, "AIRBORNE_PATROL", "Blue Ford F150 arrives.", [f150], "VEH_F150", None); idx += 1
    for s in range(4):
        add_frame(idx, f"09:15:{(s+1)*2:02d}", "Garage", 0.01, 88, "AIRBORNE_PATROL", "Static Garage.", [], None, None); idx += 1
    add_frame(idx, "14:30:00", "Garage", 0.52, 74, "AIRBORNE_PATROL", "Blue Ford F150 returns.", [f150], "VEH_F150", None); idx += 1
    for s in range(4):
        add_frame(idx, f"14:30:{(s+1)*2:02d}", "Garage", 0.01, 74, "AIRBORNE_PATROL", "Static Garage.", [], None, None); idx += 1

    # 3. Distinct vehicle at Garage (white van at 10:00) + static frames (frames 15..19)
    add_frame(idx, "10:00:00", "Garage", 0.50, 82, "AIRBORNE_PATROL", "White utility van at Garage.", [white_van], "VEH_VAN", None); idx += 1
    for s in range(4):
        add_frame(idx, f"10:00:{(s+1)*2:02d}", "Garage", 0.02, 82, "AIRBORNE_PATROL", "Static Garage.", [], None, None); idx += 1

    # 4. Generator Yard baseline anomalies at 11:15 & 11:45 (frames 20..24)
    add_frame(idx, "11:15:00", "Generator Yard", 0.58, 70, "AIRBORNE_PATROL", "White utility van in Generator Yard.", [white_van], "VEH_VAN", "RULE_C_BASELINE_ANOMALY"); idx += 1
    add_frame(idx, "11:15:02", "Generator Yard", 0.01, 70, "AIRBORNE_PATROL", "Static Generator Yard.", [], None, None); idx += 1
    add_frame(idx, "11:45:00", "Generator Yard", 0.54, 68, "AIRBORNE_PATROL", "Person in safety vest in Generator Yard.", [person_vest], "P_VEST", "RULE_C_BASELINE_ANOMALY"); idx += 1
    add_frame(idx, "11:45:02", "Generator Yard", 0.01, 68, "AIRBORNE_PATROL", "Static Generator Yard.", [], None, None); idx += 1
    add_frame(idx, "12:00:00", "Generator Yard", 0.00, 67, "AIRBORNE_PATROL", "Empty Generator Yard.", [], None, None); idx += 1

    # 5. Daytime Main Gate loitering >= 60s (16:00:00 to 16:01:20) + static frames (frames 25..34)
    add_frame(idx, "16:00:00", "Main Gate", 0.45, 65, "AIRBORNE_PATROL", "Person in safety vest at Main Gate.", [person_vest], "P_VEST", None); idx += 1
    add_frame(idx, "16:00:02", "Main Gate", 0.01, 65, "AIRBORNE_PATROL", "Static Main Gate.", [], None, None); idx += 1
    add_frame(idx, "16:00:40", "Main Gate", 0.42, 64, "AIRBORNE_PATROL", "Person in safety vest still at Main Gate.", [person_vest], "P_VEST", None); idx += 1
    add_frame(idx, "16:01:20", "Main Gate", 0.44, 63, "AIRBORNE_PATROL", "Person in safety vest loitering at Main Gate.", [person_vest], "P_VEST", "RULE_B_LOITERING"); idx += 1
    for s in range(6):
        add_frame(idx, f"16:01:{22 + s*2:02d}", "Main Gate", 0.01, 63, "AIRBORNE_PATROL", "Static Main Gate.", [], None, None); idx += 1

    # 6. Additional static & daytime normal Garage frames to reach 45 total (frames 35..44)
    for s in range(10):
        add_frame(idx, f"17:00:{s*2:02d}", "Garage", 0.01, 60, "DOCKED_WATCH", "Static evening Garage.", [], None, None); idx += 1

    assert len(frames) == 45
    payload = {
        "scenario_id": "benchmark_45_frames",
        "name": "Stage 9 Evaluation Benchmark",
        "description": "Deterministic 45-frame evaluation dataset (simulated observations).",
        "frames": frames,
    }
    return payload, truth


def run_evaluation() -> dict[str, Any]:
    """Execute the reproducible benchmark and return measured metrics."""
    payload, truth = _build_45_frame_benchmark_dataset()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "eval.db"
        scen_dir = tmp / "scenarios"
        scen_dir.mkdir(parents=True, exist_ok=True)
        scen_file = scen_dir / "benchmark_45_frames.json"
        scen_file.write_text(json.dumps(payload), encoding="utf-8")

        init_db(db_path)
        insert_patrol_baseline(
            zone="Generator Yard",
            day_of_week="ALL",
            hour_start=0,
            hour_end=23,
            allowed_categories=[],
            max_dwell_sec=0,
            baseline_notes="Restricted utility yard; zero activity expected.",
            db_path=db_path,
        )

        t0 = time.perf_counter()
        frames = ingest_text_scenario(
            scen_file,
            db_path=db_path,
            enable_entity_memory=True,
            use_mock_embeddings=True,
            enable_alerts=True,
        )
        processing_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Measure SQLite query latency
        q0 = time.perf_counter()
        db_frames = list_frames("benchmark_45_frames", db_path=db_path)
        filtered = query_frames(scenario_id="benchmark_45_frames", zone="Main Gate", db_path=db_path)
        db_query_ms = round((time.perf_counter() - q0) * 1000, 2)

        # Motion gating stats
        motion_skipped = sum(1 for f in db_frames if f.state_source == "motion_skipped")
        vision_eligible = len(db_frames) - motion_skipped
        vision_saved_pct = round((motion_skipped / len(db_frames)) * 100, 2)

        # Object detection precision/recall (simulated provenance)
        tp_det = fp_det = fn_det = 0
        for fr, gt in zip(db_frames, truth):
            if gt["expected_motion_skipped"]:
                continue
            pred_cats = sorted([o.category for o in fr.objects])
            exp_cats = gt["expected_categories"]
            for c in pred_cats:
                if c in exp_cats:
                    tp_det += 1
                else:
                    fp_det += 1
            for c in exp_cats:
                if c not in pred_cats:
                    fn_det += 1

        det_prec = round(tp_det / (tp_det + fp_det), 4) if (tp_det + fp_det) else 0.0
        det_rec = round(tp_det / (tp_det + fn_det), 4) if (tp_det + fn_det) else 0.0

        # Entity matching accuracy: map each predicted entity_id to its first ground-truth group
        from app.db import list_entity_observations
        obs_list = list_entity_observations("benchmark_45_frames", db_path=db_path)
        obs_by_frame_id = {o["frame_id"]: o["entity_id"] for o in obs_list}
        group_to_pred_id: dict[str, str] = {}
        ent_correct = 0
        ent_total = 0
        for fr, gt in zip(db_frames, truth):
            exp_grp = gt["expected_entity_group"]
            if exp_grp is None or gt["expected_motion_skipped"]:
                continue
            ent_total += 1
            pred_id = obs_by_frame_id.get(fr.id)
            if pred_id is not None:
                if exp_grp not in group_to_pred_id and pred_id not in group_to_pred_id.values():
                    group_to_pred_id[exp_grp] = pred_id
                if group_to_pred_id.get(exp_grp) == pred_id:
                    ent_correct += 1
        entity_acc = round(ent_correct / ent_total, 4) if ent_total else 0.0

        # Alert precision and recall
        alerts = list_alerts_for_scenario("benchmark_45_frames", db_path=db_path)
        pred_alert_keys = {(a.sim_timestamp, a.rule_triggered) for a in alerts}
        exp_alert_keys = {
            (frames[gt["frame_index"]].sim_timestamp, gt["expected_alert_rule"])
            for gt in truth
            if gt["expected_alert_rule"] is not None
        }
        tp_alt = len(pred_alert_keys.intersection(exp_alert_keys))
        fp_alt = len(pred_alert_keys - exp_alert_keys)
        fn_alt = len(exp_alert_keys - pred_alert_keys)
        alt_prec = round(tp_alt / (tp_alt + fp_alt), 4) if (tp_alt + fp_alt) else 0.0
        alt_rec = round(tp_alt / (tp_alt + fn_alt), 4) if (tp_alt + fn_alt) else 0.0

        # API response latency via TestClient
        os.environ["FLYTGUARD_EMBEDDING_MOCK"] = "true"
        os.environ["FLYTGUARD_QA_MOCK"] = "true"
        app = _create_app(db_path=db_path, scenarios_dir=scen_dir, thumbnails_dir=tmp / "thumbs")
        api_latencies_ms: dict[str, float] = {}
        with TestClient(app) as tc:
            for name, path in [
                ("health", "/api/health"),
                ("summary", "/api/dashboard/summary"),
                ("frames", "/api/frames"),
                ("alerts", "/api/alerts"),
            ]:
                a0 = time.perf_counter()
                r = tc.get(path)
                assert r.status_code == 200
                api_latencies_ms[name] = round((time.perf_counter() - a0) * 1000, 2)

        v_cfg = VisionConfig.from_env(load_env_file=False)
        e_cfg = EmbeddingConfig.from_env(load_env_file=False)
        azure_configured = bool(v_cfg.endpoint and v_cfg.api_key and e_cfg.embedding_deployment)

        return {
            "evaluation_mode": "deterministic_simulated_and_mock_embeddings",
            "total_frames_evaluated": len(db_frames),
            "motion_gated_frames_skipped": motion_skipped,
            "vision_eligible_frames": vision_eligible,
            "vision_calls_saved_pct": vision_saved_pct,
            "detection_metrics_simulated_only": {
                "precision": det_prec,
                "recall": det_rec,
                "tp": tp_det,
                "fp": fp_det,
                "fn": fn_det,
            },
            "entity_matching": {
                "accuracy": entity_acc,
                "correct": ent_correct,
                "total": ent_total,
            },
            "alert_metrics": {
                "precision": alt_prec,
                "recall": alt_rec,
                "tp": tp_alt,
                "fp": fp_alt,
                "fn": fn_alt,
            },
            "performance_ms": {
                "scenario_processing_45_frames_ms": processing_ms,
                "sqlite_query_ms": db_query_ms,
                "filtered_main_gate_count": len(filtered),
                "api_latencies_ms": api_latencies_ms,
            },
            "live_azure_measurements": (
                "configured"
                if azure_configured
                else "unavailable (no live Azure credentials configured)"
            ),
        }


if __name__ == "__main__":
    results = run_evaluation()
    print(json.dumps(results, indent=2))
