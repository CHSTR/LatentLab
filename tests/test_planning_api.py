"""Tests for PlanningStore and /api/planning/* endpoints (v2 Guarded Flow+V and v1 legacy)."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import numpy as np
from PIL import Image
import pytest

from latentlab.planning import PlanningStore, make_ghost_overlay
from latentlab.server import create_server


def _write_dummy_jpg(path: Path, color: tuple[int, int, int]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :] = color
    Image.fromarray(arr).save(path, format="JPEG", quality=80)
    return path.name


def _make_v2_bundle(root: Path) -> Path:
    task_dir = root / "pusht"
    frames_dir = task_dir / "frames"
    ep_dir = task_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    goal_jpg = _write_dummy_jpg(frames_dir / "b1_ep0_goal.jpg", (250, 200, 40))
    r0_jpg = _write_dummy_jpg(frames_dir / "b1_ep0_t0_real.jpg", (40, 80, 180))
    r5_jpg = _write_dummy_jpg(frames_dir / "b1_ep0_t5_real.jpg", (60, 120, 200))
    i5_jpg = _write_dummy_jpg(frames_dir / "b1_ep0_t5_imag.jpg", (200, 90, 40))

    (task_dir / "pca.json").write_text(
        json.dumps(
            {
                "version": 2,
                "schema": "guarded_flow_v",
                "task": "pusht",
                "ev_ratio": [0.12, 0.08, 0.05],
                "bg_3d": [[0.0, 0.0, 0.0], [1.0, -1.0, 0.5]],
                "guard_margin": 0.5,
                "eval_horizon": 2,
                "num_samples": 16,
                "receding_horizon": 1,
                "latent_shape": [12, 16],
            }
        ),
        encoding="utf-8",
    )

    def _ep_payload(planner_id: str, label: str, kind: str, switched: bool, wm_calls: int, delta_j: float):
        vec_r = [0.1] * 192
        vec_i = [0.2] * 192
        return {
            "version": 2,
            "schema": "guarded_flow_v",
            "task": "pusht",
            "bench": "same_ep_offset50",
            "ep_idx": 0,
            "planner": planner_id,
            "goal_img": goal_jpg,
            "goal_pca": [1.5, 0.5, 0.2],
            "summary": {
                "version": 2,
                "schema": "guarded_flow_v",
                "planner": planner_id,
                "label": label,
                "kind": kind,
                "success": True,
                "blk_success": True,
                "actions": 5,
                "plans": 1,
                "wm_calls": wm_calls,
                "plan_sec": 0.04,
                "mode_plans": 0 if switched else 1,
                "switch_plans": 1 if switched else 0,
                "mode_frac": 0.0 if switched else 1.0,
                "end_dist": 8.5,
                "dist_unit": "px",
                "guard_margin": 0.5 if kind == "guarded" else 0.0,
                "eval_horizon": 2 if kind != "search" else 5,
                "num_samples": 16 if kind == "guarded" else 1,
                "budget": 100,
            },
            "plans": {
                "p1": {
                    "id": "p1",
                    "t_start": 0,
                    "used_mode": not switched,
                    "switched": switched,
                    "t_star": 2,
                    "n_exec": 1,
                    "eval_horizon": 2,
                    "num_cands": 16 if kind == "guarded" else 1,
                    "wm_calls": wm_calls,
                    "reason": "value" if switched else "mode_best",
                    "mode_cost": 5.2,
                    "best_cost": 5.2 - delta_j,
                    "delta_j": delta_j,
                    "guard_margin": 0.5 if kind == "guarded" else 0.0,
                    "best_idx": 1 if switched else 0,
                    "fan": [
                        {
                            "idx": 0,
                            "pts": [[0.0, 0.0, 0.0], [0.4, 0.2, 0.1], [0.8, 0.3, 0.2]],
                            "cost": 5.2,
                            "winner": not switched,
                            "is_mode": True,
                            "t_stop": 2,
                            "v_leaf": 3.4,
                            "delta_vs_mode": 0.0,
                            "reason": "mode_overridden" if switched else "mode_best",
                            "img": i5_jpg,
                            "imag_cos": 0.94,
                        },
                        {
                            "idx": 1,
                            "pts": [[0.0, 0.0, 0.0], [0.6, 0.4, 0.1], [1.2, 0.5, 0.2]],
                            "cost": 5.2 - delta_j,
                            "winner": switched,
                            "is_mode": False,
                            "t_stop": 2,
                            "v_leaf": 2.6,
                            "delta_vs_mode": delta_j,
                            "reason": "value" if switched else "candidate",
                            "img": i5_jpg,
                            "imag_cos": 0.95,
                        },
                    ],
                }
            },
            "frames": [
                {
                    "t": 0,
                    "beat_type": "replan",
                    "plan_id": "p1",
                    "img_real": r0_jpg,
                    "img_imag": r0_jpg,
                    "imag_cos": 1.0,
                    "z_real_pca": [0.0, 0.0, 0.0],
                    "z_imag_pca": [0.0, 0.0, 0.0],
                    "z_real_192": vec_r,
                    "z_imag_192": vec_r,
                    "drift_l2": 0.0,
                    "latent_cos": 1.0,
                    "v_real": 5.0,
                    "v_imag": 5.0,
                    "delta_j": delta_j,
                    "guard_margin": 0.5 if kind == "guarded" else 0.0,
                    "used_mode": not switched,
                    "switched": switched,
                    "is_replan": True,
                    "t_star": 2,
                    "n_exec": 1,
                    "chunk_in_plan": 0,
                    "num_cands": 16 if kind == "guarded" else 1,
                    "cum_wm_calls": wm_calls,
                    "dist": 42.0,
                    "ok_now": False,
                    "stop_reason": "value" if switched else "mode_best",
                },
                {
                    "t": 5,
                    "beat_type": "contrast",
                    "plan_id": "p1",
                    "img_real": r5_jpg,
                    "img_imag": i5_jpg,
                    "imag_cos": 0.95,
                    "z_real_pca": [0.6, 0.3, 0.1],
                    "z_imag_pca": [0.7, 0.4, 0.15],
                    "z_real_192": vec_r,
                    "z_imag_192": vec_i,
                    "drift_l2": 1.38,
                    "latent_cos": 0.97,
                    "v_real": 2.4,
                    "v_imag": 2.1,
                    "delta_j": delta_j,
                    "guard_margin": 0.5 if kind == "guarded" else 0.0,
                    "used_mode": not switched,
                    "switched": switched,
                    "is_replan": False,
                    "t_star": 2,
                    "n_exec": 1,
                    "chunk_in_plan": 1,
                    "num_cands": 16 if kind == "guarded" else 1,
                    "cum_wm_calls": wm_calls,
                    "dist": 8.5,
                    "ok_now": True,
                    "stop_reason": "value" if switched else "mode_best",
                },
            ],
        }

    (ep_dir / "same_ep_offset50_ep0_guarded_flow_v.json").write_text(
        json.dumps(_ep_payload("guarded_flow_v", "Guarded Flow+V (Propuesta)", "guarded", True, 32, 0.85)),
        encoding="utf-8",
    )
    (ep_dir / "same_ep_offset50_ep0_cem.json").write_text(
        json.dumps(_ep_payload("cem", "CEM 300×30 (L2)", "search", False, 45000, 0.0)),
        encoding="utf-8",
    )

    (root / "index.json").write_text(
        json.dumps(
            {
                "version": 2,
                "schema": "guarded_flow_v",
                "tasks": [
                    {
                        "id": "pusht",
                        "label": "PushT (LeWM + SADL)",
                        "schema": "guarded_flow_v",
                        "guard_margin": 0.5,
                        "eval_horizon": 2,
                        "num_samples": 16,
                        "ev_ratio": [0.12, 0.08, 0.05],
                        "planners": [
                            {"id": "guarded_flow_v", "short": "G", "label": "Guarded Flow+V (Propuesta)", "kind": "guarded"},
                            {"id": "cem", "short": "C", "label": "CEM 300×30 (L2)", "kind": "search"},
                        ],
                        "benchmarks": [
                            {
                                "id": "same_ep_offset50",
                                "label": "Offset = 50 pasos",
                                "budget": 100,
                                "unit": "px",
                                "episodes": [
                                    {
                                        "ep_idx": 0,
                                        "label": "Ep 0",
                                        "goal_img": goal_jpg,
                                        "planners": {
                                            "guarded_flow_v": {"success": True, "actions": 5, "wm_calls": 32, "switch_plans": 1},
                                            "cem": {"success": True, "actions": 5, "wm_calls": 45000, "switch_plans": 0},
                                        },
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_ghost_overlay_modes():
    a = np.full((16, 16, 3), 80, dtype=np.uint8)
    b = np.full((16, 16, 3), 200, dtype=np.uint8)
    for mode in ("tint", "blend", "diff"):
        out = make_ghost_overlay(a, b, alpha=0.5, mode=mode)
        assert out.shape == (16, 16, 3) and out.dtype == np.uint8


def test_planning_store_v2_and_gif_export(tmp_path):
    bundle = _make_v2_bundle(tmp_path / "planning_runs")
    store = PlanningStore(bundle)

    assert store.default_planner("pusht") == "guarded_flow_v"
    cat = store.catalog()
    assert cat["version"] == 2 and cat["schema"] == "guarded_flow_v"

    # Single GIF (2D)
    gif_single, fname_single = store.export_gif(
        {
            "task": "pusht",
            "bench": "same_ep_offset50",
            "ep_idx": 0,
            "planner_a": "guarded_flow_v",
            "pca_dims": 2,
            "show_ghost": True,
            "show_latent_map": True,
            "show_charts": True,
        }
    )
    assert gif_single[:6] in (b"GIF87a", b"GIF89a")
    assert "guarded_flow_v" in fname_single

    # Compare GIF (3D)
    gif_cmp, fname_cmp = store.export_gif(
        {
            "task": "pusht",
            "bench": "same_ep_offset50",
            "ep_idx": 0,
            "planner_a": "guarded_flow_v",
            "compare": True,
            "planner_b": "cem",
            "pca_dims": 3,
        }
    )
    assert gif_cmp[:6] in (b"GIF87a", b"GIF89a")
    assert "vs_cem" in fname_cmp

    with pytest.raises(ValueError):
        store.load_pca("../escape")


def test_planning_only_http_server(tmp_path):
    bundle = _make_v2_bundle(tmp_path / "planning_runs")
    server, _ = create_server(planning_dir=bundle, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        run_info = json.loads(urllib.request.urlopen(f"{base}/api/run").read())
        assert run_info["has_planning"] is True
        assert run_info["runs"] == []

        cat = json.loads(urllib.request.urlopen(f"{base}/api/planning/catalog").read())
        assert cat["tasks"][0]["planners"][0]["id"] == "guarded_flow_v"

        # Default planner resolution when planner query param is omitted
        ep = json.loads(
            urllib.request.urlopen(f"{base}/api/planning/episode?task=pusht&bench=same_ep_offset50&ep=0").read()
        )
        assert ep["planner"] == "guarded_flow_v"

        # Frame serving
        jpg = urllib.request.urlopen(f"{base}/api/planning/frame/pusht/b1_ep0_goal.jpg").read()
        assert jpg[:2] == b"\xff\xd8"

        # POST /api/planning/export_gif
        req = urllib.request.Request(
            f"{base}/api/planning/export_gif",
            data=json.dumps({"task": "pusht", "bench": "same_ep_offset50", "ep_idx": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/gif"
            assert resp.read()[:6] in (b"GIF87a", b"GIF89a")
    finally:
        server.shutdown()
        server.server_close()


def test_multi_planning_store_merges_and_isolates_bundles(tmp_path):
    b_base = _make_v2_bundle(tmp_path / "base" / "planning_runs")
    b_slow = _make_v2_bundle(tmp_path / "work_slow_svreg" / "planning_runs")

    server, _ = create_server(
        planning_dir=[f"LeWM + SADL={b_base}", str(b_slow)],
        host="127.0.0.1",
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        cat = json.loads(urllib.request.urlopen(f"{base}/api/planning/catalog").read())
        assert len(cat["tasks"]) == 2
        labels = [t["label"] for t in cat["tasks"]]
        assert labels == ["PushT (LeWM + SADL)", "PushT (LeWM + SADL + SlowSVReg)"]

        # Load both virtual tasks independently
        for t in cat["tasks"]:
            tid = t["id"]
            pca = json.loads(urllib.request.urlopen(f"{base}/api/planning/pca?task={tid}").read())
            assert pca["task"] == tid
            ep = json.loads(
                urllib.request.urlopen(f"{base}/api/planning/episode?task={tid}&bench=same_ep_offset50&ep=0").read()
            )
            assert ep["task"] == tid and ep["planner"] == "guarded_flow_v"
            jpg = urllib.request.urlopen(f"{base}/api/planning/frame/{tid}/b1_ep0_goal.jpg").read()
            assert jpg[:2] == b"\xff\xd8"

        # GIF export on the namespaced second bundle preserves virtual task name in filename
        tid2 = cat["tasks"][1]["id"]
        req = urllib.request.Request(
            f"{base}/api/planning/export_gif",
            data=json.dumps({"task": tid2, "bench": "same_ep_offset50", "ep_idx": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            assert tid2 in (resp.headers.get("Content-Disposition") or "")
            assert resp.read()[:6] in (b"GIF87a", b"GIF89a")
    finally:
        server.shutdown()
        server.server_close()
