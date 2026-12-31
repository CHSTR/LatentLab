"""Comprehensive tests for LatentLab v1.0 World-Model SDK, Dynamics, Attribution, Option A storage & API."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

import latentlab as ll
from latentlab.adapters import CEMLogger, FlowLogger, MPPILogger, from_arrays, from_checkpoint
from latentlab.demo import run_world_model_demo
from latentlab.experiment import WorldModelAdapter, evaluate_world_model, open_experiment, pack_bundle, unpack_bundle
from latentlab.export_site import export_static_site
from latentlab.metrics.attribution import attribute_planner_failures, nearest_real_frame_index
from latentlab.metrics.dynamics import (
    action_sensitivity,
    horizon_state_probes,
    rollout_collapse_curve,
    rollout_drift_curve,
    summarize_dynamics,
)
from latentlab.schema import PlanDecision
from latentlab.server import create_server


def test_named_taps_and_roles_with_pytorch_probe(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class TinyViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(12, 12) for _ in range(3)])
            self.norm = nn.LayerNorm(12)
            self.projector = nn.Linear(12, 6)

        def forward(self, x):
            for b in self.blocks:
                x = torch.relu(b(x)) + x
            h = self.norm(x)
            return self.projector(h)

    model = TinyViT().eval()
    x = torch.randn(32, 12)
    probe = ll.LatentProbe(
        model,
        taps={
            "vit": "blocks.*",
            "pre_proj": "norm",
            "post_proj": "projector",
        },
        roles={"backbone": "pre_proj", "latent": "post_proj"},
        capture_output=False,
    )
    res = probe.capture(x)
    assert res.layers == ["vit.0", "vit.1", "vit.2", "pre_proj", "post_proj"]

    store = ll.RunStore(tmp_path / "taps_run")
    # Test Option A deferred compute path first (non-blocking)
    deferred = probe.log_step(store, step=0, batch_or_loader=x, compute="deferred")
    assert deferred["status"] == "deferred"
    assert not (store._step_dir(0) / "summary.json").exists()
    assert (store._step_dir(0) / "capture.json").exists()

    # Lazy read auto-analyzes and caches summary.json
    summary = store.read_step_summary(0)
    assert summary["roles"] == {"backbone": "pre_proj", "latent": "post_proj"}
    assert summary["ref_layer"] == "post_proj"
    assert (store._step_dir(0) / "summary.json").exists()
    assert not (store._step_dir(0) / "capture.json").exists()


def test_dynamics_metrics_detect_drift_collapse_state_decay_and_action_blindness():
    rng = np.random.default_rng(7)
    E, T, H, D = 8, 20, 8, 16
    states_xy = np.cumsum(rng.normal(0, 0.15, size=(E, T, 2)).astype(np.float32), axis=1)
    Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
    W = Q[:, :2].astype(np.float32)
    z_real = (2.0 * (states_xy @ W.T) + rng.normal(0, 0.05, size=(E, T, D))).astype(np.float32)

    # Good predictor: small drift, preserves variance, responds strongly to counterfactual actions
    z_pred_good = np.zeros((E, T, H, D), dtype=np.float32)
    z_cf_good = np.zeros((E, T, 4, H, D), dtype=np.float32)
    # Bad predictor: collapses variance toward 0 and ignores actions
    z_pred_bad = np.zeros((E, T, H, D), dtype=np.float32)
    z_cf_bad = np.zeros((E, T, 4, H, D), dtype=np.float32)

    for e in range(E):
        for t in range(T):
            for hi in range(H):
                t_tgt = min(T - 1, t + hi + 1)
                z_pred_good[e, t, hi] = z_real[e, t_tgt] + rng.normal(0, 0.04 * (hi + 1), size=D)
                z_pred_bad[e, t, hi] = (0.35 ** (hi + 1)) * z_real[e, t] + rng.normal(0, 0.01, size=D)
                for k in range(4):
                    z_cf_good[e, t, k, hi] = z_pred_good[e, t, hi] + rng.normal(0, 0.45 * (hi + 1), size=D)
                    z_cf_bad[e, t, k, hi] = z_pred_bad[e, t, hi] + rng.normal(0, 1e-4, size=D)

    sum_good = summarize_dynamics(z_real, z_pred_good, z_counterfactual=z_cf_good, states={"xy": states_xy}, n_boot=40)
    sum_bad = summarize_dynamics(z_real, z_pred_bad, z_counterfactual=z_cf_bad, states={"xy": states_xy}, n_boot=40)

    assert sum_good["kpis"]["beats_persistence_until_h"] >= 4
    assert sum_good["kpis"]["action_blind"] is False
    assert sum_good["state_probes"]["targets"]["xy"]["r2_h0"] > 0.85
    assert sum_good["state_probes"]["targets"]["xy"]["r2_pred"][1] > 0.70

    assert sum_bad["kpis"]["collapse_horizon"] is not None
    assert sum_bad["kpis"]["action_blind"] is True
    assert sum_bad["kpis"]["drift_h_end"] > sum_good["kpis"]["drift_h_end"]
    bad_kinds = {a["kind"] for a in sum_bad["anomalies"]}
    assert "rollout_collapse" in bad_kinds
    assert "action_blind_predictor" in bad_kinds


def test_attribution_and_decoder_free_nearest_real():
    rng = np.random.default_rng(12)
    bank = np.eye(6, dtype=np.float32)
    q = np.array([[0.0, 0.95, 0.05, 0.0, 0.0, 0.0]], dtype=np.float32)
    nn = nearest_real_frame_index(q, bank, center=True, k=2)
    assert nn["indices"][0][0] == 1
    assert nn["similarities"][0][0] > 0.9

    # Construct a failed episode whose value function blatantly mis-ranks candidates
    z_goal = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cands = np.zeros((6, 3, 4), dtype=np.float32)
    for k in range(6):
        # candidate 0 reaches goal, candidate 5 moves away from goal
        alpha = 1.0 - 0.35 * k
        for h in range(3):
            cands[k, h] = np.array([alpha * (h + 1) / 3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Inverted scores: gives highest score to candidate 5 (worst)
    bad_scores = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ep = {
        "episode_id": 0,
        "task": "pusht",
        "planner": "bad_value_cem",
        "success": False,
        "z_goal": z_goal.tolist(),
        "frames": [
            {
                "t": 0,
                "z_real": [0.0, 0.0, 0.0, 0.0],
                "z_imag": [0.0, 0.0, 0.0, 0.0],
                "replan": {"candidates_z": cands.tolist(), "scores": bad_scores, "chosen_idx": 5},
            }
        ],
    }
    attr = attribute_planner_failures([ep])
    assert attr["num_failed"] == 1
    assert attr["dominant_axis"] == "value_cost"
    assert attr["episodes"][0]["primary_cause"] == "value_cost"
    assert attr["episodes"][0]["score_goal_spearman"] < -0.5


def test_world_model_adapter_and_planner_loggers_and_pack(tmp_path):
    rng = np.random.default_rng(5)

    class LinearWM(WorldModelAdapter):
        def encode(self, obs):
            return np.asarray(obs, dtype=np.float32) @ np.eye(8, 6, dtype=np.float32)

        def predict(self, z, actions):
            # [N, D] + [N, H, A] -> [N, H, D]
            N, H, _ = actions.shape
            out = np.zeros((N, H, z.shape[1]), dtype=np.float32)
            cur = z.copy()
            for h in range(H):
                cur = cur + 0.1 * actions[:, h, : z.shape[1]]
                out[:, h] = cur
            return out

    episodes = [
        {
            "obs": rng.normal(size=(14, 8)).astype(np.float32),
            "actions": rng.normal(size=(14, 6)).astype(np.float32),
            "states": {"pos": rng.normal(size=(14, 2)).astype(np.float32)},
        }
        for _ in range(4)
    ]
    exp = evaluate_world_model(
        LinearWM(),
        episodes,
        output=tmp_path / "wm_eval",
        name="linear_wm",
        horizon=4,
        counterfactual_k=3,
        compute="deferred",
    )
    # Record a decoder-free generic planner episode using MPPILogger
    with exp.episode(task="nav", episode_id=0, planner="mppi", success=True) as rec:
        mppi = MPPILogger(rec)
        for t in range(5):
            zr = rng.normal(size=6).astype(np.float32)
            obs_im = rng.integers(0, 255, size=(24, 24, 3), dtype=np.uint8)
            mppi.record_mppi(
                t,
                z_real=zr,
                z_imag=zr + 0.05,
                z_goal=np.ones(6, dtype=np.float32),
                candidates_z=rng.normal(size=(4, 3, 6)).astype(np.float32),
                returns=[1.0, 0.5, -0.2, -0.8],
                obs_image=obs_im,
                # No imagined_image -> triggers decoder-free nearest_real_img automatically!
            )

    res = exp.analyze()
    assert 0 in res["analyzed_steps"]
    assert res["attribution"] is not None

    # Verify decoder-free nearest_real_img was populated on frames
    ep_json = json.loads((exp.root / "planning/nav/episodes/default_ep0_mppi.json").read_text())
    assert ep_json["has_decoder_images"] is False
    assert ep_json["frames"][0]["nearest_real_img"] is not None

    # Pack and unpack portable .llab.zip
    archive = pack_bundle(exp.root, tmp_path / "linear_wm.llab.zip")
    assert archive.exists()
    unpacked = unpack_bundle(archive, tmp_path / "unpacked")
    assert (unpacked / "run.json").exists()
    assert (unpacked / "planning/index.json").exists()


def test_checkpoint_adapter_npz_and_world_model_demo_api_and_static_export(tmp_path):
    rng = np.random.default_rng(19)
    npz_path = tmp_path / "external.npz"
    np.savez(npz_path, pre_proj=rng.normal(size=(40, 12)).astype(np.float32), post_proj=rng.normal(size=(40, 8)).astype(np.float32))
    ext_exp = from_checkpoint(npz_path, output=tmp_path / "ext_run", roles={"backbone": "pre_proj", "latent": "post_proj"})
    assert ext_exp.store.read_step_summary(0)["roles"]["backbone"] == "pre_proj"

    # Full 2-model world-model demo + server endpoints + static site export
    stores = run_world_model_demo(tmp_path / "wm_demo", num_episodes=4, seq_len=14, horizon=5, dim=16, seed=3)
    server, _ = create_server(runs=stores, title="WM Benchmark", host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        with opener.open(base + "/api/summary", timeout=10) as r:
            summ = json.loads(r.read().decode("utf-8"))
        assert summ["has_runs"] is True
        assert summ["has_dynamics"] is True
        assert summ["has_planning"] is True
        assert len(summ["runs"]) == 2
        assert summ["attribution"] is not None

        with opener.open(base + "/api/dynamics?run_id=run_0", timeout=10) as r:
            dyn = json.loads(r.read().decode("utf-8"))
        assert dyn["horizon"] == 5
        assert "agent_xy" in dyn["state_probes"]["targets"]
        assert dyn["action_sensitivity"]["available"] is True

        with opener.open(base + "/api/attribution", timeout=10) as r:
            attr = json.loads(r.read().decode("utf-8"))
        assert attr["num_episodes"] > 0

        with opener.open(base + "/api/export/latex", timeout=10) as r:
            tex = json.loads(r.read().decode("utf-8"))
        assert "\\begin{table}" in tex["latex"]
        assert "WM-Baseline" in tex["latex"]

        with opener.open(base + "/api/planning/catalog", timeout=10) as r:
            cat = json.loads(r.read().decode("utf-8"))
        tid = cat["tasks"][0]["id"]
        with opener.open(base + f"/api/bin/planning/bg/{tid}", timeout=10) as r:
            raw_bin = r.read()
            shape_hdr = r.headers.get("X-LatentLab-Shape")
        assert shape_hdr is not None
        rows, cols = [int(x) for x in shape_hdr.split(",")]
        assert cols == 3
        assert len(raw_bin) == rows * 3 * 4
    finally:
        server.shutdown()
        server.server_close()

    # Export static site
    site = export_static_site(
        tmp_path / "static_site",
        runs=list(stores.items()),
        title="WM Static Export",
        max_episodes_per_bench=2,
    )
    assert (site / "index.html").exists()
    assert (site / ".nojekyll").exists()
    assert (site / "static_data/manifest.json").exists()
    assert (site / "static_data/summary.json").exists()
    assert (site / "static_data/planning/catalog.json").exists()
    assert "window.__LATENTLAB_STATIC__" in (site / "index.html").read_text(encoding="utf-8")


def test_dynamics_projection_api_shared_pca_and_pair_metrics(tmp_path):
    stores = run_world_model_demo(tmp_path / "wm_proj", num_episodes=4, seq_len=14, horizon=5, dim=16, seed=3)
    server, _ = create_server(runs=stores, title="WM Projection", host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path, body):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        res = post("/api/dynamics/projection", {"run_id": "run_0", "max_points": 32, "dims": 2})
        assert res["run_id"] == "run_0"
        assert res["horizon"] == 5
        assert res["dim"] == 16
        assert res["dims"] == 2
        assert res["n"] == 32
        assert len(res["episode_ids"]) == 32
        assert res["left_key"] == "real:1"
        assert res["right_key"] == "pred:1"

        expected_keys = {"real:0"}
        for h in range(1, 6):
            expected_keys.add(f"real:{h}")
            expected_keys.add(f"pred:{h}")
        assert expected_keys.issubset(set(res["states"].keys()))
        assert expected_keys.issubset(set(res["available_keys"]))
        for key, st in res["states"].items():
            assert len(st["coords"]) == 32
            assert len(st["coords"][0]) == 2
            assert len(st["norms"]) == 32
            assert len(st["drift_norm"]) == 32
        assert res["states"]["real:0"]["label"] == "Real z_t (h=0)"
        assert res["states"]["real:0"]["drift_norm"] == [0.0] * 32
        assert len(res["states"]["real:1"]["valid"]) == 32
        assert any(v is False for v in res["states"]["real:5"]["valid"])

        pm = res["pair_metrics"]
        assert pm["unbiased_cka"] is not None
        assert isinstance(pm["directional"], dict)
        assert "per_sample_hidden_error" not in pm["directional"]
        assert pm["knn_overlap"] is not None
        assert pm["trustworthiness"] is not None
        assert pm["continuity"] is not None
        assert pm["drift_norm"] > 0.0
        assert pm["p90_drift_norm"] >= pm["drift_norm"] * 0.5
        assert pm["rank_left"] is not None and pm["rank_right"] is not None
        assert pm["variance_ratio"] is not None and pm["variance_ratio"] > 0.0
        disp = pm["per_sample_displacement"]
        assert len(disp) == 32
        assert all(isinstance(v, float) for v in disp)
        movers = pm["top_movers"]
        assert 1 <= len(movers) <= 8
        assert [m["displacement"] for m in movers] == sorted(
            (m["displacement"] for m in movers), reverse=True
        )
        for m in movers:
            assert 0 <= m["row"] < 32
            assert "episode" in m
            assert abs(m["displacement"] - disp[m["row"]]) < 1e-6

        res2 = post(
            "/api/dynamics/projection",
            {
                "run_id": "run_0",
                "dims": 3,
                "max_points": 24,
                "left_key": "real:0",
                "right_key": "pred:5",
            },
        )
        assert res2["left_key"] == "real:0"
        assert res2["right_key"] == "pred:5"
        assert res2["dims"] == 3
        assert res2["n"] == 24
        assert len(res2["states"]["real:0"]["coords"][0]) == 3
        assert len(res2["pair_metrics"]["per_sample_displacement"]) == 24
        assert res2["pair_metrics"]["drift_norm"] > 0.0
    finally:
        server.shutdown()
        server.server_close()
