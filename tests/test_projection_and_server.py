from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pytest

from latentlab.demo import run_demo
from latentlab.projection import align_procrustes, project_layers_aligned
from latentlab.server import create_server


def test_procrustes_alignment_recovers_rotation_and_true_high_d_norms():
    rng = np.random.default_rng(10)
    pts = rng.normal(size=(60, 2)).astype(np.float32)
    theta = 1.1
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    rotated = pts @ rot * 3.0 + np.array([5.0, -2.0], dtype=np.float32)
    aligned = align_procrustes(rotated, pts)
    ref_c = pts - pts.mean(axis=0, keepdims=True)
    assert np.allclose(aligned, ref_c, atol=1e-4)

    # Verify project_layers_aligned returns TRUE high-D norms (not 2D coord norms!)
    X = rng.normal(size=(40, 32)) + 5.0
    out = project_layers_aligned(["L1"], {"L1": X}, method="pca", dims=2)
    expected_norms = np.linalg.norm(X, axis=1)
    assert np.allclose(out["L1"]["norms"], expected_norms, rtol=1e-5)


def test_demo_and_full_http_api_end_to_end(tmp_path):
    store = run_demo(tmp_path / "demo", num_samples=120, steps=60, log_every=20, seed=7)
    assert store.list_steps() == [0, 20, 40, 60]

    server, _ = create_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_json(path: str):
        with opener.open(base + path, timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def post_json(path: str, body: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    try:
        # Static web assets load cleanly
        for asset in ("/", "/styles.css", "/app.js", "/charts.js", "/flow.js", "/viewer.js", "/vendor/three.module.js"):
            with opener.open(base + asset, timeout=5) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 100

        # Thumbnail endpoint works
        with opener.open(base + "/api/thumb/0", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/jpeg"

        run_meta = get_json("/api/run")
        assert run_meta["num_samples"] == 120
        assert run_meta["has_images"] is True
        assert set(run_meta["metadata_columns"]) == {"class_id", "nuisance_factor", "angle"}

        evo = get_json("/api/evolution")
        assert evo["steps"] == [0, 20, 40, 60]
        assert len(evo["metrics"]["hidden_variance_fraction"]) == 4

        step60 = get_json("/api/step/60")
        assert "blocks.2" in step60["layers"]
        # Verify demo triggers token_sink in blocks.2 and hidden_variance automatically
        anomaly_kinds = {a["kind"] for a in step60["anomalies"]}
        assert "token_sink" in anomaly_kinds
        assert "hidden_variance" in anomaly_kinds

        # Probe nuisance_factor: should be strongly decodable inside backbone, dropped in final projector!
        probe_nuis = post_json("/api/probe", {"step": 60, "target": "nuisance_factor"})
        assert probe_nuis["task"] == "regression"
        assert probe_nuis["peak_score"] > 0.75
        assert probe_nuis["drop_to_final"] > 0.25

        # Probe class_id: should stay high in final projector
        probe_cls = post_json("/api/probe", {"step": 60, "target": "class_id"})
        assert probe_cls["task"] == "classification"
        assert probe_cls["final_score"] > 0.85

        # Directional pair compare
        cmp_res = post_json("/api/compare", {"step": 60, "a": "blocks.2", "b": step60["ref_layer"]})
        assert cmp_res["unbiased_cka"] is not None
        assert cmp_res["directional"]["hidden_in_a_from_b"] > 0.20
        assert max(
            v["hidden_variance_fraction"]
            for v in step60["directional_vs_ref"].values()
        ) > 0.35

        # Procrustes aligned projection
        proj = post_json("/api/projection", {"step": 60, "method": "pca", "dims": 2, "align": True})
        assert proj["n"] == 120
        assert len(proj["projections"]["blocks.2"]["norms"]) == 120

        # Neighbors + token map
        nb = post_json("/api/neighbors", {"step": 60, "layer": "blocks.2", "row": 0, "k": 6})
        assert len(nb["layer_neighbors"]) == 6
        assert len(nb["ref_neighbors"]) == 6
        assert len(nb["token_norms"]) == 16
    finally:
        server.shutdown()
        server.server_close()



def test_regularizer_demo_and_compare_runs_api(tmp_path):
    from latentlab.demo import run_regularizer_demo

    base_store, reg_store = run_regularizer_demo(
        tmp_path / "reg_demo", num_samples=120, steps=60, log_every=30, seed=5
    )
    server, _ = create_server(base_store, compare_dir=reg_store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_json(path: str):
        with opener.open(base + path, timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def post_json(path: str, body: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    try:
        info = get_json("/api/run")
        assert info["has_compare"] is True
        assert info["compare"]["name"] == "plus_sigreg_vicreg"

        cmp_runs = post_json("/api/compare_runs", {"step_a": 60, "step_b": 60})
        assert len(cmp_runs["matched"]) == 5
        assert len(cmp_runs["cross_cka_matrix"]) == 5
        # Regularizer must increase final effective rank and reduce off-diagonal correlation!
        final_match = cmp_runs["matched"][-1]
        assert final_match["deltas"]["effective_rank"] > 1.0
        assert final_match["deltas"]["offdiag_corr_rms"] < -0.05

        cmp_probe = post_json("/api/compare_probe", {"step_a": 60, "step_b": 60, "target": "class_id"})
        assert cmp_probe["a"]["final_score"] > 0.85
        assert cmp_probe["b"]["final_score"] > 0.85
    finally:
        server.shutdown()
        server.server_close()



def test_four_way_regularizer_benchmark_and_multi_compare_api(tmp_path):
    from latentlab.demo import run_regularizer_benchmark

    stores = run_regularizer_benchmark(
        tmp_path / "bench", num_samples=120, steps=60, log_every=30, seed=9
    )
    assert list(stores.keys()) == ["Baseline", "SIGReg", "SVReg", "VICReg"]

    server, _ = create_server(
        runs=stores,
        title="Baseline vs SIGReg vs SVReg vs VICReg",
        host="127.0.0.1",
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_json(path: str):
        with opener.open(base + path, timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def post_json(path: str, body: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=10) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    try:
        info = get_json("/api/run")
        assert len(info["runs"]) == 4
        assert [r["label"] for r in info["runs"]] == ["Baseline", "SIGReg", "SVReg", "VICReg"]

        # Switch active run to SVReg (run_2)
        info_sv = get_json("/api/run?run_id=run_2")
        assert info_sv["label"] == "SVReg"

        # Multi-run compare with head-to-head SIGReg (run_1) vs SVReg (run_2)
        multi = post_json("/api/compare_multi", {"pair_a": "run_1", "pair_b": "run_2"})
        assert len(multi["runs"]) == 4
        assert multi["pair"]["run_a"]["label"] == "SIGReg"
        assert multi["pair"]["run_b"]["label"] == "SVReg"
        assert len(multi["pair"]["cross_cka_matrix"]) == 5

        # Multi-run probes across all 4 runs
        mp = post_json("/api/compare_multi_probe", {"target": "class_id"})
        assert set(mp["results"].keys()) == {"run_0", "run_1", "run_2", "run_3"}
        for rid, res in mp["results"].items():
            assert res["final_score"] > 0.85, f"{rid} failed probe"
    finally:
        server.shutdown()
        server.server_close()



def test_paper_trap_demo_and_chen2026_endpoints(tmp_path):
    from latentlab.demo import run_paper_trap_demo

    stores = run_paper_trap_demo(
        tmp_path / "trap", num_samples=120, steps=50, log_every=25, seed=11
    )
    assert list(stores.keys()) == ["LeJEPA + SIGReg", "JEPA + SVReg", "Fixed-Target (Thm 6)"]

    server, _ = create_server(runs=stores, title="Chen 2026 Trap", host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post_json(path: str, body: dict):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=20) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    try:
        # Single-run robustness & factor decomposition endpoints
        rob = post_json("/api/robustness", {"run_id": "run_2", "step": 50, "target": "task_B"})
        assert rob["task"] == "classification"
        assert rob["per_layer"]["projector.2"]["clean_score"] > 0.85
        assert rob["per_layer"]["projector.2"]["sigma_50"] > 0.3

        fac = post_json("/api/factors", {"run_id": "run_0", "step": 50, "factor_a": "background_A", "factor_b": "task_B"})
        assert len(fac["h_fraction"]) == 4

        # Multi-run robustness & factors comparison: Fixed-Target (run_2) must beat LeJEPA+SIGReg (run_0) on task_B!
        m_rob = post_json("/api/compare_multi_robustness", {"target": "task_B"})
        assert m_rob["results"]["run_2"]["clean_score"] > m_rob["results"]["run_0"]["clean_score"]

        m_fac = post_json("/api/compare_multi_factors", {"factor_a": "background_A", "factor_b": "task_B"})
        # Fixed-Target preserves substantially more unique task_B variance than pure LeJEPA+SIGReg
        u_sigreg = m_fac["results"]["run_0"]["unique_b"][-1]
        u_fixed = m_fac["results"]["run_2"]["unique_b"][-1]
        assert u_fixed > u_sigreg

        # Leaderboard includes exact SIGReg R_N, TwoNN intrinsic dimension, and gradient summaries
        multi = post_json("/api/compare_multi", {})
        assert multi["has_gradients"] is True
        assert multi["runs"][0]["final_summary"]["sigreg_rn"] is not None
        assert multi["runs"][0]["final_summary"]["intrinsic_dim_twonn"] is not None
        assert multi["runs"][0]["final_summary"]["folding_ratio"] is not None
        assert multi["runs"][0]["final_summary"]["min_grad_cosine"] is not None
    finally:
        server.shutdown()
        server.server_close()



def test_gradient_war_demo_contrasts_balanced_cosmetic_and_conflict(tmp_path):
    from latentlab.demo import run_gradient_war_demo

    stores = run_gradient_war_demo(tmp_path / "gwar", num_samples=80, steps=40, log_every=20, seed=42)
    assert list(stores.keys()) == [
        "Balanced (Penetrating)",
        "Cosmetic Regularizer",
        "Gradient War (High λ)",
    ]

    s_bal = stores["Balanced (Penetrating)"].read_step_summary(40)
    s_cos = stores["Cosmetic Regularizer"].read_step_summary(40)
    s_war = stores["Gradient War (High λ)"].read_step_summary(40)

    assert "cosmetic_regularizer" in {a["kind"] for a in s_cos["anomalies"]}
    assert "grad_conflict" in {a["kind"] for a in s_war["anomalies"]}
    assert "grad_conflict" not in {a["kind"] for a in s_bal["anomalies"]}
    assert s_war["gradients"]["projector"]["grad_cosine"] < -0.45

    # Verify structured report generator & /api/report endpoint
    server, _ = create_server(runs=stores, title="Grad War Report", host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/report",
            data=json.dumps({"probe_target": "class_id"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=15) as resp:
            assert resp.status == 200
            rep = json.loads(resp.read().decode("utf-8"))
        assert len(rep["runs"]) == 3
        assert "Prompt listo para enviar a un LLM" in rep["markdown"]
        war_codes = {r["code"] for r in rep["runs"][2]["recommendations"]}
        assert "grad_conflict" in war_codes
    finally:
        server.shutdown()
        server.server_close()


def test_projector_handles_zero_variance_and_rank1_layers_without_crash():
    from latentlab.projection import Projector

    # Constant pre-data CLS token (zero variance) and strictly rank-1 collapsed layer
    const_mat = np.tile(np.linspace(0.5, 1.5, 16, dtype=np.float32), (60, 1))
    rank1_mat = np.outer(np.linspace(-1.0, 1.0, 60, dtype=np.float32), np.ones(16, dtype=np.float32))

    for method in ("pca", "tsne"):
        c_const = Projector(method=method, dims=2, seed=0).fit_transform(const_mat)
        assert c_const.shape == (60, 2)
        assert np.isfinite(c_const).all()
        assert np.allclose(c_const, 0.0)

        c_rank1 = Projector(method=method, dims=2, seed=0).fit_transform(rank1_mat)
        assert c_rank1.shape == (60, 2)
        assert np.isfinite(c_rank1).all()


