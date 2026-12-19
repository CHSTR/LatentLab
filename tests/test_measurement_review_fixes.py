"""Regression tests for the measurement/inference review fixes."""
from __future__ import annotations

import numpy as np

from latentlab import metrics
from latentlab.probe import _token_health_stats
from latentlab.report import ReportRunInput, build_report
from latentlab.store import RunStore


def test_regression_probe_standardizes_outputs_and_reports_components():
    rng = np.random.default_rng(0)
    n = 160
    x = rng.normal(size=(n, 8))
    signal1 = x[:, 0] * 1000.0
    signal2 = x[:, 1] * 0.001
    y = np.c_[signal1, signal2]
    res = metrics.probe_layer(x, y)
    per_dim = res["per_dim_linear_r2"]
    assert per_dim[0] is not None and per_dim[1] is not None
    # Equal-weight average of components, not variance-weighted toward signal1.
    assert abs(res["linear_score"] - float(np.mean(per_dim))) < 1e-9
    assert abs(per_dim[0] - per_dim[1]) < 0.1
    # Scaling one output channel arbitrarily must leave the standardized score unchanged.
    res_scaled = metrics.probe_layer(x, y * np.array([1.0, 1e6]))
    assert abs(res["linear_score"] - res_scaled["linear_score"]) < 1e-3

    y_const = np.c_[signal1, np.ones(n)]
    res_const = metrics.probe_layer(x, y_const)
    assert res_const["per_dim_linear_r2"][0] is not None
    assert res_const["per_dim_linear_r2"][1] is None


def test_paired_r2_difference_uses_shared_episode_resampling():
    rng = np.random.default_rng(1)
    n_ep, frames = 30, 6
    groups = np.repeat(np.arange(n_ep), frames)
    n = groups.size
    target_ss = np.full(n, 2.0)
    errors_a = rng.uniform(0.1, 0.3, size=n)
    errors_b = errors_a + rng.uniform(0.5, 1.0, size=n)
    res = metrics.paired_r2_difference(errors_a, errors_b, target_ss, groups=groups, n_boot=200)
    assert res["diff"] > 0.2
    assert res["ci_low"] > 0.0
    assert res["p_value"] < 0.05
    same = metrics.paired_r2_difference(errors_a, errors_a, target_ss, groups=groups, n_boot=100)
    assert abs(same["diff"]) < 1e-12
    assert same["p_value"] > 0.5


def test_twonn_without_same_episode_neighbors_and_cluster_bootstrap():
    rng = np.random.default_rng(2)
    n_ep, frames, dim = 40, 8, 8
    groups = np.repeat(np.arange(n_ep), frames)
    centers = rng.normal(size=(n_ep, dim)) * 3.0
    t = np.linspace(-1.0, 1.0, frames)
    direction = rng.normal(size=(n_ep, 1, dim))
    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
    x = centers[groups] + 0.15 * (
        t[None, :, None] * direction
        + 0.2 * (t[None, :, None] ** 2) * rng.normal(size=(n_ep, 1, dim))
    ).reshape(n_ep * frames, dim)
    id_all = metrics.intrinsic_dim_twonn(x)
    id_grouped = metrics.intrinsic_dim_twonn(x, groups=groups)
    assert id_all is not None and id_grouped is not None
    assert id_grouped > id_all
    geom = metrics.layer_geometry(x, groups=groups)
    assert geom["twonn_grouped"] is True
    assert geom["intrinsic_dim_twonn"] == id_grouped
    boot = metrics.bootstrap_layer_geometry(x, n_boot=8, seed=3, groups=groups)
    assert boot["effective_rank"]["ci_low"] is not None
    assert boot["intrinsic_dim_twonn"]["ci_low"] is not None


def test_token_health_stats_uses_spread_rows_not_first_eight():
    rng = np.random.default_rng(3)
    tokens = rng.normal(size=(64, 5, 16))
    # First 8 rows are completely smooth (single repeated token); the rest are diverse.
    tokens[:8] = tokens[:8, :1, :]
    stats = _token_health_stats(tokens)
    assert stats["token_residual_erank"] > 1.0


def test_hidden_variance_standardizes_components_and_uses_nested_cv():
    rng = np.random.default_rng(4)
    n = 240
    ref = rng.normal(size=(n, 1))
    layer = np.c_[ref[:, 0], 1e-4 * rng.normal(size=n)]
    res = metrics.directional_analysis(layer, ref)
    # Old variance-weighted R^2 saw only the predictable large-scale component (~1).
    # Equal-weight per-component R^2 averages a perfect dim and an independent dim (~0.5).
    assert 0.2 < res["hidden_variance_fraction"] < 0.8


def test_state_error_is_scale_invariant_after_standardization():
    rng = np.random.default_rng(5)
    n = 160
    states = rng.normal(size=(n, 4))
    states[:, 3] *= 500.0  # mixed units: one channel in pixels/degrees scale
    a = rng.normal(size=(n, 16))
    b = a + 0.1 * rng.normal(size=(n, 16))
    res_a = metrics.procrustes_retrieval(a, b, states=states, n_repeats=3)
    transformed = states.copy()
    transformed[:, 0] += 1000.0
    transformed[:, 3] *= 1e-5
    res_b = metrics.procrustes_retrieval(a, b, states=transformed, n_repeats=3)
    assert abs(res_a["state_err_top1"] - res_b["state_err_top1"]) < 1e-6


def test_report_config_step0_paired_tests_and_no_proxy_outcomes(tmp_path):
    rng = np.random.default_rng(6)
    n_ep, frames = 24, 6
    n = n_ep * frames
    episode = np.repeat(np.arange(n_ep), frames)
    state = np.cumsum(rng.normal(scale=0.2, size=(n, 3)), axis=0)
    angle = rng.uniform(0, 2 * np.pi, size=n)
    meta = {
        "episode": episode.tolist(),
        "agent_xy": state[:, :2].tolist(),
        "block_orientation": np.stack([np.sin(angle), np.cos(angle)], axis=1).tolist(),
    }

    def feats(seed: int, quality: float) -> np.ndarray:
        r = np.random.default_rng(seed)
        signal = np.tanh(state[:, :2] @ r.normal(size=(2, 32)))
        return (signal + quality * r.normal(size=(n, 32))).astype(np.float32)

    stores = {}
    for name, seed, quality, step, sadl in (
        ("a", 1, 0.1, 100, 0.0),
        ("b", 2, 0.2, 100, 0.01),
        ("init", 3, 1.0, 0, 0.0),
    ):
        store = RunStore(
            tmp_path / name,
            name=name,
            model_info={
                "contract": {
                    "seed": 3072,
                    "demand_regularizer": "sigreg",
                    "sigreg_weight": 0.03,
                    "sadl_weight": sadl,
                },
                "pool": "cls",
            },
        )
        store.set_samples(n, metadata=meta)
        store.log_step(
            step,
            {"encoder": feats(seed, quality), "projector": feats(seed + 5, quality)},
            scalars={"pred_loss": 99.0},  # training minibatch scalar, not a held-out outcome
            ref_layer="projector",
        )
        stores[name] = store

    rep = build_report(
        [
            ReportRunInput(id="a", label="A", store=stores["a"]),
            ReportRunInput(id="b", label="B", store=stores["b"]),
            ReportRunInput(id="init", label="Init", store=stores["init"]),
        ],
        probe_targets=["agent_xy", "block_orientation"],
        compute_bootstrap=False,
    )
    assert rep["has_outcomes"] is False
    assert any("Outcomes" in item for item in rep["disabled_diagnostics"])
    assert rep["init_label"] == "Init"
    init_run = next(r for r in rep["runs"] if r["label"] == "Init")
    assert init_run["recommendations"] == []
    assert init_run["hotspot_layer"] is None
    # Differing hyperparameters and single-seed caveat are explicit.
    assert "contract.sadl_weight" in rep["config"]["varying_keys"]
    assert any("semilla" in w for w in rep["config"]["warnings"])
    assert rep["paired_probe_tests"]
    assert all("p_adj" in t for t in rep["paired_probe_tests"])
    # Per-layer CIs and all-pairs alignment matrix are present.
    probe = next(r for r in rep["runs"] if r["label"] == "A")["probes"]["agent_xy"]
    assert "linear_ci" in probe["per_layer"]["projector"]
    assert len(rep["alignment"]["matrix"]["labels"]) == 3
    assert rep["alignment"]["matrix"]["top1"][0][0] == 1.0
    md = rep["markdown"]
    assert "SIN outcomes de evaluación" in md
    assert "Matriz Z top-1" in md
    assert "Empate estadístico" not in md
    assert "Mejor energía centrada interna" not in md
    assert "R_N forma (diag. SIGReg)" in md
    assert "línea base sin diagnóstico de capa crítica" in md or "se usa como línea base" in md
    assert "Configuración y comparabilidad" in md
