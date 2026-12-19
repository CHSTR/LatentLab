"""Held-out Procrustes retrieval + measurement fixes (numpy-only, no torch required)."""
from __future__ import annotations

import numpy as np

from latentlab import metrics
from latentlab.cli import build_parser
from latentlab.probe import _token_health_stats
from latentlab.report import ReportRunInput, build_report
from latentlab.store import RunStore


def _rotation(d: int, seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q


# ---------------------------------------------------------------- Procrustes retrieval


def test_procrustes_recovers_rotation_and_sits_at_chance_for_unrelated_spaces():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(300, 32))
    b = a @ _rotation(32, 1) + 0.05 * rng.normal(size=(300, 32))
    res = metrics.procrustes_retrieval(a, b, n_repeats=3)
    assert res["top1"] > 0.95
    assert res["mrr"] > 0.95
    assert res["null_permuted_top1"] < 0.1
    assert "no_groups" in res["warnings"]

    unrelated = metrics.procrustes_retrieval(a, rng.normal(size=(300, 32)), n_repeats=3)
    chance = unrelated["chance"]["top1"]
    assert unrelated["top1"] < chance + 0.05
    assert unrelated["lift_over_chance"] < 5.0


def test_group_split_never_puts_one_episode_on_both_sides():
    groups = np.repeat(np.arange(20), 7)
    rng = np.random.default_rng(3)
    for _ in range(10):
        fit_idx, test_idx, grouped = metrics._split_fit_test(groups.size, groups, 0.7, rng)
        assert grouped
        assert set(groups[fit_idx]).isdisjoint(set(groups[test_idx]))
        assert fit_idx.size + test_idx.size == groups.size


def test_episode_retrieval_scores_with_near_duplicate_frames():
    rng = np.random.default_rng(4)
    episodes = np.repeat(np.arange(30), 10)
    base = rng.normal(size=(30, 24))
    a = base[episodes] + 0.01 * rng.normal(size=(300, 24))
    b = base[episodes] @ _rotation(24, 5) + 0.01 * rng.normal(size=(300, 24))
    res = metrics.procrustes_retrieval(a, b, groups=episodes, n_repeats=3)
    assert res["grouped"] is True
    assert res["n_groups"] == 30
    # Frames inside an episode are indistinguishable: exact top-1 ~ 1/10, episode top-1 ~ 1.
    assert res["top1"] < 0.25
    assert res["group_top1"] > 0.9
    assert res["group_chance"] < 0.2


def test_isometry_gap_detects_anisotropic_linear_map_but_not_rotation():
    rng = np.random.default_rng(6)
    a = rng.normal(size=(300, 32))
    q = _rotation(32, 7)
    scales = np.geomspace(1.0, 300.0, 32)
    lin = (a * scales) @ q
    lin = lin + 0.6 * np.sqrt(np.mean(lin**2)) * rng.normal(size=lin.shape)
    res_lin = metrics.procrustes_retrieval(a, lin, n_repeats=3)
    assert res_lin["isometry_gap_top1"] > 0.08
    assert res_lin["isometry_gap_cos"] > 0.1

    rot = a @ q + 0.6 * rng.normal(size=a.shape)
    res_rot = metrics.procrustes_retrieval(a, rot, n_repeats=3)
    assert abs(res_rot["isometry_gap_top1"]) < 0.05


def test_pca_reduction_when_samples_are_few_and_state_error_scale():
    rng = np.random.default_rng(8)
    n = 200
    states = rng.normal(size=(n, 3))
    a = np.tanh(states @ rng.normal(size=(3, 192))) + 0.05 * rng.normal(size=(n, 192))
    b = np.tanh(states @ rng.normal(size=(3, 192))) + 0.05 * rng.normal(size=(n, 192))
    res = metrics.procrustes_retrieval(a, b, states=states, n_repeats=3)
    assert res["k_dims"] < 192
    assert "pca_reduced" in res["warnings"]
    assert res["state_err_top1"] < 0.4

    rand = metrics.procrustes_retrieval(a, rng.normal(size=(n, 192)), states=states, n_repeats=3)
    assert rand["state_err_top1"] > 0.8


def test_procrustes_zero_variance_and_bad_inputs():
    rng = np.random.default_rng(9)
    res = metrics.procrustes_retrieval(np.ones((50, 8)), rng.normal(size=(50, 8)))
    assert res["top1"] is None
    assert "zero_variance" in res["warnings"]
    tiny = metrics.procrustes_retrieval(rng.normal(size=(5, 4)), rng.normal(size=(5, 4)))
    assert "too_few_samples" in tiny["warnings"]


def test_compare_runs_reports_alignment_and_verdict():
    rng = np.random.default_rng(10)
    n = 160
    h = rng.normal(size=(n, 24))
    z = np.tanh(h @ rng.normal(size=(24, 16)) * 0.5)
    q = _rotation(16, 11)
    qh = _rotation(24, 12)
    acts_a = {"h": h, "z": z}
    acts_b = {"h": h @ qh, "z": z @ q}
    groups = np.repeat(np.arange(32), 5)
    res = metrics.compare_runs(["h", "z"], acts_a, ["h", "z"], acts_b, groups=groups)
    final = res["matched"][-1]["cross"]
    assert final["procrustes_top1"] > 0.9
    assert final["procrustes_chance_top1"] is not None
    assert res["alignment"]["grouped"] is True
    assert res["matched"][0]["cross"]["procrustes_top1"] > 0.9
    assert any(v["kind"] == "shared_geometry" for v in res["verdicts"])

    res_off = metrics.compare_runs(["h", "z"], acts_a, ["h", "z"], acts_b, procrustes=False)
    assert res_off["alignment"] is None
    assert res_off["matched"][-1]["cross"]["procrustes_top1"] is None


# ---------------------------------------------------------------- measurement fixes


def test_constant_guard_is_relative_to_scale():
    rng = np.random.default_rng(12)
    tiny = rng.normal(size=(64, 16)) * 1e-6  # legitimate but small-scale activations
    g_tiny = metrics.layer_geometry(tiny)
    assert not g_tiny["zero_variance"]
    assert g_tiny["dead_dim_fraction"] == 0.0
    assert g_tiny["effective_rank"] > 10

    cls_token = np.tile(rng.normal(size=(1, 16)) * 50.0, (64, 1))
    cls_token = cls_token + 1e-9 * rng.normal(size=cls_token.shape)  # float noise only
    assert metrics.layer_geometry(cls_token)["zero_variance"]


def test_dead_dims_counted_when_they_are_the_majority():
    rng = np.random.default_rng(13)
    x = np.zeros((128, 20))
    x[:, :4] = rng.normal(size=(128, 4))
    x[:, 4:] = 1e-5 * rng.normal(size=(128, 16))  # numerically dead noise channels
    g = metrics.layer_geometry(x)
    assert abs(g["dead_dim_fraction"] - 0.8) < 1e-9


def test_centered_cosine_neighborhoods_ignore_a_shared_offset():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(120, 12))
    shifted = x + 40.0  # same geometry inside a narrow cone
    centered = metrics.neighborhood_preservation(x, shifted, k=8)
    assert centered["centered"] is True
    assert centered["knn_overlap"] > 0.99
    raw = metrics.neighborhood_preservation(x, shifted, k=8, center=False)
    assert raw["knn_overlap"] < centered["knn_overlap"]
    nn_c = metrics.knn_neighbors(shifted, 0, k=5)
    nn_ref = metrics.knn_neighbors(x, 0, k=5)
    assert [d["index"] for d in nn_c] == [d["index"] for d in nn_ref]


def test_classification_probe_reports_ci_and_chance():
    rng = np.random.default_rng(15)
    labels = rng.integers(0, 4, size=200)
    x = np.eye(4)[labels] * 2.0 + 0.5 * rng.normal(size=(200, 4))
    x = np.c_[x, rng.normal(size=(200, 12))] + 25.0  # large offset: centered kNN must still work
    res = metrics.probe_layer(x, labels.tolist(), task="classification")
    assert res["chance_level"] == 0.25
    assert res["linear_ci"]["ci_low"] <= res["linear_score"] <= res["linear_ci"]["ci_high"]
    assert res["knn_ci"]["ci_low"] is not None
    assert res["knn_score"] > 0.8


def test_sigreg_raw_statistic_sees_offset_and_scale():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(400, 16))
    shape = metrics.sigreg_characteristic_stats(x + 3.0)
    raw = metrics.sigreg_characteristic_stats(x + 3.0, normalize=False)
    assert shape["rn"] < 3.0
    assert raw["rn"] > 10.0 * shape["rn"]
    g = metrics.layer_geometry(x * 4.0)
    assert g["sigreg_rn_raw"] > g["sigreg_rn"]


def test_effective_rank_ln_ignores_massive_activation_channel():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(300, 64))
    x[:, 5] = 150.0 + 30.0 * rng.normal(size=300)  # massive activation with per-sample magnitude
    g = metrics.layer_geometry(x)
    assert g["effective_rank"] < 3.0
    assert g["effective_rank_ln"] > 30.0


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(200, 192))
    g = metrics.layer_geometry(x)
    boot = metrics.bootstrap_layer_geometry(x, n_boot=20, seed=1)
    ci = boot["effective_rank"]
    assert ci["bias"] < 0  # duplicated rows lower the rank of a resample
    assert ci["ci_low"] <= g["effective_rank"] <= ci["ci_high"]


def test_token_health_separates_shared_offset_from_oversmoothing():
    rng = np.random.default_rng(19)
    offset = rng.normal(size=(1, 1, 32)) * 10.0
    diverse = offset + rng.normal(size=(4, 49, 32))
    stats = _token_health_stats(diverse)
    assert stats["token_dc_fraction"] > 0.6
    assert stats["token_residual_erank"] > 20.0
    smooth = np.repeat(rng.normal(size=(4, 1, 32)), 49, axis=1)
    stats_s = _token_health_stats(smooth)
    assert stats_s["token_residual_erank"] == 0.0
    assert stats_s["token_dc_fraction"] > 0.999

    x = rng.normal(size=(40, 8))
    hooks = {
        "blocks.3": {"token_cosine_mean": 0.93, "token_residual_erank": 20.0, "token_dc_fraction": 0.9, "num_tokens": 49},
        "blocks.9": {"token_cosine_mean": 0.97, "token_residual_erank": 1.4, "token_dc_fraction": 0.99, "num_tokens": 49},
        "patch_embed": {"token_cosine_mean": 0.99, "num_tokens": 49},
    }
    layers = ["patch_embed", "blocks.3", "blocks.9"]
    geom = {name: metrics.layer_geometry(x) for name in layers}
    found = metrics.detect_anomalies(layers, geom, {}, hook_stats=hooks)
    kinds = {(f["kind"], f["layers"][0]) for f in found}
    assert ("token_dc", "blocks.3") in kinds
    assert ("oversmoothing", "blocks.9") in kinds
    assert not any(layer == "patch_embed" for kind, layer in kinds if kind in {"oversmoothing", "token_dc"})


# ---------------------------------------------------------------- report + CLI


def _write_runs(tmp_path):
    rng = np.random.default_rng(20)
    n_ep, frames = 20, 8
    n = n_ep * frames
    episode = np.repeat(np.arange(n_ep), frames)
    state = np.cumsum(rng.normal(scale=0.1, size=(n, 3)), axis=0)
    meta = {"episode": episode.tolist(), "agent_xy": state[:, :2].tolist(), "block_angle": state[:, 2].tolist()}

    def feats(seed: int, noise: float) -> np.ndarray:
        r = np.random.default_rng(seed)
        return (np.tanh(state @ r.normal(size=(3, 48))) + noise * r.normal(size=(n, 48))).astype(np.float32)

    grads_bad = {
        "backbone": {"grad_cosine": 0.1, "reg_grad_norm": 6.0, "task_grad_norm": 1.0, "reg_to_task_ratio": 6.0},
        "head": {"grad_cosine": 0.1, "reg_grad_norm": 1.0, "task_grad_norm": 0.25, "reg_to_task_ratio": 4.0},
    }
    stores = {}
    for name, seed, noise, scal, grads in (
        ("ref", 1, 0.05, {"rollout_mse_h5": 0.4}, None),
        ("other", 2, 0.05, {"rollout_mse_h5": 0.6}, grads_bad),
        ("init", 3, 0.8, {"rollout_mse_h5": 1.5}, None),
    ):
        st = RunStore(tmp_path / name, name=name)
        st.set_samples(n, metadata=meta)
        step = 0 if name == "init" else 100
        st.log_step(step, {"backbone": feats(seed + 10, noise), "head": feats(seed, noise)}, scalars=scal, grad_stats=grads)
        stores[name] = st
    return stores


def test_report_alignment_section_and_decoupled_regularization_rules(tmp_path):
    stores = _write_runs(tmp_path)
    entries = [
        ReportRunInput(id="other", label="Other", store=stores["other"]),
        ReportRunInput(id="ref", label="Ref", store=stores["ref"]),
        ReportRunInput(id="init", label="Init", store=stores["init"]),
    ]
    rep = build_report(entries, probe_targets=["agent_xy", "block_angle"], compute_bootstrap=False)
    al = rep["alignment"]
    assert al["reference"] == "Ref"
    assert al["group_col"] == "episode"
    assert al["state_cols"] == ["agent_xy", "block_angle"]
    labels = {row["label"] for row in al["rows"]}
    assert labels == {"Other", "Init"}
    for row in al["rows"]:
        assert row["z"]["grouped"] is True
        assert row["z"]["top1"] is not None
    md = rep["markdown"]
    assert "Alineación entre corridas" in md
    assert "Prompt listo para enviar a un LLM" in md
    assert "R_N crudo" in md and "Rank LN" in md

    other = next(r for r in rep["runs"] if r["label"] == "Other")
    codes = {rec["code"] for rec in other["recommendations"]}
    assert "reg_dominance" in codes
    assert "grad_amplification" in codes
    assert "over_regularization_folding" not in codes

    no_align = build_report(entries, probe_targets=["agent_xy"], compute_bootstrap=False, align=False)
    assert no_align["alignment"] is None
    assert "Alineación entre corridas" not in no_align["markdown"]


def test_cli_report_accepts_alignment_flags():
    args = build_parser().parse_args(
        [
            "report",
            "--runs",
            "A=./a",
            "B=./b",
            "--probe-targets",
            "agent_xy",
            "block_pose",
            "--group-col",
            "episode",
            "--state-col",
            "agent_xy",
            "block_pose",
            "--align-ref",
            "A",
        ]
    )
    assert args.probe_targets == ["agent_xy", "block_pose"]
    assert args.group_col == "episode"
    assert args.state_col == ["agent_xy", "block_pose"]
    assert args.align is True and args.align_ref == "A"
    assert build_parser().parse_args(["report", "--run", "./a", "--no-align"]).align is False
    serve_args = build_parser().parse_args(["serve", "--run", "./a", "--group-col", "traj_id"])
    assert serve_args.group_col == "traj_id"


# ---------------------------------------------------------------- grouped probes


def _episodic_data(n_ep: int = 30, frames: int = 8, d: int = 32, seed: int = 0):
    """Frames of one episode are near-duplicates; the latent carries no state beyond episode identity."""
    rng = np.random.default_rng(seed)
    episodes = np.repeat(np.arange(n_ep), frames)
    ep_code = rng.normal(size=(n_ep, d))
    x = ep_code[episodes] + 0.05 * rng.normal(size=(n_ep * frames, d))
    state = rng.normal(size=(n_ep, 2))[episodes] + 0.02 * rng.normal(size=(n_ep * frames, 2))
    return x, state, episodes


def test_grouped_probe_removes_near_duplicate_leakage():
    x, state, episodes = _episodic_data()
    leaky = metrics.probe_layer(x, state.tolist())
    clean = metrics.probe_layer(x, state.tolist(), groups=episodes)
    assert leaky["grouped"] is False and clean["grouped"] is True
    assert clean["n_groups"] == 30
    # Per-sample folds let kNN find the twin frame of the same episode.
    assert leaky["knn_score"] > 0.8
    assert clean["knn_score"] < 0.3
    assert len(clean["alphas_chosen"]) >= 2


def test_cv_splits_keep_groups_disjoint_and_stratify():
    groups = np.repeat(np.arange(12), 6)
    labels = np.tile(np.arange(3), 24)
    splits, grouped = metrics._cv_splits(groups.size, 5, 0, groups=groups, stratify=labels)
    assert grouped
    seen = np.zeros(groups.size, dtype=int)
    for tr, va in splits:
        assert set(groups[tr]).isdisjoint(set(groups[va]))
        seen[va] += 1
    assert np.all(seen == 1)


def test_episode_id_probe_is_ill_posed_under_grouped_split():
    x, _, episodes = _episodic_data()
    res = metrics.probe_layer(x, episodes.tolist(), groups=episodes)
    assert res["ill_posed"] == "classes_unseen_in_training_folds"
    assert res["linear_score"] is None
    by_depth = metrics.probe_by_depth(["z"], {"z": x}, episodes.tolist(), groups=episodes)
    assert by_depth["ill_posed"] == "classes_unseen_in_training_folds"


def test_cluster_bootstrap_ci_is_wider_than_iid_for_episodes():
    rng = np.random.default_rng(3)
    episodes = np.repeat(np.arange(15), 10)
    y = rng.normal(size=(15, 1))[episodes] + 0.1 * rng.normal(size=(150, 1))
    pred = y + rng.normal(size=(15, 1))[episodes] * 0.6
    iid = metrics._bootstrap_r2_ci(y, pred, n_boot=200, seed=0)
    clus = metrics._bootstrap_r2_ci(y, pred, n_boot=200, seed=0, groups=episodes)
    assert (clus["ci_high"] - clus["ci_low"]) > 1.5 * (iid["ci_high"] - iid["ci_low"])


def test_factor_decomposition_skips_grouping_for_episode_level_categories():
    x, _, episodes = _episodic_data(n_ep=12)
    background = (episodes % 3).tolist()  # constant inside each episode
    res = metrics.factor_variance_decomposition(x, background, groups=episodes)
    assert res["grouped"] is False
    assert res["group_split_skipped"] == "categorical_factor_nested_in_groups"
    assert res["var_explained_by_a"] is not None


def test_store_uses_episode_groups_for_directional_cv(tmp_path):
    x, state, episodes = _episodic_data()
    st = RunStore(tmp_path / "run", name="run")
    st.set_samples(x.shape[0], metadata={"episode": episodes.tolist(), "state": state.tolist()})
    rng = np.random.default_rng(1)
    summary = st.log_step(0, {"h": x.astype(np.float32), "z": (x @ rng.normal(size=(32, 8))).astype(np.float32)})
    assert summary["cv_group_col"] == "episode"


def test_report_uses_grouped_probes_and_never_autopicks_episode(tmp_path):
    stores = _write_runs(tmp_path)
    entries = [ReportRunInput(id=k, label=k, store=v) for k, v in stores.items()]
    rep = build_report(entries, compute_bootstrap=False, align=False)
    assert "episode" not in rep["probe_targets"]
    first = next(iter(rep["runs"][0]["probes"].values()))
    assert first["grouped"] is True and first["group_col"] == "episode"
    assert "CV agrupada por `episode`" in rep["markdown"]

    bad = build_report(entries, probe_targets=["episode"], compute_bootstrap=False, align=False)
    assert bad["runs"][0]["probes"]["episode"]["ill_posed"]
    assert "Probe mal planteado" in bad["markdown"]


def test_hotspot_ignores_early_cone_that_recovers(tmp_path):
    rng = np.random.default_rng(5)
    n = 120

    def cone(d=32):
        return (50.0 + 0.0 * rng.normal(size=(1, d)) + 0.3 * rng.normal(size=(n, 3)) @ rng.normal(size=(3, d))).astype(np.float32)

    def healthy(d=32):
        return rng.normal(size=(n, d)).astype(np.float32)

    cases = {
        "recovers": {"b0": cone(), "b1": cone(), "b2": healthy(), "z": healthy(16)},
        "persists": {"b0": cone(), "b1": cone(), "b2": cone(), "z": healthy(16)},
    }
    out = {}
    for name, acts in cases.items():
        st = RunStore(tmp_path / name, name=name)
        st.set_samples(n)
        st.log_step(10, acts)
        rep = build_report([ReportRunInput(id=name, label=name, store=st)], compute_bootstrap=False)
        out[name] = rep["runs"][0]
    assert out["recovers"]["hotspot_layer"] is None
    assert out["persists"]["hotspot_layer"] == "b0"
    assert "persiste hasta `b2`" in out["persists"]["hotspot_reason"]
    assert "step 0" in out["persists"]["hotspot_reason"]
