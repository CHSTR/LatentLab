from __future__ import annotations

import numpy as np
import pytest

from latentlab import metrics


def test_centered_energy_fraction_is_dimension_invariant():
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 1.0, size=(80, 16)) + 1.5
    # Pad with zeros to 256 dims -> exact same geometric energy ratio!
    padded = np.hstack([base, np.zeros((80, 240))])
    g1 = metrics.layer_geometry(base)
    g2 = metrics.layer_geometry(padded)
    assert 0.0 < g1["centered_energy_fraction"] < 1.0
    assert g1["centered_energy_fraction"] == pytest.approx(
        g2["centered_energy_fraction"], rel=1e-6, abs=1e-6
    )


def test_anisotropy_matches_exact_bruteforce():
    rng = np.random.default_rng(1)
    X = rng.normal(0.0, 1.0, size=(40, 24)) + 0.8
    g = metrics.layer_geometry(X)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    U = X / norms
    cos_mat = U @ U.T
    mask = ~np.eye(len(X), dtype=bool)
    expected = float(cos_mat[mask].mean())
    assert g["anisotropy_raw"] == pytest.approx(expected, abs=1e-10)


def test_unbiased_cka_resists_small_n_large_d_inflation():
    rng = np.random.default_rng(2)
    # Classic trap: N=30 << D=512 independent random matrices.
    # Biased CKA would be ~0.95+, unbiased CKA must stay near 0!
    X = rng.normal(size=(30, 512))
    Y = rng.normal(size=(30, 512))
    cka = metrics.unbiased_linear_cka(X, Y)
    assert cka is not None
    assert cka < 0.2

    # Orthogonal transform + isotropic scaling -> CKA == 1.0
    q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    A = rng.normal(size=(50, 32))
    B = 3.5 * (A @ q) + 10.0
    assert metrics.unbiased_linear_cka(A, B) == pytest.approx(1.0, abs=1e-6)

    # Too few samples -> None (no fake biased score)
    assert metrics.unbiased_linear_cka(A[:3], B[:3]) is None


def test_directional_analysis_exposes_asymmetric_hidden_variance():
    rng = np.random.default_rng(3)
    n = 160
    kept = rng.normal(size=(n, 8))
    dropped = rng.normal(size=(n, 8))
    # Internal layer L has [kept (8D), dropped (8D)]; final Z keeps full 8D subspace of `kept`
    L = np.hstack([kept, dropped])
    W = rng.normal(size=(8, 8))
    Z = kept @ W

    res = metrics.directional_analysis(L, Z)
    assert res["r2_layer_to_ref"] > 0.95
    assert 0.35 < res["r2_ref_to_layer"] < 0.65
    assert 0.35 < res["hidden_variance_fraction"] < 0.65
    assert res["asymmetry"] > 0.35

    # Per-sample error reconstructing L from Z should track ||dropped_i|| strongly
    err = np.asarray(res["per_sample_hidden_error"])
    dropped_norms = np.linalg.norm(dropped, axis=1)
    corr = float(np.corrcoef(err, dropped_norms)[0, 1])
    assert corr > 0.85


def test_neighborhood_preservation_and_probe_by_depth():
    rng = np.random.default_rng(4)
    n = 120
    labels = rng.integers(0, 3, size=n)
    hidden_cont = rng.uniform(-2.0, 2.0, size=n)

    # L1 encodes both class and hidden_cont; Z keeps class but drops hidden_cont
    l1 = np.zeros((n, 16), dtype=np.float64)
    for i in range(n):
        l1[i, labels[i] * 3 : (labels[i] + 1) * 3] = 2.0
    l1[:, 10:14] = hidden_cont[:, None] * 1.5
    l1 += rng.normal(0.0, 0.2, size=l1.shape)

    z = l1[:, :9] + rng.normal(0.0, 0.1, size=(n, 9))

    nb = metrics.neighborhood_preservation(l1, z, k=8)
    assert 0.0 <= nb["knn_overlap"] <= 1.0
    assert 0.0 <= nb["trustworthiness"] <= 1.0
    assert 0.0 <= nb["continuity"] <= 1.0
    assert len(nb["per_sample_distortion"]) == n

    probe_cls = metrics.probe_by_depth(["L1", "Z"], {"L1": l1, "Z": z}, labels)
    assert probe_cls["task"] == "classification"
    assert probe_cls["linear_scores"][0] > 0.9
    assert probe_cls["linear_scores"][1] > 0.9

    probe_hid = metrics.probe_by_depth(["L1", "Z"], {"L1": l1, "Z": z}, hidden_cont)
    assert probe_hid["task"] == "regression"
    assert probe_hid["peak_layer"] == "L1"
    assert probe_hid["linear_scores"][0] > 0.9
    assert probe_hid["linear_scores"][1] < 0.25
    assert probe_hid["drop_to_final"] > 0.65


def test_detect_anomalies_flags_key_pathologies():
    layers = ["b0", "b1", "Z"]
    geometry = {
        "b0": {"n": 40, "dim": 64, "warnings": ["rank_capped_by_n"], "effective_rank_ratio": 0.7, "anisotropy_raw": 0.2},
        "b1": {"n": 40, "dim": 64, "warnings": ["rank_capped_by_n"], "effective_rank_ratio": 0.12, "anisotropy_raw": 0.85},
        "Z": {"n": 40, "dim": 16, "warnings": [], "effective_rank_ratio": 0.45, "anisotropy_raw": 0.15},
    }
    directional = {
        "b0": {"hidden_variance_fraction": 0.55, "r2_layer_to_ref": 0.9, "r2_ref_to_layer": 0.45, "asymmetry": 0.45},
        "b1": {"hidden_variance_fraction": 0.10, "r2_layer_to_ref": 0.9, "r2_ref_to_layer": 0.9, "asymmetry": 0.0},
        "Z": {"hidden_variance_fraction": 0.0, "r2_layer_to_ref": 1.0, "r2_ref_to_layer": 1.0, "asymmetry": 0.0},
    }
    hooks = {
        "b0": {"token_norm_max_ratio": 8.2, "residual_update_ratio": 0.01},
        "b1": {"bn_var_ratio": 3.5},
    }
    findings = metrics.detect_anomalies(layers, geometry, directional, hook_stats=hooks, ref_layer="Z")
    kinds = {f["kind"] for f in findings}
    assert {
        "sample_warning",
        "hidden_variance",
        "masked_collapse",
        "anisotropy",
        "token_sink",
        "dead_block",
        "bn_drift",
    } <= kinds


def test_regularizer_geometry_decorrelation_and_gaussianity():
    rng = np.random.default_rng(11)
    # Isotropic Gaussian: low off-diagonal correlation, low |excess kurtosis|, low var CV
    gauss = rng.normal(0.0, 1.0, size=(300, 24))
    g_gauss = metrics.layer_geometry(gauss)
    assert g_gauss["offdiag_corr_rms"] < 0.12
    assert g_gauss["mean_abs_excess_kurtosis"] < 0.45
    assert g_gauss["var_uniformity_cv"] < 0.15

    # Redundant / heavy-tailed representation: high off-diag correlation & high kurtosis
    base = rng.standard_t(df=3, size=(300, 2))
    redundant = np.hstack([base @ rng.normal(size=(2, 24))])
    g_red = metrics.layer_geometry(redundant)
    assert g_red["offdiag_corr_rms"] > 0.55
    assert g_red["mean_abs_excess_kurtosis"] > 1.0


def test_sigreg_characteristic_function_distinguishes_gaussian_from_collapsed():
    rng = np.random.default_rng(21)
    # Standard isotropic Gaussian should sit close to the finite-N floor (~0.72)
    gauss = rng.normal(0.0, 1.0, size=(256, 16))
    s_gauss = metrics.sigreg_characteristic_stats(gauss)
    assert s_gauss["rn"] is not None
    assert s_gauss["finite_n_floor"] > 0.5
    assert s_gauss["rn"] < 3.0
    assert s_gauss["cf_mae"] < 0.08

    # Bimodal / collapsed binary sign code deviates strongly from Gaussian CF
    bimodal = rng.choice([-1.0, 1.0], size=(256, 1))
    s_bi = metrics.sigreg_characteristic_stats(bimodal)
    assert s_bi["rn"] > s_gauss["rn"] * 3.0
    assert s_bi["cf_mae"] > 0.15


def test_readout_robustness_exposes_microscopic_fragile_encoding():
    rng = np.random.default_rng(22)
    n = 200
    bg = rng.choice([-1.0, 1.0], size=n)
    task = rng.choice([-1.0, 1.0], size=n)

    # Chen (2026) Fig. 2 construction: Z_t = sqrt(1 - t^2) * A + t * D
    # Fragile code (t = 0.02): clean probe still high, but collapses immediately under noise!
    t_fragile = 0.02
    z_fragile = (np.sqrt(1 - t_fragile**2) * bg + t_fragile * task)[:, None]
    # Add second column with bg so linear probe can separate bg and task cleanly at sigma=0
    x_fragile = np.column_stack([bg, z_fragile])

    # Robust code (t = 0.7): survives substantial readout noise
    t_robust = 0.7
    z_robust = (np.sqrt(1 - t_robust**2) * bg + t_robust * task)[:, None]
    x_robust = np.column_stack([bg, z_robust])

    r_frag = metrics.readout_robustness(x_fragile, (task > 0).astype(int), repeats=2)
    r_rob = metrics.readout_robustness(x_robust, (task > 0).astype(int), repeats=2)

    assert r_frag["clean_score"] > 0.95
    assert r_rob["clean_score"] > 0.95
    assert r_frag["fragile"] is True
    assert r_rob["fragile"] is False
    assert r_frag["sigma_50"] < 0.08
    assert r_rob["sigma_50"] > 0.5


def test_factor_variance_decomposition_detects_background_hijacking():
    rng = np.random.default_rng(23)
    n = 200
    bg = rng.integers(0, 5, size=n)
    task = rng.integers(0, 4, size=n)
    bg_oh = np.eye(5)[bg]
    task_oh = np.eye(4)[task]

    # Hijacked representation: 95% background A, tiny task B
    z_hijacked = bg_oh @ rng.normal(size=(5, 8)) * 3.0 + task_oh @ rng.normal(size=(4, 8)) * 0.1
    # Balanced representation: strong task B variance beyond background A
    z_balanced = bg_oh @ rng.normal(size=(5, 8)) * 0.6 + task_oh @ rng.normal(size=(4, 8)) * 2.0

    d_hi = metrics.factor_variance_decomposition(z_hijacked, bg, task)
    d_ba = metrics.factor_variance_decomposition(z_balanced, bg, task)

    assert d_hi["var_explained_by_a"] > 0.85
    assert d_hi["h_fraction"] < 0.15
    assert d_hi["unique_b_fraction"] < 0.05

    assert d_ba["h_fraction"] > 0.70
    assert d_ba["unique_b_fraction"] > 0.60


def test_twonn_detects_curled_1d_manifold_with_high_linear_rank():
    rng = np.random.default_rng(31)
    # 1D closed Fourier curve curled through 16 ambient dimensions:
    # Linear Effective Rank is inflated (~16), but true intrinsic dimension is ~1!
    t = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=320))
    cols = []
    for k in range(1, 9):
        cols.append(np.cos(k * t))
        cols.append(np.sin(k * t))
    curled = np.column_stack(cols)
    g_curled = metrics.layer_geometry(curled)

    assert g_curled["effective_rank"] > 10.0
    assert g_curled["intrinsic_dim_twonn"] is not None
    assert g_curled["intrinsic_dim_twonn"] < 1.8
    assert g_curled["folding_ratio"] is not None
    assert g_curled["folding_ratio"] > 5.0

    # Anomaly detector must flag non-linear manifold folding on this layer
    findings = metrics.detect_anomalies(
        ["curled", "Z"],
        {"curled": g_curled, "Z": g_curled},
        {
            "curled": {"hidden_variance_fraction": 0.0},
            "Z": {"hidden_variance_fraction": 0.0},
        },
        ref_layer="Z",
    )
    assert any(f["kind"] == "manifold_folding" for f in findings)

    # Control: true 6D isotropic Gaussian embedded linearly in 24D -> TwoNN ~ 6, low folding ratio
    q, _ = np.linalg.qr(rng.normal(size=(24, 6)))
    flat_6d = rng.normal(0.0, 1.0, size=(420, 6)) @ q.T
    g_flat = metrics.layer_geometry(flat_6d)
    assert g_flat["intrinsic_dim_twonn"] is not None
    assert 4.5 < g_flat["intrinsic_dim_twonn"] < 7.8
    assert g_flat["folding_ratio"] is not None
    assert g_flat["folding_ratio"] < 1.8


def test_gradient_conflict_stats_and_anomalies():
    rng = np.random.default_rng(41)
    gt = rng.normal(size=(40, 16))
    # Opposing regularizer gradient -> cos ~ -1, high cancel_ratio, conflict_fraction ~ 1.0
    gr_opp = -1.2 * gt
    s_opp = metrics.gradient_conflict_stats(gt, gr_opp)
    assert s_opp["grad_cosine"] == pytest.approx(-1.0, abs=1e-6)
    assert s_opp["reg_to_task_ratio"] == pytest.approx(1.2, abs=1e-6)
    assert s_opp["cancel_ratio"] > 0.85
    assert s_opp["conflict_fraction"] == pytest.approx(1.0, abs=1e-6)

    # Exact orthogonal gradients -> cos ~ 0
    u, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    a = np.hstack([rng.normal(size=(40, 8)), np.zeros((40, 8))]) @ u.T
    b = np.hstack([np.zeros((40, 8)), rng.normal(size=(40, 8))]) @ u.T
    s_orth = metrics.gradient_conflict_stats(a, b)
    assert abs(s_orth["grad_cosine"]) < 1e-6

    # Anomaly detector catches grad_conflict, cosmetic_regularizer, and task_drowning
    layers = ["b0", "b1", "proj"]
    geom = {l: {"n": 40, "dim": 16, "warnings": [], "effective_rank_ratio": 0.6, "anisotropy_raw": 0.1} for l in layers}
    dire = {l: {"hidden_variance_fraction": 0.0} for l in layers}
    grad_stats = {
        "b0": {"task_grad_norm": 1.0, "reg_grad_norm": 0.01, "grad_cosine": 0.0, "reg_to_task_ratio": 0.01},
        "b1": {"task_grad_norm": 1.0, "reg_grad_norm": 0.8, "grad_cosine": -0.65, "reg_to_task_ratio": 0.8},
        "proj": {"task_grad_norm": 0.2, "reg_grad_norm": 1.5, "grad_cosine": -0.1, "reg_to_task_ratio": 7.5},
    }
    findings = metrics.detect_anomalies(layers, geom, dire, grad_stats=grad_stats, ref_layer="proj")
    kinds = {f["kind"] for f in findings}
    assert {"grad_conflict", "cosmetic_regularizer", "task_drowning"} <= kinds


def test_zero_variance_guard_prevents_false_cone_and_hidden_alerts():
    rng = np.random.default_rng(51)
    # Constant pre-data CLS token across all N samples (identical rows)
    const_cls = np.tile(np.linspace(0.5, 1.5, 16, dtype=np.float32), (120, 1))
    healthy = rng.normal(0.0, 1.0, size=(120, 16)).astype(np.float32)

    g_const = metrics.layer_geometry(const_cls)
    g_ok = metrics.layer_geometry(healthy)
    assert g_const["zero_variance"] is True
    assert g_const["centered_energy_fraction"] == 0.0
    assert g_const["effective_rank"] == 0.0
    assert g_const["sigreg_rn"] is None

    # Directional analysis must NOT claim 100% hidden variance on a constant layer
    d_const = metrics.directional_analysis(const_cls, healthy)
    assert d_const["zero_variance"] is True
    assert d_const["hidden_variance_fraction"] == 0.0

    # Neighborhood preservation must return None cleanly instead of noisy ties
    nb_const = metrics.neighborhood_preservation(const_cls, healthy, k=8)
    assert nb_const["zero_variance"] is True
    assert nb_const["knn_overlap"] is None

    # Anomaly detector flags info 'zero_variance', NEVER false cone/rank/hidden alerts
    findings = metrics.detect_anomalies(
        ["embeddings", "proj"],
        {"embeddings": g_const, "proj": g_ok},
        {"embeddings": d_const, "proj": {"hidden_variance_fraction": 0.0}},
        ref_layer="proj",
    )
    kinds = {f["kind"] for f in findings}
    assert "zero_variance" in kinds
    assert "anisotropy" not in kinds
    assert "rank_collapse" not in kinds
    assert "hidden_variance" not in kinds


def test_cone_alert_uses_cef_and_centered_erank():
    rng = np.random.default_rng(52)
    # Benign mean offset: high raw cosine (~0.80), but full centered rank & healthy CEF (~0.45)
    # Wait: if X = 1.0 + N(0, 1), E[||X - mu||^2] / E[||X||^2] = D / (D + D) = 0.50,
    # while raw pairwise cosine ~ 0.50. Use mean=1.8 -> CEF ~ 0.24 vs mean=5.0 -> CEF ~ 0.038 (true cone).
    n, d = 160, 16
    x_benign = rng.normal(0.0, 1.0, size=(n, d)) + 1.0  # CEF ~ 0.50, full centered rank
    g_benign = metrics.layer_geometry(x_benign)
    assert g_benign["centered_energy_fraction"] > 0.35
    assert g_benign["effective_rank_ratio"] > 0.65
    f_benign = metrics.detect_anomalies(
        ["h", "z"],
        {"h": g_benign, "z": g_benign},
        {"h": {"hidden_variance_fraction": 0.0}, "z": {"hidden_variance_fraction": 0.0}},
        ref_layer="z",
    )
    assert not any(f["kind"] == "anisotropy" for f in f_benign)

    # True severe cone: tiny centered energy (CEF < 0.05) + collapsed centered rank
    z_1d = rng.normal(0.0, 0.05, size=(n, 1)) @ rng.normal(size=(1, d))
    x_cone = np.ones((n, d)) * 2.0 + z_1d
    g_cone = metrics.layer_geometry(x_cone)
    assert g_cone["centered_energy_fraction"] < 0.05
    f_cone = metrics.detect_anomalies(
        ["h", "z"],
        {"h": g_cone, "z": g_cone},
        {"h": {"hidden_variance_fraction": 0.0}, "z": {"hidden_variance_fraction": 0.0}},
        ref_layer="z",
    )
    assert any(f["kind"] == "anisotropy" and f["severity"] == "alert" for f in f_cone)


def test_same_nd_gaussian_reference_and_bootstrap_ci():
    rng = np.random.default_rng(53)
    x = rng.normal(0.0, 1.0, size=(200, 24)).astype(np.float32)
    g = metrics.layer_geometry(x)
    gref = g["gaussian_ref"]
    assert gref is not None
    assert gref["n"] == 200 and gref["dim"] == 24
    # Observed isotropic Gaussian should sit close to its exact (N, D) Gaussian null
    assert 0.85 < g["effective_rank_vs_gauss"] < 1.15
    assert gref["centered_energy_fraction"] > 0.95

    boot = metrics.bootstrap_layer_geometry(x, n_boot=40, seed=7)
    for key in ("effective_rank", "centered_energy_fraction", "sigreg_rn"):
        ci = boot[key]
        assert ci["ci_low"] is not None and ci["ci_high"] is not None
        assert ci["ci_low"] <= ci["ci_high"]


def test_multi_output_regression_probe_linear_vs_knn_detects_folded_info():
    rng = np.random.default_rng(54)
    n = 300
    # 2D continuous physical coordinates (like agent x, y)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    radius = rng.uniform(0.5, 1.5, size=n)
    y_xy = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])

    # Non-linearly folded embedding: encode (radius, theta) through high-frequency harmonics
    # so a linear readout fails (R^2 ~ 0), while local kNN recovers y_xy accurately!
    x_folded = np.column_stack(
        [
            np.cos(3 * theta) * radius,
            np.sin(3 * theta) * radius,
            np.cos(5 * theta),
            np.sin(5 * theta),
            np.cos(2 * theta + radius),
            np.sin(2 * theta - radius),
            radius**2,
        ]
    )
    res = metrics.probe_layer(x_folded, y_xy, task="regression")
    assert res["task"] == "regression"
    assert res["target_dim"] == 2
    assert res["linear_score"] is not None and res["knn_score"] is not None
    assert res["knn_score"] > res["linear_score"] + 0.15
    assert res["folded_information"] is True
    assert res["linear_ci"]["ci_low"] is not None
    assert res["knn_ci"]["ci_low"] is not None





