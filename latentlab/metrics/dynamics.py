"""World-Model dynamics & open-loop rollout diagnostics.

Measures how accurately, stably, and controllably a latent transition predictor
rolls forward over horizon h = 1..H:
  1. Normalized compounding drift vs persistence baseline (with episode-bootstrap CIs)
  2. Rollout collapse curve (effective rank & variance ratio over h)
  3. Horizon state decodability R^2(h) (episode-grouped CV probe trained on z_real, evaluated on z_pred_h)
  4. Action sensitivity / counterfactual divergence (detects action-blind predictors)
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from latentlab.metrics._core import (
    _cv_splits,
    _entropy_effective_rank,
    _exact_anisotropy,
    _group_codes,
    _nested_ridge_oof,
    _r2_score,
)
from latentlab.schema.dynamics import normalize_rollout_arrays


def _safe_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _episode_bootstrap_mean_ci(
    values: np.ndarray,
    ep_ids: np.ndarray,
    *,
    n_boot: int = 120,
    seed: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """Mean and 95% cluster-bootstrap CI resampling whole episodes."""
    vals = np.asarray(values, dtype=np.float64)
    eps = np.asarray(ep_ids)
    ok = np.isfinite(vals)
    vals = vals[ok]
    eps = eps[ok]
    if vals.size == 0:
        return None, None, None
    point = float(vals.mean())
    uniq = np.unique(eps)
    if uniq.size < 2 or n_boot <= 0:
        return point, None, None
    ep_means = np.array([vals[eps == u].mean() for u in uniq], dtype=np.float64)
    ep_weights = np.array([np.sum(eps == u) for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, uniq.size, size=(n_boot, uniq.size))
    w = ep_weights[idx]
    m = ep_means[idx]
    denom = np.maximum(w.sum(axis=1), 1.0)
    boots = (w * m).sum(axis=1) / denom
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def _latent_rms_scale(z_anchor: np.ndarray) -> float:
    z = np.asarray(z_anchor, dtype=np.float64)
    ok = np.isfinite(z).all(axis=1)
    z = z[ok]
    if z.shape[0] < 2:
        return 1.0
    zc = z - z.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(zc * zc, axis=1))))
    return rms if rms > 1e-8 else 1.0


def rollout_drift_curve(
    z_real: np.ndarray,
    z_pred: np.ndarray,
    *,
    episode_ids: np.ndarray | None = None,
    n_boot: int = 120,
    seed: int = 0,
    _normalized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute normalized compounding drift d_norm(h), persistence baseline, and centered cosine vs h."""
    norm = _normalized or normalize_rollout_arrays(z_real, z_pred, episode_ids=episode_ids)
    z_anchor = norm["z_anchor"]
    z_true_h = norm["z_true_h"]
    z_pred_h = norm["z_pred_h"]
    valid = norm["valid_mask"]
    eps = norm["episode_ids"]
    H = norm["horizon"]

    rms_scale = _latent_rms_scale(z_anchor)
    mean_vec = np.nanmean(z_anchor, axis=0, keepdims=True)

    horizons = list(range(1, H + 1))
    drift_l2: list[float | None] = []
    drift_norm: list[float | None] = []
    drift_ci_low: list[float | None] = []
    drift_ci_high: list[float | None] = []
    persistence_norm: list[float | None] = []
    skill_vs_persistence: list[float | None] = []
    cosine: list[float | None] = []
    n_valid: list[int] = []

    per_ep_sum: dict[Any, float] = {}
    per_ep_cnt: dict[Any, int] = {}
    per_ep_max: dict[Any, tuple[float, int]] = {}

    for hi, h in enumerate(horizons):
        m = valid[:, hi]
        cnt = int(m.sum())
        n_valid.append(cnt)
        if cnt == 0:
            drift_l2.append(None)
            drift_norm.append(None)
            drift_ci_low.append(None)
            drift_ci_high.append(None)
            persistence_norm.append(None)
            skill_vs_persistence.append(None)
            cosine.append(None)
            continue

        zt = z_true_h[m, hi, :].astype(np.float64)
        zp = z_pred_h[m, hi, :].astype(np.float64)
        za = z_anchor[m, :].astype(np.float64)
        ep_m = eps[m]

        err = np.linalg.norm(zp - zt, axis=1)
        err_n = err / rms_scale
        pers_n = np.linalg.norm(za - zt, axis=1) / rms_scale

        pt, lo, hi_ci = _episode_bootstrap_mean_ci(err_n, ep_m, n_boot=n_boot, seed=seed + h)
        pers_mean = float(pers_n.mean())

        # Centered cosine similarity
        ztc = zt - mean_vec
        zpc = zp - mean_vec
        denom = np.linalg.norm(ztc, axis=1) * np.linalg.norm(zpc, axis=1)
        good_c = denom > 1e-8
        cos_val = float(np.sum(ztc[good_c] * zpc[good_c], axis=1).dot(1.0 / denom[good_c]) / good_c.sum()) if good_c.any() else None

        drift_l2.append(float(err.mean()))
        drift_norm.append(pt)
        drift_ci_low.append(lo)
        drift_ci_high.append(hi_ci)
        persistence_norm.append(pers_mean)
        skill = (1.0 - pt / pers_mean) if (pt is not None and pers_mean > 1e-8) else None
        skill_vs_persistence.append(_safe_float(skill))
        cosine.append(_safe_float(cos_val))

        # Per-episode aggregation
        for u in np.unique(ep_m):
            em = float(err_n[ep_m == u].mean())
            per_ep_sum[u] = per_ep_sum.get(u, 0.0) + em
            per_ep_cnt[u] = per_ep_cnt.get(u, 0) + 1
            prev_max = per_ep_max.get(u)
            if prev_max is None or em > prev_max[0]:
                per_ep_max[u] = (em, h)

    beats_until = 0
    for h, dn, pn in zip(horizons, drift_norm, persistence_norm):
        if dn is not None and pn is not None and dn < pn:
            beats_until = h
        else:
            break

    episode_drift = []
    for u, total in per_ep_sum.items():
        c = per_ep_cnt[u]
        mx, peak_h = per_ep_max[u]
        episode_drift.append(
            {
                "episode_id": int(u) if isinstance(u, (int, np.integer)) else str(u),
                "mean_drift_norm": float(total / max(c, 1)),
                "max_drift_norm": float(mx),
                "peak_h": int(peak_h),
            }
        )
    episode_drift.sort(key=lambda r: r["mean_drift_norm"], reverse=True)

    return {
        "horizons": horizons,
        "rms_scale": float(rms_scale),
        "drift_l2": drift_l2,
        "drift_norm": drift_norm,
        "drift_ci_low": drift_ci_low,
        "drift_ci_high": drift_ci_high,
        "persistence_norm": persistence_norm,
        "skill_vs_persistence": skill_vs_persistence,
        "cosine": cosine,
        "n_valid": n_valid,
        "beats_persistence_until_h": int(beats_until),
        "episode_drift": episode_drift[:50],
    }


def rollout_collapse_curve(
    z_real: np.ndarray,
    z_pred: np.ndarray,
    *,
    episode_ids: np.ndarray | None = None,
    _normalized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Track effective rank, variance ratio, and centered anisotropy over h = 0..H."""
    norm = _normalized or normalize_rollout_arrays(z_real, z_pred, episode_ids=episode_ids)
    z_anchor = norm["z_anchor"].astype(np.float64)
    z_true_h = norm["z_true_h"]
    z_pred_h = norm["z_pred_h"]
    valid = norm["valid_mask"]
    H = norm["horizon"]
    D = norm["dim"]

    def _stats(X: np.ndarray) -> tuple[float | None, float | None, float | None, float | None]:
        ok = np.isfinite(X).all(axis=1)
        X = X[ok]
        if X.shape[0] < 4:
            return None, None, None, None
        Xc = X - X.mean(axis=0, keepdims=True)
        total_var = float(np.mean(np.sum(Xc * Xc, axis=1)))
        _, s, _ = np.linalg.svd(Xc, full_matrices=False)
        erank = float(_entropy_effective_rank(s))
        max_r = float(min(X.shape[0] - 1, D))
        norm_erank = erank / max_r if max_r > 0 else 0.0
        aniso = float(_exact_anisotropy(Xc))
        return erank, norm_erank, total_var, aniso

    er0, ner0, var0, an0 = _stats(z_anchor)
    horizons = [0] + list(range(1, H + 1))
    pred_erank: list[float | None] = [er0]
    pred_norm_erank: list[float | None] = [ner0]
    real_erank: list[float | None] = [er0]
    variance_ratio: list[float | None] = [1.0 if var0 is not None else None]
    anisotropy: list[float | None] = [an0]

    collapse_h: int | None = None
    for hi in range(H):
        m = valid[:, hi]
        zp = z_pred_h[m, hi, :].astype(np.float64) if m.any() else z_pred_h[:, hi, :].astype(np.float64)
        er, ner, var, an = _stats(zp)
        pred_erank.append(er)
        pred_norm_erank.append(ner)
        vr = (var / var0) if (var is not None and var0 is not None and var0 > 1e-12) else None
        variance_ratio.append(_safe_float(vr))
        anisotropy.append(an)

        if m.any():
            rer, _, _, _ = _stats(z_true_h[m, hi, :].astype(np.float64))
        else:
            rer = None
        real_erank.append(rer)

        if collapse_h is None and (
            (vr is not None and vr < 0.5)
            or (er is not None and er0 is not None and er0 > 1.0 and er / er0 < 0.5)
        ):
            collapse_h = hi + 1

    return {
        "horizons": horizons,
        "pred_effective_rank": pred_erank,
        "pred_norm_effective_rank": pred_norm_erank,
        "real_effective_rank": real_erank,
        "variance_ratio": variance_ratio,
        "anisotropy": anisotropy,
        "collapse_horizon": collapse_h,
    }


def horizon_state_probes(
    z_real: np.ndarray,
    z_pred: np.ndarray,
    states: Mapping[str, np.ndarray],
    *,
    episode_ids: np.ndarray | None = None,
    n_splits: int = 5,
    n_boot: int = 80,
    seed: int = 0,
    _normalized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit episode-grouped Ridge probe on z_real and evaluate R^2(h) on z_pred_h for h = 0..H."""
    norm = _normalized or normalize_rollout_arrays(
        z_real, z_pred, states=states, episode_ids=episode_ids
    )
    z_anchor = norm["z_anchor"].astype(np.float64)
    z_true_h = norm["z_true_h"]
    z_pred_h = norm["z_pred_h"]
    valid = norm["valid_mask"]
    eps = norm["episode_ids"]
    H = norm["horizon"]

    alphas = np.logspace(-5, 1, 13)
    targets_out: dict[str, Any] = {}

    for key, y_anchor_raw in norm["states_anchor"].items():
        y_anchor = np.asarray(y_anchor_raw, dtype=np.float64)
        if y_anchor.ndim == 1:
            y_anchor = y_anchor[:, None]
        else:
            y_anchor = y_anchor.reshape(y_anchor.shape[0], -1)
        y_true_h = np.asarray(norm["states_true_h"][key], dtype=np.float64)
        y_true_h = y_true_h.reshape(y_true_h.shape[0], H, -1)

        ok0 = np.isfinite(z_anchor).all(axis=1) & np.isfinite(y_anchor).all(axis=1)
        if ok0.sum() < 12:
            continue

        # Standardize target dimensions using anchor rows
        y_mean = y_anchor[ok0].mean(axis=0, keepdims=True)
        y_std = y_anchor[ok0].std(axis=0, keepdims=True)
        keep_cols = y_std.ravel() > 1e-8
        if not keep_cols.any():
            continue
        y_mean = y_mean[:, keep_cols]
        y_std = y_std[:, keep_cols]
        Y0 = (y_anchor[:, keep_cols] - y_mean) / y_std

        g_codes = _group_codes(eps[ok0], int(ok0.sum()))
        splits, grouped = _cv_splits(
            int(ok0.sum()),
            n_splits,
            seed,
            groups=g_codes,
        )
        split_mode = "episode_grouped" if grouped else "sample_kfold"
        if not splits:
            continue

        ok0_idx = np.flatnonzero(ok0)
        oof_pred_0 = np.full((ok0_idx.size, Y0.shape[1]), np.nan, dtype=np.float64)
        oof_pred_h = np.full((ok0_idx.size, H, Y0.shape[1]), np.nan, dtype=np.float64)
        oof_real_h = np.full((ok0_idx.size, H, Y0.shape[1]), np.nan, dtype=np.float64)

        X0_ok = z_anchor[ok0_idx]
        Y0_ok = Y0[ok0_idx]
        ep_ok = eps[ok0_idx]

        # Select relative ridge alpha cleanly via nested CV on h=0
        _, best_alphas = _nested_ridge_oof(
            X0_ok,
            Y0_ok,
            splits,
            alphas,
            _r2_score,
            groups=g_codes,
            stratify=None,
            seed=seed,
        )
        rel_alpha = float(np.median(best_alphas)) if best_alphas else 1e-2

        for tr, te in splits:
            X_tr = X0_ok[tr]
            Y_tr = Y0_ok[tr]
            xm = X_tr.mean(axis=0, keepdims=True)
            ym = Y_tr.mean(axis=0, keepdims=True)
            U, s, Vt = np.linalg.svd(X_tr - xm, full_matrices=False)
            if s.size == 0 or s[0] <= 1e-12:
                oof_pred_0[te] = ym
                oof_pred_h[te, :, :] = ym[:, None, :]
                oof_real_h[te, :, :] = ym[:, None, :]
                continue
            s2 = s * s
            scale = float(s2[0])
            coeff = (Vt.T * (s / (s2 + rel_alpha * scale))[None, :]) @ (U.T @ (Y_tr - ym))

            oof_pred_0[te] = (X0_ok[te] - xm) @ coeff + ym

            orig_te = ok0_idx[te]
            for hi in range(H):
                oof_pred_h[te, hi, :] = (z_pred_h[orig_te, hi, :].astype(np.float64) - xm) @ coeff + ym
                oof_real_h[te, hi, :] = (z_true_h[orig_te, hi, :].astype(np.float64) - xm) @ coeff + ym

        r2_0 = _safe_float(_r2_score(Y0_ok, oof_pred_0))
        r2_pred_curve: list[float | None] = [r2_0]
        r2_real_curve: list[float | None] = [r2_0]
        r2_ci_low: list[float | None] = [None]
        r2_ci_high: list[float | None] = [None]

        def _boot_r2(Y_t: np.ndarray, Y_p: np.ndarray, ep_v: np.ndarray, s_seed: int) -> tuple[float | None, float | None]:
            uniq = np.unique(ep_v)
            if uniq.size < 3 or n_boot <= 0:
                return None, None
            rng = np.random.default_rng(s_seed)
            ep_rows = [np.flatnonzero(ep_v == u) for u in uniq]
            vals = []
            for _ in range(n_boot):
                chosen = rng.integers(0, uniq.size, size=uniq.size)
                rows = np.concatenate([ep_rows[c] for c in chosen])
                v = _r2_score(Y_t[rows], Y_p[rows])
                if np.isfinite(v):
                    vals.append(float(v))
            if len(vals) < 10:
                return None, None
            lo, hi_v = np.percentile(vals, [2.5, 97.5])
            return float(lo), float(hi_v)

        lo0, hi0 = _boot_r2(Y0_ok, oof_pred_0, ep_ok, seed)
        r2_ci_low[0], r2_ci_high[0] = lo0, hi0

        half_life: int | None = None
        for hi in range(H):
            yt = (y_true_h[ok0_idx, hi, :][:, keep_cols] - y_mean) / y_std
            yp = oof_pred_h[:, hi, :]
            yr = oof_real_h[:, hi, :]
            m = valid[ok0_idx, hi] & np.isfinite(yt).all(axis=1) & np.isfinite(yp).all(axis=1)
            if m.sum() < 8:
                r2_pred_curve.append(None)
                r2_real_curve.append(None)
                r2_ci_low.append(None)
                r2_ci_high.append(None)
                continue
            rp = _safe_float(_r2_score(yt[m], yp[m]))
            rr = _safe_float(_r2_score(yt[m], yr[m])) if np.isfinite(yr[m]).all() else None
            lo, hi_v = _boot_r2(yt[m], yp[m], ep_ok[m], seed + hi + 1)
            r2_pred_curve.append(rp)
            r2_real_curve.append(rr)
            r2_ci_low.append(lo)
            r2_ci_high.append(hi_v)
            if half_life is None and r2_0 is not None and r2_0 > 0.1 and rp is not None and rp < 0.5 * r2_0:
                half_life = hi + 1

        targets_out[key] = {
            "horizons": [0] + list(range(1, H + 1)),
            "r2_pred": r2_pred_curve,
            "r2_real": r2_real_curve,
            "r2_ci_low": r2_ci_low,
            "r2_ci_high": r2_ci_high,
            "r2_h0": r2_0,
            "r2_h_end": r2_pred_curve[-1],
            "half_life_h": half_life,
            "split_mode": split_mode,
        }

    return {"targets": targets_out}


def action_sensitivity(
    z_pred: np.ndarray,
    z_counterfactual: np.ndarray,
    *,
    z_real: np.ndarray | None = None,
    episode_ids: np.ndarray | None = None,
    persistence_norm: list[float | None] | None = None,
    n_boot: int = 120,
    seed: int = 0,
    _normalized: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure counterfactual action sensitivity ||z_pred(a) - z_pred(a')|| / RMS over h = 1..H."""
    if _normalized is not None:
        z_pred_h = _normalized["z_pred_h"]
        z_cf_h = _normalized["z_cf_h"]
        z_anchor = _normalized["z_anchor"]
        eps = _normalized["episode_ids"]
        H = _normalized["horizon"]
    else:
        if z_real is not None:
            norm = normalize_rollout_arrays(
                z_real, z_pred, z_counterfactual=z_counterfactual, episode_ids=episode_ids
            )
            z_pred_h = norm["z_pred_h"]
            z_cf_h = norm["z_cf_h"]
            z_anchor = norm["z_anchor"]
            eps = norm["episode_ids"]
            H = norm["horizon"]
        else:
            zp = np.asarray(z_pred, dtype=np.float32)
            zcf = np.asarray(z_counterfactual, dtype=np.float32)
            if zp.ndim == 4:
                E, T, H, D = zp.shape
                z_pred_h = zp.reshape(E * T, H, D)
                z_cf_h = zcf.reshape(E * T, zcf.shape[2], H, D)
                eps = np.repeat(np.arange(E, dtype=np.int64), T)
            else:
                M, H, D = zp.shape
                z_pred_h = zp
                z_cf_h = zcf
                eps = np.arange(M, dtype=np.int64)
            z_anchor = z_pred_h[:, 0, :]

    if z_cf_h is None:
        return {"available": False, "horizons": [], "divergence_norm": [], "action_blind": False}

    rms_scale = _latent_rms_scale(z_anchor)
    horizons = list(range(1, H + 1))
    div_norm: list[float | None] = []
    div_ci_low: list[float | None] = []
    div_ci_high: list[float | None] = []
    motion_ratio: list[float | None] = []

    for hi, h in enumerate(horizons):
        base = z_pred_h[:, None, hi, :].astype(np.float64)  # [M, 1, D]
        cf = z_cf_h[:, :, hi, :].astype(np.float64)          # [M, K_cf, D]
        dists = np.linalg.norm(cf - base, axis=-1).mean(axis=1) / rms_scale  # [M]
        pt, lo, hi_ci = _episode_bootstrap_mean_ci(dists, eps, n_boot=n_boot, seed=seed + h)
        div_norm.append(pt)
        div_ci_low.append(lo)
        div_ci_high.append(hi_ci)
        if persistence_norm and hi < len(persistence_norm) and persistence_norm[hi] and persistence_norm[hi] > 1e-8 and pt is not None:
            motion_ratio.append(float(pt / persistence_norm[hi]))
        else:
            motion_ratio.append(None)

    valid_ratios = [r for r in motion_ratio if r is not None]
    valid_divs = [d for d in div_norm if d is not None]
    median_ratio = float(np.median(valid_ratios)) if valid_ratios else None
    mean_div = float(np.mean(valid_divs)) if valid_divs else None
    action_blind = bool(
        (median_ratio is not None and median_ratio < 0.08)
        or (median_ratio is None and mean_div is not None and mean_div < 0.03)
    )

    return {
        "available": True,
        "horizons": horizons,
        "num_counterfactuals": int(z_cf_h.shape[1]),
        "rms_scale": float(rms_scale),
        "divergence_norm": div_norm,
        "ci_low": div_ci_low,
        "ci_high": div_ci_high,
        "motion_ratio": motion_ratio,
        "median_motion_ratio": median_ratio,
        "mean_divergence_norm": mean_div,
        "action_blind": action_blind,
    }


def summarize_dynamics(
    z_real: np.ndarray,
    z_pred: np.ndarray,
    *,
    z_counterfactual: np.ndarray | None = None,
    states: Mapping[str, np.ndarray] | None = None,
    episode_ids: np.ndarray | None = None,
    n_boot: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Full World-Model dynamics summary: drift, collapse, horizon state probes, and action sensitivity."""
    norm = normalize_rollout_arrays(
        z_real,
        z_pred,
        z_counterfactual=z_counterfactual,
        states=states,
        episode_ids=episode_ids,
    )
    drift = rollout_drift_curve(
        z_real, z_pred, episode_ids=episode_ids, n_boot=n_boot, seed=seed, _normalized=norm
    )
    collapse = rollout_collapse_curve(
        z_real, z_pred, episode_ids=episode_ids, _normalized=norm
    )
    probes = (
        horizon_state_probes(
            z_real,
            z_pred,
            states,
            episode_ids=episode_ids,
            n_boot=max(60, n_boot // 2),
            seed=seed,
            _normalized=norm,
        )
        if states
        else {"targets": {}}
    )
    action = (
        action_sensitivity(
            z_pred,
            z_counterfactual,
            z_real=z_real,
            episode_ids=episode_ids,
            persistence_norm=drift["persistence_norm"],
            n_boot=n_boot,
            seed=seed,
            _normalized=norm,
        )
        if z_counterfactual is not None
        else {"available": False, "horizons": [], "divergence_norm": [], "action_blind": False}
    )

    anomalies: list[dict[str, Any]] = []
    if drift["beats_persistence_until_h"] == 0 and drift["drift_norm"] and drift["drift_norm"][0] is not None:
        anomalies.append(
            {
                "kind": "worse_than_persistence",
                "severity": "high",
                "summary": "1-step predicted drift already exceeds copying z_t (persistence baseline).",
            }
        )
    elif drift["beats_persistence_until_h"] < max(1, norm["horizon"] // 3):
        anomalies.append(
            {
                "kind": "rapid_compounding_drift",
                "severity": "medium",
                "summary": f"Predictor loses to persistence after horizon h={drift['beats_persistence_until_h']} (of H={norm['horizon']}).",
            }
        )

    if collapse["collapse_horizon"] is not None:
        anomalies.append(
            {
                "kind": "rollout_collapse",
                "severity": "high",
                "summary": f"Predicted latent variance/rank drops below 50% of real scale at h={collapse['collapse_horizon']}.",
            }
        )

    if action.get("action_blind"):
        anomalies.append(
            {
                "kind": "action_blind_predictor",
                "severity": "high",
                "summary": "Counterfactual action perturbations barely change predicted trajectories (possible copying/action-blind shortcut).",
            }
        )

    half_lives = [
        t["half_life_h"]
        for t in probes["targets"].values()
        if t.get("half_life_h") is not None
    ]
    min_half_life = min(half_lives) if half_lives else None
    if min_half_life is not None and min_half_life <= max(2, norm["horizon"] // 3):
        anomalies.append(
            {
                "kind": "rapid_state_forgetting",
                "severity": "medium",
                "summary": f"State decodability R^2(h) drops below 50% of h=0 by horizon h={min_half_life}.",
            }
        )

    return {
        "horizon": norm["horizon"],
        "dim": norm["dim"],
        "num_episodes": norm["num_episodes"],
        "drift": drift,
        "collapse": collapse,
        "state_probes": probes,
        "action_sensitivity": action,
        "kpis": {
            "drift_h1": drift["drift_norm"][0] if drift["drift_norm"] else None,
            "drift_h_end": drift["drift_norm"][-1] if drift["drift_norm"] else None,
            "beats_persistence_until_h": drift["beats_persistence_until_h"],
            "collapse_horizon": collapse["collapse_horizon"],
            "min_state_half_life_h": min_half_life,
            "action_sensitivity_mean": action.get("mean_divergence_norm"),
            "action_blind": bool(action.get("action_blind", False)),
        },
        "anomalies": anomalies,
    }
