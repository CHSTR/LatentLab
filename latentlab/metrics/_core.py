from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


# Relative tolerance for "numerically constant" layers: total centered variance below
# CONSTANT_REL_TOL * E[||x||^2] is float noise (e.g. a learned CLS token before attention).
# Using one relative criterion everywhere keeps geometry, directional retention,
# neighborhoods and probes consistent regardless of the activation scale.
CONSTANT_REL_TOL = 1e-10
CONSTANT_ABS_TOL = 1e-20


def _variance_and_energy(arr: np.ndarray) -> tuple[float, float]:
    """Return (E[||x - mu||^2], E[||x||^2]) for an [N, D] matrix."""
    centered = arr - arr.mean(axis=0, keepdims=True)
    var_total = float(np.mean(np.sum(centered * centered, axis=1)))
    energy = float(np.mean(np.sum(arr * arr, axis=1)))
    return var_total, energy


def _is_constant(
    arr: np.ndarray, *, rel_tol: float = CONSTANT_REL_TOL, abs_tol: float = CONSTANT_ABS_TOL
) -> bool:
    """True when all rows are numerically identical relative to their energy."""
    if arr.shape[0] < 2:
        return True
    var_total, energy = _variance_and_energy(arr)
    return var_total <= max(abs_tol, rel_tol * energy)


def _has_variance(arr: np.ndarray, eps: float = CONSTANT_ABS_TOL) -> bool:
    """Return True if [N, D] matrix has non-negligible variance across samples (relative criterion)."""
    return not _is_constant(arr, abs_tol=eps)


def _as_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array [N, D], got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _exact_anisotropy(arr: np.ndarray, eps: float = 1e-12) -> float | None:
    """Exact expected pairwise cosine similarity across distinct rows in O(N*D)."""
    n = arr.shape[0]
    if n < 2:
        return None
    norms = np.linalg.norm(arr, axis=1)
    valid = norms > eps
    m = int(valid.sum())
    if m < 2:
        return None
    unit = arr[valid] / norms[valid, None]
    total_vec = unit.sum(axis=0)
    sum_all_pairs = float(np.dot(total_vec, total_vec)) - float(m)
    value = sum_all_pairs / float(m * (m - 1))
    return float(min(1.0, max(-1.0, value)))


def _fit_power_law_alpha(eigenvalues: np.ndarray, eps: float = 1e-12) -> float | None:
    """Estimate spectral power-law decay exponent alpha (lambda_k ~ k^-alpha)."""
    if eigenvalues.size < 3:
        return None
    lam0 = float(eigenvalues[0])
    if lam0 <= eps:
        return None
    # Keep informative tail above 1e-6 * lambda_1 and positive
    keep = eigenvalues > max(lam0 * 1e-6, eps)
    vals = eigenvalues[keep]
    if vals.size < 3:
        return None
    # Cap at top 256 modes to avoid numerical noise floor dominance
    k_max = min(vals.size, 256)
    vals = vals[:k_max]
    ranks = np.arange(1, k_max + 1, dtype=np.float64)
    log_k = np.log10(ranks)
    log_l = np.log10(vals)
    # Ordinary least squares slope of log_l vs log_k
    lk_c = log_k - log_k.mean()
    denom = float(np.dot(lk_c, lk_c))
    if denom <= eps:
        return None
    slope = float(np.dot(lk_c, log_l - log_l.mean()) / denom)
    return float(-slope)


def _entropy_effective_rank(eigenvalues: np.ndarray) -> float:
    """exp(entropy) of the normalized eigenvalue distribution (same convention as layer_geometry)."""
    total = float(eigenvalues.sum())
    if total <= 0.0:
        return 0.0
    p = eigenvalues / total
    p = p[p > 0.0]
    return float(math.exp(float(-(p * np.log(p)).sum())))


def _effective_rank_after_row_norm(arr: np.ndarray) -> float | None:
    """Effective rank after LayerNorm-style per-sample standardization (no affine)."""
    n, dim = arr.shape
    if dim < 2 or n < 2:
        return None
    row_c = arr - arr.mean(axis=1, keepdims=True)
    row_sd = np.sqrt(np.mean(row_c * row_c, axis=1, keepdims=True))
    scale_ref = float(np.max(row_sd)) if row_sd.size else 0.0
    if scale_ref <= 0.0:
        return 0.0
    safe = np.where(row_sd > 1e-12 * scale_ref, row_sd, 1.0)
    normed = row_c / safe
    if _is_constant(normed):
        return 0.0
    centered = normed - normed.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    return _entropy_effective_rank(np.clip(sv * sv / float(n), 0.0, None))


def layer_geometry(
    X: np.ndarray,
    *,
    snr: float = 9.0,
    eps: float = 1e-8,
    max_spectrum_bins: int = 256,
    include_gaussian_ref: bool = True,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute dimension-invariant geometry, spectrum, anisotropy, Gaussian null ref, and health warnings.

    With ``groups`` (episode ids), TwoNN excludes same-episode neighbors so folding is not an
    artifact of consecutive near-duplicate frames.
    """
    arr = _as_matrix(X)
    n, dim = arr.shape
    max_rank = max(0, min(n - 1, dim))
    warnings: list[str] = []
    if n < 4:
        warnings.append("too_few_samples")
    if n <= dim:
        warnings.append("rank_capped_by_n")

    mean = arr.mean(axis=0)
    centered = arr - mean[None, :]
    row_norms = np.linalg.norm(arr, axis=1)
    mean_norm = float(np.linalg.norm(mean))
    rms_norm = float(math.sqrt(float(np.mean(row_norms * row_norms))))
    total_energy = float(np.mean(np.sum(arr * arr, axis=1)))

    # Per-dimension std without forming D x D covariance
    var_per_dim = np.mean(centered * centered, axis=0)
    std_per_dim = np.sqrt(np.clip(var_per_dim, 0.0, None))
    trace = float(var_per_dim.sum())
    mean_variance = float(trace / dim)
    constant_tol = max(CONSTANT_ABS_TOL, CONSTANT_REL_TOL * total_energy)
    zero_variance = bool(n < 2 or trace <= constant_tol)

    # Dimension-invariant centered energy fraction in [0, 1]:
    # trace(Cov) / E[||x||^2] == E[||x - mu||^2] / E[||x||^2]
    centered_energy_fraction = (
        0.0
        if zero_variance
        else (
            float(min(1.0, max(0.0, trace / total_energy)))
            if total_energy > 1e-12
            else 0.0
        )
    )

    # Dead dimensions relative to the RMS per-dimension std (std below 1e-3 of it carries
    # <1e-6 of the variance). The previous rule (1e-4 x median std, floor 1e-6) shrank with the
    # median when most dims were near-dead (noise dims at 1e-5 escaped) and its absolute floor
    # flagged every dim of correctly-scaled but tiny activations.
    rms_std = math.sqrt(max(mean_variance, 0.0))
    dead_thresh = max(1e-3 * rms_std, CONSTANT_ABS_TOL)
    dead_dim_fraction = 1.0 if zero_variance else float(np.mean(std_per_dim < dead_thresh))

    # Fast economy SVD: O(min(N, D)^2 * max(N, D)), avoids D x D allocation when N << D
    if not zero_variance:
        singular_values = np.linalg.svd(centered, compute_uv=False)
        eigenvalues = (singular_values * singular_values) / float(n)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
    else:
        eigenvalues = np.zeros(min(n, dim), dtype=np.float64)

    eig_sum = float(eigenvalues.sum())
    if zero_variance or eig_sum <= constant_tol:
        zero_variance = True
        warnings.append("zero_variance")
        ratios = np.zeros_like(eigenvalues)
        effective_rank = 0.0
        effective_rank_ratio = 0.0
        stable_rank = 0.0
        participation_ratio = 0.0
        condition_number = None
        capacity = 0.0
        alpha_req = None
    else:
        ratios = eigenvalues / eig_sum
        nz = ratios > 0.0
        entropy = float(-(ratios[nz] * np.log(ratios[nz])).sum())
        effective_rank = float(math.exp(entropy))
        effective_rank_ratio = (
            float(min(1.0, effective_rank / float(max_rank))) if max_rank > 0 else 0.0
        )
        lam_max = float(eigenvalues[0])
        stable_rank = float(eig_sum / max(lam_max, eps))
        sum_sq = float(np.sum(eigenvalues * eigenvalues))
        participation_ratio = float((eig_sum * eig_sum) / max(sum_sq, eps))
        lam_tail = (
            float(eigenvalues[max_rank - 1])
            if max_rank > 0 and max_rank <= eigenvalues.size
            else 0.0
        )
        condition_number = float(lam_max / max(lam_tail, eps))
        scale = max(mean_variance, eps)
        if snr > 0.0:
            cap_denom = float(dim) * math.log1p(snr)
            capacity = float(np.sum(np.log1p(snr * eigenvalues / scale)) / cap_denom)
            capacity = float(min(1.0, max(0.0, capacity)))
        else:
            capacity = 0.0
        alpha_req = _fit_power_law_alpha(eigenvalues)

    # Effective rank after per-sample standardization across features (LayerNorm without affine).
    # In pre-LN residual streams a few massive-activation channels with per-sample magnitude can
    # dominate the covariance (erank ~1) even though the next LayerNorm removes them; this
    # variant measures the rank the next normalization actually "sees".
    effective_rank_ln = _effective_rank_after_row_norm(arr) if not zero_variance else 0.0

    anisotropy_raw = _exact_anisotropy(arr)
    anisotropy_centered = None if zero_variance else _exact_anisotropy(centered)

    # Regularizer diagnostics (guarded against zero-variance / constant layers)
    mean_std = float(std_per_dim.mean())
    var_uniformity_cv = (
        float(std_per_dim.std() / mean_std) if (not zero_variance and mean_std > eps) else None
    )

    active_mask = std_per_dim > eps
    d_active = int(active_mask.sum())
    if not zero_variance and n >= 3 and d_active >= 2:
        z_std = centered[:, active_mask] / (std_per_dim[None, active_mask] * math.sqrt(float(n)))
        if n < d_active:
            gram = z_std @ z_std.T
            frob_sq = float(np.sum(gram * gram))
        else:
            corr = z_std.T @ z_std
            frob_sq = float(np.sum(corr * corr))
        offdiag_sq = max(0.0, frob_sq - float(d_active))
        offdiag_corr_rms = float(math.sqrt(offdiag_sq / float(d_active * (d_active - 1))))
    else:
        offdiag_corr_rms = None

    if not zero_variance and n >= 4 and d_active >= 1:
        z_unit = centered[:, active_mask] / std_per_dim[None, active_mask]
        skew = np.mean(z_unit ** 3, axis=0)
        ex_kurt = np.mean(z_unit ** 4, axis=0) - 3.0
        mean_abs_skew = float(np.mean(np.abs(skew)))
        mean_abs_excess_kurtosis = float(np.mean(np.abs(ex_kurt)))
    else:
        mean_abs_skew = None
        mean_abs_excess_kurtosis = None

    if zero_variance:
        sigreg = {"rn": None, "finite_n_floor": None, "cf_mae": None, "curve": None}
        sigreg_rn_raw = None
        id_twonn = None
        folding_ratio = None
    else:
        # Shape-only statistic (centered + global RMS scaling): anisotropy and non-Gaussianity.
        sigreg = sigreg_characteristic_stats(arr)
        # Raw statistic (no centering / scaling): what a SIGReg loss on these embeddings sees,
        # so a mean offset or a global scale != 1 is penalized too.
        sigreg_rn_raw = sigreg_characteristic_stats(arr, normalize=False)["rn"]
        id_twonn = intrinsic_dim_twonn(arr, groups=groups)
        folding_ratio = (
            float(effective_rank / max(id_twonn, 0.5))
            if (id_twonn is not None and effective_rank > 0.0)
            else None
        )

    gauss_ref = gaussian_reference(n, dim) if include_gaussian_ref else None
    er_vs_gauss = (
        float(effective_rank / max(gauss_ref["effective_rank"], eps))
        if (gauss_ref and gauss_ref.get("effective_rank") and not zero_variance)
        else None
    )

    # Compact positive spectrum for log-log plotting
    pos_eigs = eigenvalues[eigenvalues > 0.0]
    if pos_eigs.size > max_spectrum_bins:
        # Log-spaced indices keep both head and tail fidelity
        idx = np.unique(
            np.round(
                np.geomspace(1, pos_eigs.size, num=max_spectrum_bins) - 1
            ).astype(int)
        )
        spectrum_ranks = (idx + 1).tolist()
        spectrum_values = [float(pos_eigs[i]) for i in idx]
    else:
        spectrum_ranks = list(range(1, int(pos_eigs.size) + 1))
        spectrum_values = [float(v) for v in pos_eigs]

    return {
        "n": int(n),
        "dim": int(dim),
        "max_observable_rank": int(max_rank),
        "zero_variance": zero_variance,
        "warnings": warnings,
        "mean_norm": mean_norm,
        "rms_norm": rms_norm,
        "mean_variance": mean_variance,
        "centered_energy_fraction": centered_energy_fraction,
        "effective_rank": effective_rank,
        "effective_rank_ratio": effective_rank_ratio,
        "effective_rank_ln": effective_rank_ln,
        "effective_rank_vs_gauss": er_vs_gauss,
        "stable_rank": stable_rank,
        "participation_ratio": participation_ratio,
        "condition_number": condition_number,
        "capacity": capacity,
        "alpha_req": alpha_req,
        "anisotropy_raw": anisotropy_raw,
        "anisotropy_centered": anisotropy_centered,
        "dead_dim_fraction": dead_dim_fraction,
        "offdiag_corr_rms": offdiag_corr_rms,
        "var_uniformity_cv": var_uniformity_cv,
        "mean_abs_skew": mean_abs_skew,
        "mean_abs_excess_kurtosis": mean_abs_excess_kurtosis,
        "sigreg_rn": sigreg["rn"],
        "sigreg_rn_raw": sigreg_rn_raw,
        "sigreg_floor": sigreg["finite_n_floor"],
        "sigreg_cf_mae": sigreg["cf_mae"],
        "sigreg_cf": sigreg["curve"],
        "intrinsic_dim_twonn": id_twonn,
        "twonn_grouped": bool(groups is not None and len(groups) >= 2),
        "folding_ratio": folding_ratio,
        "gaussian_ref": gauss_ref,
        "norm_stats": {
            "mean": float(row_norms.mean()),
            "std": float(row_norms.std()),
            "min": float(row_norms.min()),
            "max": float(row_norms.max()),
        },
        "spectrum_ranks": spectrum_ranks,
        "spectrum_values": spectrum_values,
        "explained_variance_top10": [float(v) for v in ratios[:10]],
    }


def _zero_diag_gram(X: np.ndarray) -> np.ndarray:
    centered = X - X.mean(axis=0, keepdims=True)
    gram = centered @ centered.T
    np.fill_diagonal(gram, 0.0)
    return gram


def _unbiased_hsic_from_grams(K: np.ndarray, L: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC estimator from zero-diagonal Gram matrices."""
    n = K.shape[0]
    if n < 4:
        return float("nan")
    term1 = float(np.sum(K * L))
    sum_k = K.sum(axis=1)
    sum_l = L.sum(axis=1)
    term2 = float(sum_k.sum() * sum_l.sum()) / float((n - 1) * (n - 2))
    term3 = 2.0 * float(np.dot(sum_k, sum_l)) / float(n - 2)
    return (term1 + term2 - term3) / float(n * (n - 3))


def unbiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float | None:
    """Unbiased linear CKA (immune to small-N, large-D inflation). Returns None if N < 4."""
    x_arr = _as_matrix(X, "X")
    y_arr = _as_matrix(Y, "Y")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"unbiased_linear_cka requires aligned rows; got {x_arr.shape[0]} and {y_arr.shape[0]}"
        )
    if x_arr.shape[0] < 4:
        return None
    K = _zero_diag_gram(x_arr)
    L = _zero_diag_gram(y_arr)
    hsic_xx = _unbiased_hsic_from_grams(K, K)
    hsic_yy = _unbiased_hsic_from_grams(L, L)
    if not (math.isfinite(hsic_xx) and math.isfinite(hsic_yy)):
        return None
    if hsic_xx <= 1e-24 or hsic_yy <= 1e-24:
        return 0.0
    hsic_xy = _unbiased_hsic_from_grams(K, L)
    val = hsic_xy / math.sqrt(hsic_xx * hsic_yy)
    return float(min(1.0, max(0.0, val)))


def unbiased_cka_matrix(
    layer_names: Sequence[str], matrices: Mapping[str, np.ndarray]
) -> list[list[float | None]]:
    """Precompute zero-diagonal Gram matrices once to compute an SxS unbiased CKA matrix."""
    names = list(layer_names)
    if not names:
        return []
    arrays = [_as_matrix(matrices[name], name) for name in names]
    n = arrays[0].shape[0]
    if any(arr.shape[0] != n for arr in arrays):
        raise ValueError("All layer matrices must have the same number of samples")
    if n < 4:
        return [[None for _ in names] for _ in names]

    grams = [_zero_diag_gram(arr) for arr in arrays]
    self_hsic = [_unbiased_hsic_from_grams(G, G) for G in grams]
    s = len(names)
    out: list[list[float | None]] = [[0.0 for _ in range(s)] for _ in range(s)]
    for i in range(s):
        out[i][i] = 1.0 if self_hsic[i] > 1e-24 else 0.0
        for j in range(i + 1, s):
            if self_hsic[i] <= 1e-24 or self_hsic[j] <= 1e-24:
                val = 0.0
            else:
                xy = _unbiased_hsic_from_grams(grams[i], grams[j])
                val = float(min(1.0, max(0.0, xy / math.sqrt(self_hsic[i] * self_hsic[j]))))
            out[i][j] = val
            out[j][i] = val
    return out


def _cv_ridge_predict(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    folds: int = 5,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    seed: int = 0,
    eps: float = 1e-12,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Nested-CV multi-output Ridge with per-dimension standardized targets.

    Each output channel is standardized to unit variance so R^2 averages components equally
    instead of letting high-variance channels dominate (e.g. residual-stream outliers or mixed
    physical units). The ridge alpha is chosen by an inner grouped CV inside each outer training
    fold. With ``groups`` the folds keep whole episodes together.
    """
    x_arr = _as_matrix(X, "X")
    y_arr = _as_matrix(Y, "Y")
    n = x_arr.shape[0]
    if y_arr.shape[0] != n:
        raise ValueError("X and Y must have the same number of rows")
    if n < 4:
        return {
            "r2": None,
            "best_alpha": None,
            "per_dim_r2": [],
            "per_sample_error": [0.0] * n,
        }

    y_mean_all = y_arr.mean(axis=0, keepdims=True)
    y_std_all = y_arr.std(axis=0, keepdims=True)
    active = y_std_all[0] > eps
    if not bool(np.any(active)):
        return {
            "r2": 0.0,
            "best_alpha": None,
            "per_dim_r2": [0.0] * int(y_arr.shape[1]),
            "per_sample_error": [0.0] * n,
        }
    y_scaled = (y_arr - y_mean_all) / np.where(y_std_all > eps, y_std_all, 1.0)
    y_fit = y_scaled[:, active]
    sst = float(np.sum(y_fit * y_fit))

    codes = _group_codes(groups, n)
    splits, _ = _cv_splits(n, folds, seed, groups=codes)
    alpha_list = [float(a) for a in alphas]
    oof_pred, chosen = _nested_ridge_oof(
        x_arr, y_fit, splits, alpha_list, _r2_score,
        groups=codes, stratify=None, seed=seed, inner_folds=3,
    )
    r2 = float(_r2_score(y_fit, oof_pred))
    per_dim_active = _r2_score_per_column(y_fit, oof_pred)
    per_dim = [None] * int(y_arr.shape[1])
    for local_j, dim_j in enumerate(np.flatnonzero(active)):
        per_dim[int(dim_j)] = float(per_dim_active[local_j])
    sample_err_sq = np.sum((y_fit - oof_pred) ** 2, axis=1)
    rms_target_var = math.sqrt(sst / float(n))
    per_sample_error = np.sqrt(np.clip(sample_err_sq, 0.0, None)) / max(rms_target_var, eps)

    return {
        "r2": float(r2),
        "best_alpha": float(chosen[0]) if chosen else None,
        "alphas_chosen": chosen,
        "per_dim_r2": per_dim,
        "per_sample_error": [float(v) for v in per_sample_error],
    }


def directional_analysis(
    X_layer: np.ndarray,
    X_ref: np.ndarray,
    *,
    folds: int = 5,
    seed: int = 0,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Asymmetric linear predictability between an internal layer and a reference (e.g. Z).

    Target dimensions are standardized per component and the ridge alpha uses nested CV, so
    Hidden Variance is an equal-weight average of per-dimension reconstruction R^2 rather than a
    variance-weighted score dominated by a few high-variance channels.

    - r2_layer_to_ref: how much of Z (per-component average) is linearly predictable from L.
    - r2_ref_to_layer: how much of L (per-component average) can be reconstructed from Z.
    - hidden_variance_fraction: 1 - clip(r2_ref_to_layer, 0, 1) — variance in L hidden from Z!
    - asymmetry: r2_layer_to_ref - r2_ref_to_layer (> 0 implies bottleneck / information loss).
    - per_sample_hidden_error: out-of-fold normalized error reconstructing L from Z per sample.
    """
    x_arr = _as_matrix(X_layer, "X_layer")
    y_arr = _as_matrix(X_ref, "X_ref")
    n = x_arr.shape[0]
    layer_var = _has_variance(x_arr)
    ref_var = _has_variance(y_arr)
    if not layer_var:
        # Constant layer (e.g. pre-data CLS token): carries ZERO variance, NOT 100% hidden signal!
        return {
            "r2_layer_to_ref": 0.0 if ref_var else None,
            "r2_ref_to_layer": None,
            "hidden_variance_fraction": 0.0,
            "asymmetry": 0.0,
            "zero_variance": True,
            "per_sample_hidden_error": [0.0] * n,
        }
    if not ref_var:
        return {
            "r2_layer_to_ref": None,
            "r2_ref_to_layer": 0.0,
            "hidden_variance_fraction": 1.0,
            "asymmetry": None,
            "zero_variance": False,
            "per_sample_hidden_error": [1.0] * n,
        }

    fwd = _cv_ridge_predict(x_arr, y_arr, folds=folds, seed=seed, groups=groups)
    rev = _cv_ridge_predict(y_arr, x_arr, folds=folds, seed=seed, groups=groups)
    r2_l2r = fwd["r2"]
    r2_r2l = rev["r2"]
    if r2_r2l is None:
        hidden_var = None
        asymmetry = None
    else:
        clamped_rev = min(1.0, max(0.0, r2_r2l))
        hidden_var = float(1.0 - clamped_rev)
        asymmetry = (
            float(r2_l2r - r2_r2l) if r2_l2r is not None else None
        )
    return {
        "r2_layer_to_ref": r2_l2r,
        "r2_ref_to_layer": r2_r2l,
        "hidden_variance_fraction": hidden_var,
        "asymmetry": asymmetry,
        "zero_variance": False,
        "per_sample_hidden_error": rev["per_sample_error"],
    }


def _rank_matrix(distances: np.ndarray) -> np.ndarray:
    """Return 0-indexed neighbor order and 1-based rank matrix r(i, j)."""
    order = np.argsort(distances, axis=1, kind="stable")
    n = distances.shape[0]
    ranks = np.empty((n, n), dtype=np.int64)
    row_idx = np.arange(n)[:, None]
    ranks[row_idx, order] = np.arange(n)[None, :]
    return order, ranks


def neighborhood_preservation(
    X_layer: np.ndarray,
    X_ref: np.ndarray,
    *,
    k: int = 10,
    metric: str = "cosine",
    center: bool = True,
) -> dict[str, Any]:
    """Compare local neighborhoods between L and reference Z.

    Returns global kNN overlap, per-sample distortion (1 - overlap_i),
    Venna-Kaski Trustworthiness (detects false neighbors / collisions in Z),
    and Continuity (detects true neighbors from L torn apart in Z).

    ``center=True`` subtracts each space's mean before measuring distances. With cosine
    distance on uncentered activations, a large shared offset (a cone, anisotropy ~1)
    compresses every similarity towards 1 and neighborhoods then ignore the variation
    along the mean direction; Euclidean distances are unaffected by centering.
    """
    x_arr = _as_matrix(X_layer, "X_layer")
    y_arr = _as_matrix(X_ref, "X_ref")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X_layer and X_ref must have aligned rows")
    n = x_arr.shape[0]
    has_var = _has_variance(x_arr) and _has_variance(y_arr)
    if n < 3 or not has_var:
        return {
            "k": 0,
            "metric": metric,
            "centered": bool(center),
            "knn_overlap": None,
            "trustworthiness": None,
            "continuity": None,
            "zero_variance": not has_var,
            "per_sample_distortion": [0.0] * n,
        }
    if center:
        x_arr = x_arr - x_arr.mean(axis=0, keepdims=True)
        y_arr = y_arr - y_arr.mean(axis=0, keepdims=True)
    eff_k = max(1, min(int(k), n - 2))
    dist_l = pairwise_distances(x_arr, metric=metric)
    dist_z = pairwise_distances(y_arr, metric=metric)
    np.fill_diagonal(dist_l, -1.0)
    np.fill_diagonal(dist_z, -1.0)
    order_l, rank_l = _rank_matrix(dist_l)
    order_z, rank_z = _rank_matrix(dist_z)

    # Column 0 is self (distance -1), columns 1..eff_k are top-k neighbors
    nn_l = order_l[:, 1 : eff_k + 1]
    nn_z = order_z[:, 1 : eff_k + 1]

    overlaps = np.empty(n, dtype=np.float64)
    trust_sum = 0.0
    cont_sum = 0.0
    for i in range(n):
        set_l = set(int(j) for j in nn_l[i])
        set_z = set(int(j) for j in nn_z[i])
        overlaps[i] = len(set_l & set_z) / float(eff_k)
        # False neighbors in Z (in Z's kNN but not L's)
        for j in set_z - set_l:
            trust_sum += max(0, int(rank_l[i, j]) - eff_k)
        # Missing neighbors from L (in L's kNN but not Z's)
        for j in set_l - set_z:
            cont_sum += max(0, int(rank_z[i, j]) - eff_k)

    # Venna & Kaski normalization factor
    if eff_k < n / 2.0:
        norm = float(n * eff_k * (2 * n - 3 * eff_k - 1))
    else:
        norm = float(n * (n - eff_k) * (n - eff_k - 1))
    if norm > 0.0:
        trustworthiness = float(min(1.0, max(0.0, 1.0 - (2.0 / norm) * trust_sum)))
        continuity = float(min(1.0, max(0.0, 1.0 - (2.0 / norm) * cont_sum)))
    else:
        trustworthiness = 1.0
        continuity = 1.0

    return {
        "k": int(eff_k),
        "metric": metric,
        "centered": bool(center),
        "knn_overlap": float(overlaps.mean()),
        "trustworthiness": trustworthiness,
        "continuity": continuity,
        "per_sample_distortion": [float(1.0 - v) for v in overlaps],
    }


def knn_neighbors(
    X: np.ndarray, row_index: int, *, k: int = 10, metric: str = "cosine", center: bool = True
) -> list[dict[str, Any]]:
    arr = _as_matrix(X)
    n = arr.shape[0]
    if row_index < 0 or row_index >= n:
        raise ValueError(f"row_index {row_index} out of range [0, {n})")
    if n < 2:
        return []
    if center:
        arr = arr - arr.mean(axis=0, keepdims=True)
    eff_k = max(1, min(int(k), n - 1))
    dists = pairwise_distances(arr[row_index : row_index + 1], arr, metric=metric)[0]
    dists[row_index] = np.inf
    order = np.argsort(dists, kind="stable")[:eff_k]
    return [
        {"index": int(idx), "distance": float(dists[idx])}
        for idx in order
    ]


def _infer_probe_task(values: Sequence[Any] | np.ndarray) -> str:
    arr = np.asarray(values)
    if arr.ndim >= 2 and arr.shape[1] > 1:
        return "regression"
    if arr.dtype.kind in {"U", "S", "O", "b"}:
        return "classification"
    if arr.dtype.kind in {"i", "u"}:
        unique = np.unique(arr)
        if unique.size <= min(50, max(2, arr.size // 3)):
            return "classification"
    return "regression"


def _group_codes(groups: Sequence[Any] | np.ndarray | None, n: int) -> np.ndarray | None:
    if groups is None:
        return None
    arr = np.asarray(groups)
    if arr.shape[0] != n:
        raise ValueError(f"groups length {arr.shape[0]} != number of samples {n}")
    _, codes = np.unique(arr.astype(str) if arr.dtype.kind == "O" else arr, return_inverse=True)
    return codes.reshape(-1)


def _group_kfold(codes: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled, size-balanced group k-fold: every group lands in exactly one validation fold."""
    n_groups = int(codes.max()) + 1
    sizes = np.bincount(codes, minlength=n_groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_groups)
    order = order[np.argsort(-sizes[order], kind="stable")]  # largest first, random among ties
    fold_of = np.empty(n_groups, dtype=np.int64)
    load = np.zeros(n_splits, dtype=np.int64)
    for g in order:
        f = int(np.argmin(load))
        fold_of[g] = f
        load[f] += sizes[g]
    sample_fold = fold_of[codes]
    idx = np.arange(codes.shape[0])
    return [(idx[sample_fold != f], idx[sample_fold == f]) for f in range(n_splits) if np.any(sample_fold == f)]


def _cv_splits(
    n: int,
    folds: int,
    seed: int,
    *,
    groups: np.ndarray | None = None,
    stratify: np.ndarray | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], bool]:
    """K-fold splits; with ``groups`` (episode codes) no group is on both sides of a split.

    Returns (splits, grouped). Frames of one episode are near-duplicates: a per-sample split puts
    them in train and validation at once and inflates kNN scores far more than linear ones.
    """
    idx = np.arange(n)
    if groups is not None:
        n_groups = int(groups.max()) + 1 if groups.size else 0
        if n_groups >= 2:
            n_splits = max(2, min(int(folds), n_groups))
            if stratify is not None:
                try:
                    from sklearn.model_selection import StratifiedGroupKFold

                    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                    splits = [(tr, va) for tr, va in sgkf.split(idx, stratify, groups) if va.size and tr.size]
                    if len(splits) >= 2:
                        return splits, True
                except ValueError:
                    pass
            return _group_kfold(groups, n_splits, seed), True
    if stratify is not None:
        min_count = int(np.bincount(stratify).min())
        if min_count >= 2:
            n_splits = max(2, min(int(folds), min_count))
            sk = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            return list(sk.split(idx, stratify)), False
    n_splits = max(2, min(int(folds), n))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(idx)), False


def _ridge_fit_predict_all_alphas(
    x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, alphas: Sequence[float]
) -> list[np.ndarray]:
    """Closed-form ridge for several (relative) alphas from one SVD; returns predictions on x_va."""
    xm = x_tr.mean(axis=0, keepdims=True)
    ym = y_tr.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(x_tr - xm, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return [np.repeat(ym, x_va.shape[0], axis=0) for _ in alphas]
    s2 = s * s
    scale = float(s2[0])
    ut_y = U.T @ (y_tr - ym)
    x_va_v = (x_va - xm) @ Vt.T
    return [(x_va_v * (s / (s2 + a * scale))[None, :]) @ ut_y + ym for a in alphas]


def _nested_ridge_oof(
    x: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    alphas: Sequence[float],
    score_fn: Any,
    *,
    groups: np.ndarray | None,
    stratify: np.ndarray | None,
    seed: int,
    inner_folds: int = 3,
) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold ridge predictions with alpha chosen by an inner CV on each training fold.

    Picking alpha on the same out-of-fold predictions that are then reported is optimistic
    (max over alphas of noisy scores); here the validation fold never influences its alpha.
    ``score_fn(y_true, y_pred) -> float`` is maximized.
    """
    oof = np.zeros((x.shape[0], y.shape[1]), dtype=np.float64)
    chosen: list[float] = []
    for tr_idx, va_idx in splits:
        x_tr, y_tr = x[tr_idx], y[tr_idx]
        inner, _ = _cv_splits(
            tr_idx.size,
            inner_folds,
            seed + 7,
            groups=_group_codes(groups[tr_idx], tr_idx.size) if groups is not None else None,
            stratify=(np.unique(stratify[tr_idx], return_inverse=True)[1] if stratify is not None else None),
        )
        inner_scores = np.zeros(len(alphas), dtype=np.float64)
        inner_oof = [np.zeros_like(y_tr, dtype=np.float64) for _ in alphas]
        for itr, iva in inner:
            preds = _ridge_fit_predict_all_alphas(x_tr[itr], y_tr[itr], x_tr[iva], alphas)
            for ia, pred in enumerate(preds):
                inner_oof[ia][iva] = pred
        covered = np.zeros(tr_idx.size, dtype=bool)
        for _, iva in inner:
            covered[iva] = True
        for ia in range(len(alphas)):
            inner_scores[ia] = score_fn(y_tr[covered], inner_oof[ia][covered])
        best_a = float(alphas[int(np.argmax(inner_scores))])
        chosen.append(best_a)
        oof[va_idx] = _ridge_fit_predict_all_alphas(x_tr, y_tr, x[va_idx], [best_a])[0]
    return oof, chosen


def _r2_score(y: np.ndarray, pred: np.ndarray) -> float:
    yc = y - y.mean(axis=0, keepdims=True)
    sst = float(np.sum(yc * yc))
    return 1.0 - float(np.sum((y - pred) ** 2)) / sst if sst > 1e-12 else 0.0


def _r2_score_per_column(y: np.ndarray, pred: np.ndarray) -> list[float]:
    """Per-output R^2 (columns with zero variance score 0.0)."""
    yc = y - y.mean(axis=0, keepdims=True)
    sst = np.sum(yc * yc, axis=0)
    sse = np.sum((y - pred) ** 2, axis=0)
    return [
        float(1.0 - sse[j] / sst[j]) if sst[j] > 1e-12 else 0.0
        for j in range(y.shape[1])
    ]


def paired_r2_difference(
    errors_a: Sequence[float] | np.ndarray,
    errors_b: Sequence[float] | np.ndarray,
    target_ss: Sequence[float] | np.ndarray,
    *,
    groups: Sequence[Any] | np.ndarray | None = None,
    n_boot: int = 400,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float | None]:
    """Paired cluster-bootstrap test for R^2(a) - R^2(b) from per-row squared errors.

    Both probes are evaluated on the same rows; resampling whole episodes preserves the
    pairing. ``target_ss`` is the per-row squared target norm used for the R^2 denominator.
    """
    ea = np.asarray(errors_a, dtype=np.float64).reshape(-1)
    eb = np.asarray(errors_b, dtype=np.float64).reshape(-1)
    ts = np.asarray(target_ss, dtype=np.float64).reshape(-1)
    n = int(ea.size)
    if n < 4 or eb.size != n or ts.size != n:
        return {
            "diff": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "r2_a": None,
            "r2_b": None,
            "n_boot": 0,
        }
    codes = _group_codes(groups, n)
    sst = float(ts.sum())
    if sst <= 1e-12:
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "r2_a": 0.0,
            "r2_b": 0.0,
            "n_boot": 0,
        }
    r2_a = 1.0 - float(ea.sum()) / sst
    r2_b = 1.0 - float(eb.sum()) / sst
    observed = r2_a - r2_b
    rng = np.random.default_rng(seed)
    n_boot = max(0, int(n_boot))
    if n_boot == 0:
        arr = np.array([], dtype=np.float64)
    elif codes is not None:
        n_groups = int(codes.max()) + 1
        ea_g = np.bincount(codes, weights=ea, minlength=n_groups)
        eb_g = np.bincount(codes, weights=eb, minlength=n_groups)
        ts_g = np.bincount(codes, weights=ts, minlength=n_groups)
        counts = rng.multinomial(
            n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot,
        )
        sst_b = counts @ ts_g
        valid = sst_b > 1e-12
        arr = np.zeros(n_boot, dtype=np.float64)
        arr[valid] = (counts[valid] @ (eb_g - ea_g)) / sst_b[valid]
        arr = arr[valid]
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        sst_b = ts[idx].sum(axis=1)
        valid = sst_b > 1e-12
        arr = np.zeros(n_boot, dtype=np.float64)
        arr[valid] = (eb[idx[valid]] - ea[idx[valid]]).sum(axis=1) / sst_b[valid]
        arr = arr[valid]
    if arr.size < 4:
        return {
            "diff": float(observed),
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "r2_a": float(r2_a),
            "r2_b": float(r2_b),
            "n_boot": int(arr.size),
        }
    alpha = max(0.0, min(0.5, (1.0 - float(ci)) * 0.5))
    lo, hi = np.quantile(arr, [alpha, 1.0 - alpha])
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_value = float(min(1.0, 2.0 * max(1.0 / (arr.size + 1), min(p_le, p_ge))))
    return {
        "diff": float(observed),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": p_value,
        "r2_a": float(r2_a),
        "r2_b": float(r2_b),
        "n_boot": int(arr.size),
    }


def _bootstrap_indices(rng: np.random.Generator, n: int, groups: np.ndarray | None) -> np.ndarray:
    """Plain bootstrap, or cluster bootstrap (resample whole episodes) when groups are given."""
    if groups is None:
        return rng.integers(0, n, size=n)
    n_groups = int(groups.max()) + 1
    members = [np.flatnonzero(groups == g) for g in range(n_groups)]
    picked = rng.integers(0, n_groups, size=n_groups)
    return np.concatenate([members[g] for g in picked])


def probe_layer(
    X: np.ndarray,
    targets: Sequence[Any] | np.ndarray,
    *,
    task: str = "auto",
    folds: int = 5,
    seed: int = 0,
    n_boot: int = 120,
    groups: Sequence[Any] | np.ndarray | None = None,
    include_sample_errors: bool = False,
) -> dict[str, Any]:
    """Cross-validated linear & kNN probe (1D / multi-output regression or classification + CI).

    - ``groups`` (episode / trajectory ids): folds keep whole episodes on one side, and the
      bootstrap CI resamples episodes (frames of one episode are not independent samples).
    - The ridge alpha is chosen by an inner CV inside each training fold (nested CV).
    - Regression targets are standardized per output dimension before scoring, so each
      component contributes equally to R^2 and mixed physical units (pixels, radians,
      velocities) cannot let large-scale channels dominate. Per-component R^2 is reported.
    - A classification target whose classes never appear in the training folds (e.g. probing
      the episode id itself with an episode-grouped split) is reported as ill-posed, not as 0.

    Reports `knn_minus_linear` and `folded_information`: when kNN substantially beats linear Ridge
    on the same layer, information is present in the latent space but non-linearly folded.
    """
    arr = _as_matrix(X)
    n = arr.shape[0]
    if len(targets) != n:
        raise ValueError(f"targets length {len(targets)} != X rows {n}")
    codes = _group_codes(groups, n)
    base = {"grouped": False, "n_groups": (int(codes.max()) + 1 if codes is not None else None)}
    if n < 6:
        return {
            **base,
            "task": task,
            "linear_score": None,
            "knn_score": None,
            "knn_minus_linear": None,
            "folded_information": False,
            "metric": None,
        }

    resolved = _infer_probe_task(targets) if task == "auto" else task
    if not _has_variance(arr):
        return {
            **base,
            "task": resolved,
            "linear_score": 0.0,
            "knn_score": 0.0,
            "knn_minus_linear": 0.0,
            "folded_information": False,
            "zero_variance": True,
            "metric": "r2" if resolved == "regression" else "balanced_accuracy",
        }

    if resolved == "regression":
        y_raw = np.asarray(targets, dtype=np.float64)
        y = y_raw.reshape(n, 1) if y_raw.ndim == 1 else y_raw.reshape(n, -1)
        empty = {
            **base,
            "task": "regression",
            "linear_score": None,
            "knn_score": None,
            "knn_minus_linear": None,
            "folded_information": False,
            "metric": "r2",
        }
        if not np.isfinite(y).all():
            return empty
        y_mean = y.mean(axis=0, keepdims=True)
        y_std = y.std(axis=0, keepdims=True)
        active = (y_std[0] > 1e-12)
        if not bool(np.any(active)):
            return {**empty, "linear_score": 0.0, "knn_score": 0.0, "knn_minus_linear": 0.0}
        y_scaled = (y - y_mean) / np.where(y_std > 1e-12, y_std, 1.0)
        y_fit = y_scaled[:, active]

        splits, grouped = _cv_splits(n, folds, seed, groups=codes)
        alphas = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
        oof_lin, chosen = _nested_ridge_oof(
            arr, y_fit, splits, alphas, _r2_score, groups=codes, stratify=None, seed=seed
        )
        oof_knn = np.zeros_like(y_fit, dtype=np.float64)
        min_train = min(len(tr) for tr, _ in splits)
        k_nn = max(1, min(15, max(5, min_train // 20), min_train - 1))
        for tr_idx, va_idx in splits:
            xm = arr[tr_idx].mean(axis=0, keepdims=True)
            # Distance-weighted kNN on centered features (captures non-linearly folded manifolds)
            knn = KNeighborsRegressor(n_neighbors=max(1, k_nn), weights="distance", metric="euclidean")
            knn.fit(arr[tr_idx] - xm, y_fit[tr_idx])
            oof_knn[va_idx] = knn.predict(arr[va_idx] - xm)

        lin_r2 = _r2_score(y_fit, oof_lin)
        knn_r2 = _r2_score(y_fit, oof_knn)
        gap = float(knn_r2 - lin_r2)
        boot_groups = codes if grouped else None
        active_indices = np.flatnonzero(active)
        per_dim_linear = [None] * int(y.shape[1])
        per_dim_knn = [None] * int(y.shape[1])
        for local_j, dim_j in enumerate(active_indices):
            per_dim_linear[int(dim_j)] = _r2_score_per_column(
                y_fit[:, local_j : local_j + 1], oof_lin[:, local_j : local_j + 1]
            )[0]
            per_dim_knn[int(dim_j)] = _r2_score_per_column(
                y_fit[:, local_j : local_j + 1], oof_knn[:, local_j : local_j + 1]
            )[0]
        out = {
            **base,
            "grouped": bool(grouped),
            "task": "regression",
            "target_dim": int(y.shape[1]),
            "active_target_dims": int(active_indices.size),
            "linear_score": float(lin_r2),
            "knn_score": float(knn_r2),
            "knn_minus_linear": gap,
            "per_dim_linear_r2": per_dim_linear,
            "per_dim_knn_r2": per_dim_knn,
            "folded_information": bool(knn_r2 >= 0.35 and gap >= 0.10),
            "linear_ci": _bootstrap_r2_ci(y_fit, oof_lin, n_boot=n_boot, seed=seed, groups=boot_groups),
            "knn_ci": _bootstrap_r2_ci(y_fit, oof_knn, n_boot=n_boot, seed=seed + 1, groups=boot_groups),
            "alphas_chosen": chosen,
            "metric": "r2",
        }
        if include_sample_errors:
            out["sample_sq_error_linear"] = [
                float(v) for v in np.sum((y_fit - oof_lin) ** 2, axis=1)
            ]
            out["sample_sq_error_knn"] = [
                float(v) for v in np.sum((y_fit - oof_knn) ** 2, axis=1)
            ]
            out["target_ss_row"] = [float(v) for v in np.sum(y_fit * y_fit, axis=1)]
        return out

    # Classification probe: multi-class one-hot nested-CV Ridge + cosine kNN
    raw = np.asarray(targets)
    classes, y_int = np.unique(raw.astype(str) if raw.dtype.kind == "O" else raw, return_inverse=True)
    if classes.size < 2:
        return {
            **base,
            "task": "classification",
            "linear_score": None,
            "knn_score": None,
            "metric": "balanced_accuracy",
            "num_classes": int(classes.size),
        }
    splits, grouped = _cv_splits(n, folds, seed, groups=codes, stratify=y_int)

    # Classes absent from the training fold cannot be predicted by any probe.
    unseen = np.zeros(n, dtype=bool)
    for tr_idx, va_idx in splits:
        unseen[va_idx] = ~np.isin(y_int[va_idx], np.unique(y_int[tr_idx]))
    unseen_frac = float(unseen.mean())
    if unseen_frac > 0.5:
        return {
            **base,
            "grouped": bool(grouped),
            "task": "classification",
            "linear_score": None,
            "knn_score": None,
            "knn_minus_linear": None,
            "folded_information": False,
            "ill_posed": "classes_unseen_in_training_folds",
            "unseen_class_fraction": unseen_frac,
            "metric": "balanced_accuracy",
            "num_classes": int(classes.size),
        }

    one_hot = np.eye(classes.size, dtype=np.float64)[y_int]
    alphas = (1e-3, 1e-2, 1e-1, 1.0, 10.0)

    def _bacc_score(yt: np.ndarray, yp: np.ndarray) -> float:
        return _balanced_accuracy(np.argmax(yt, axis=1), np.argmax(yp, axis=1))

    oof_scores, chosen = _nested_ridge_oof(
        arr, one_hot, splits, alphas, _bacc_score, groups=codes, stratify=y_int, seed=seed
    )
    oof_knn = np.zeros(n, dtype=np.int64)
    k_nn = max(1, min(5, n - max(len(va) for _, va in splits) - 1))
    for tr_idx, va_idx in splits:
        xm = arr[tr_idx].mean(axis=0, keepdims=True)
        # Cosine kNN on features centered with the TRAINING mean: raw cosine inside a cone is
        # dominated by the shared offset.
        knn = KNeighborsClassifier(n_neighbors=max(1, min(k_nn, tr_idx.size)), metric="cosine")
        knn.fit(arr[tr_idx] - xm, y_int[tr_idx])
        oof_knn[va_idx] = knn.predict(arr[va_idx] - xm)

    lin_pred = np.argmax(oof_scores, axis=1)
    best_lin = _balanced_accuracy(y_int, lin_pred)
    knn_acc = _balanced_accuracy(y_int, oof_knn)
    gap = float(knn_acc - best_lin)
    boot_groups = codes if grouped else None
    out = {
        **base,
        "grouped": bool(grouped),
        "task": "classification",
        "linear_score": best_lin,
        "knn_score": knn_acc,
        "knn_minus_linear": gap,
        "folded_information": bool(knn_acc >= 0.45 and gap >= 0.10),
        "linear_ci": _bootstrap_balanced_accuracy_ci(y_int, lin_pred, n_boot=n_boot, seed=seed, groups=boot_groups),
        "knn_ci": _bootstrap_balanced_accuracy_ci(y_int, oof_knn, n_boot=n_boot, seed=seed + 1, groups=boot_groups),
        "chance_level": float(1.0 / classes.size),
        "alphas_chosen": chosen,
        "metric": "balanced_accuracy",
        "num_classes": int(classes.size),
    }
    if unseen_frac > 0:
        out["unseen_class_fraction"] = unseen_frac
    return out


def probe_by_depth(
    layer_names: Sequence[str],
    matrices: Mapping[str, np.ndarray],
    targets: Sequence[Any] | np.ndarray,
    *,
    task: str = "auto",
    folds: int = 5,
    seed: int = 0,
    groups: Sequence[Any] | np.ndarray | None = None,
    include_sample_errors: bool = False,
) -> dict[str, Any]:
    names = list(layer_names)
    resolved = _infer_probe_task(targets) if task == "auto" else task
    per_layer = {
        name: probe_layer(
            matrices[name], targets, task=resolved, folds=folds, seed=seed,
            groups=groups, include_sample_errors=include_sample_errors,
        )
        for name in names
    }
    first_layer = per_layer[names[0]] if names else {}
    metric_name = next(
        (v["metric"] for v in per_layer.values() if v.get("metric")), None
    )
    linear_scores = [per_layer[n]["linear_score"] for n in names]
    knn_scores = [per_layer[n]["knn_score"] for n in names]
    gaps = [per_layer[n].get("knn_minus_linear") for n in names]
    folded_layers = [n for n in names if per_layer[n].get("folded_information")]

    # Identify if an internal layer beats the final layer (hidden decodable signal!)
    valid_pairs = [
        (i, s) for i, s in enumerate(linear_scores) if s is not None
    ]
    peak_layer = None
    peak_score = None
    final_score = linear_scores[-1] if linear_scores else None
    final_knn_score = knn_scores[-1] if knn_scores else None
    final_folding_gap = gaps[-1] if gaps else None
    drop_to_final = None
    if valid_pairs:
        peak_idx, peak_score = max(valid_pairs, key=lambda item: item[1])
        peak_layer = names[peak_idx]
        if final_score is not None:
            drop_to_final = float(peak_score - final_score)

    valid_knn = [(i, s) for i, s in enumerate(knn_scores) if s is not None]
    peak_knn_layer = None
    peak_knn_score = None
    if valid_knn:
        pk_idx, peak_knn_score = max(valid_knn, key=lambda item: item[1])
        peak_knn_layer = names[pk_idx]
    valid_gaps = [g for g in gaps if g is not None]
    max_folding_gap = float(max(valid_gaps)) if valid_gaps else None
    folded_final = bool(per_layer[names[-1]].get("folded_information")) if names else False

    return {
        "task": resolved,
        "metric": metric_name,
        "layers": names,
        "linear_scores": linear_scores,
        "knn_scores": knn_scores,
        "knn_minus_linear": gaps,
        "folded_layers": folded_layers,
        "folded_final": folded_final,
        "max_folding_gap": max_folding_gap,
        "linear_cis": [per_layer[n].get("linear_ci") for n in names],
        "knn_cis": [per_layer[n].get("knn_ci") for n in names],
        "per_layer": per_layer,
        "peak_layer": peak_layer,
        "peak_score": peak_score,
        "peak_knn_layer": peak_knn_layer,
        "peak_knn_score": peak_knn_score,
        "final_score": final_score,
        "final_knn_score": final_knn_score,
        "final_folding_gap": final_folding_gap,
        "drop_to_final": drop_to_final,
        "grouped": bool(first_layer.get("grouped")),
        "n_groups": first_layer.get("n_groups"),
        "ill_posed": first_layer.get("ill_posed"),
    }


_EMBEDDING_NAME_HINTS = ("embed", "patch", "stem", "pos_drop", "tokeniz", "conv_proj", "to_patch")


def _is_embedding_layer(name: str, hook_stats: Mapping[str, Any] | None = None) -> bool:
    """Patch/token embeddings sit before any attention: token similarity there is not smoothing."""
    low = str(name).lower()
    module_type = str((hook_stats or {}).get("module_type") or "").lower()
    return any(h in low for h in _EMBEDDING_NAME_HINTS) or "embed" in module_type or "patch" in module_type


def _token_count(hook_stats: Mapping[str, Any]) -> int | None:
    n_tok = hook_stats.get("num_tokens")
    if n_tok:
        return int(n_tok)
    grid = hook_stats.get("spatial_grid")
    if grid and len(grid) == 2:
        return int(grid[0]) * int(grid[1])
    return None


def detect_anomalies(
    layer_names: Sequence[str],
    geometry: Mapping[str, Mapping[str, Any]],
    directional_vs_ref: Mapping[str, Mapping[str, Any]],
    hook_stats: Mapping[str, Mapping[str, Any]] | None = None,
    grad_stats: Mapping[str, Mapping[str, Any]] | None = None,
    ref_layer: str | None = None,
) -> list[dict[str, Any]]:
    """Surface concrete internal phenomena that the final projection may hide."""
    names = list(layer_names)
    if not names:
        return []
    ref = ref_layer or names[-1]
    findings: list[dict[str, Any]] = []
    hook_stats = hook_stats or {}

    # 0. Zero-variance / constant layers (e.g. pre-data learned CLS token before attention)
    zero_var_layers = {
        name for name in names if geometry[name].get("zero_variance")
    }
    for name in names:
        if name in zero_var_layers:
            findings.append(
                {
                    "kind": "zero_variance",
                    "severity": "info",
                    "layers": [name],
                    "title": f"Constant / zero-variance representation in '{name}'",
                    "detail": "All samples produce the same vector at this layer (e.g. pre-data CLS token before first attention block); excluded from cone/hidden-variance alarms.",
                }
            )
    active_names = [n for n in names if n not in zero_var_layers]

    # 1. Sample-size vs dimension statistical warning
    capped_layers = [
        name for name in active_names if "rank_capped_by_n" in (geometry[name].get("warnings") or [])
    ]
    if capped_layers:
        sample_n = geometry[capped_layers[0]]["n"]
        max_dim = max(geometry[name]["dim"] for name in capped_layers)
        findings.append(
            {
                "kind": "sample_warning",
                "severity": "info",
                "layers": capped_layers,
                "title": f"Rank capped by sample count (N={sample_n} <= D={max_dim})",
                "detail": "Effective rank is normalized by min(N-1, D) and CKA uses unbiased HSIC, but increase probe batch N > D for exact tail estimation.",
            }
        )

    # 2. Hidden variance / bottleneck relative to final layer
    for name in active_names:
        if name == ref:
            continue
        d = directional_vs_ref.get(name) or {}
        if d.get("zero_variance"):
            continue
        hvar = d.get("hidden_variance_fraction")
        r2_fwd = d.get("r2_layer_to_ref")
        asym = d.get("asymmetry")
        if hvar is not None and hvar >= 0.35:
            sev = "alert" if (asym is not None and asym >= 0.25) else "warn"
            detail = (
                f"Final layer '{ref}' fails to linearly reconstruct {hvar * 100:.0f}% of '{name}' variance"
            )
            if r2_fwd is not None:
                detail += f" (R²({name}→{ref})={r2_fwd:.2f}, R²({ref}→{name})={d.get('r2_ref_to_layer', 0):.2f})."
            findings.append(
                {
                    "kind": "hidden_variance",
                    "severity": sev,
                    "layers": [name, ref],
                    "title": f"Hidden signal in '{name}' ({hvar * 100:.0f}% invisible in '{ref}')",
                    "detail": detail,
                }
            )

    # 3. Dimensional / rank collapse across depth (or artificial re-expansion in projector)
    ratios = [(n, geometry[n].get("effective_rank_ratio", 0.0)) for n in active_names]
    if len(ratios) >= 2 and ref in active_names:
        peak_name, peak_ratio = max(ratios, key=lambda item: item[1])
        ref_ratio = geometry[ref].get("effective_rank_ratio", 0.0)
        if peak_ratio > 0.25 and ref_ratio < peak_ratio * 0.55 and peak_name != ref:
            findings.append(
                {
                    "kind": "rank_collapse",
                    "severity": "alert",
                    "layers": [peak_name, ref],
                    "title": f"Rank compression from '{peak_name}' to '{ref}'",
                    "detail": f"Effective rank ratio drops from {peak_ratio:.2f} in '{peak_name}' to {ref_ratio:.2f} in '{ref}'.",
                }
            )
        # Check the opposite: internal collapse masked by projector re-expansion!
        internal_ratios = [(n, r) for n, r in ratios if n != ref]
        if internal_ratios:
            min_name, min_ratio = min(internal_ratios, key=lambda item: item[1])
            if min_ratio < 0.20 and ref_ratio > min_ratio * 1.8 and ref_ratio > 0.30:
                findings.append(
                    {
                        "kind": "masked_collapse",
                        "severity": "alert",
                        "layers": [min_name, ref],
                        "title": f"Internal collapse in '{min_name}' masked by '{ref}'",
                        "detail": f"'{min_name}' has low rank ratio ({min_ratio:.2f}) while '{ref}' re-expands to {ref_ratio:.2f} (possible whitening/BN inflation).",
                    }
                )

    # 4. Cone alerts based on CEF (centered energy fraction) + centered effective rank, plus manifold folding
    for name in active_names:
        g = geometry[name]
        aniso = g.get("anisotropy_raw")
        aniso_c = g.get("anisotropy_centered")
        cef = g.get("centered_energy_fraction")
        er = g.get("effective_rank", 0.0)
        er_ratio = g.get("effective_rank_ratio", 0.0)

        # Calibrated against frozen DINOv2 on static-background tasks (e.g. PushT: CEF~0.066, erank~27.7):
        # A genuine cone collapse requires BOTH low centered energy (CEF) AND collapsed centered effective rank!
        low_centered_rank = er < 8.0 or (er_ratio < 0.12 and er < 12.0)
        severe_cef_cone = cef is not None and cef < 0.05 and low_centered_rank
        confirmed_cone = (
            aniso is not None
            and aniso >= 0.75
            and (
                (cef is not None and cef < 0.20 and low_centered_rank)
                or (er_ratio < 0.15 and er < 8.0)
                or (aniso_c is not None and aniso_c >= 0.45)
            )
        )
        if severe_cef_cone or confirmed_cone:
            sev = "alert" if severe_cef_cone else "warn"
            cef_txt = f"CEF={cef * 100:.1f}%" if cef is not None else "CEF=n/a"
            an_txt = f"raw cos={aniso:.2f}" if aniso is not None else "raw cos=n/a"
            findings.append(
                {
                    "kind": "anisotropy",
                    "severity": sev,
                    "layers": [name],
                    "title": f"Narrow cone in '{name}' ({cef_txt}, centered erank={er:.1f}, {an_txt})",
                    "detail": "Low centered energy fraction or low centered rank confirms genuine cone collapse (not just a benign mean offset).",
                }
            )
        fold = g.get("folding_ratio")
        id_val = g.get("intrinsic_dim_twonn")
        if fold is not None and id_val is not None and er >= 4.0 and fold >= 2.8:
            findings.append(
                {
                    "kind": "manifold_folding",
                    "severity": "warn",
                    "layers": [name],
                    "title": f"Curved/folded manifold in '{name}' (Rank {er:.1f} vs TwoNN ID {id_val:.1f})",
                    "detail": f"Linear effective rank is {fold:.1f}x higher than non-linear TwoNN intrinsic dimension — high linear rank may reflect curvature/folding rather than genuine degrees of freedom.",
                }
            )

    # 5. Hook-level pathologies (token sinks, over-smoothing, dead blocks, BN drift, pre-BN collapse)
    for name in active_names:
        hs = hook_stats.get(name) or {}
        pre_bn_med = hs.get("pre_bn_std_median")
        pre_bn_dead = hs.get("pre_bn_dead_frac")
        if (pre_bn_med is not None and pre_bn_med < 0.02) or (
            pre_bn_dead is not None and pre_bn_dead >= 0.25
        ):
            findings.append(
                {
                    "kind": "pre_bn_collapse",
                    "severity": "alert",
                    "layers": [name],
                    "title": f"Pre-BatchNorm variance collapse in '{name}' (med σ={pre_bn_med if pre_bn_med is not None else 0:.4f})",
                    "detail": "Activations entering BatchNorm have vanishing std; post-BN output looks normalized only because BN amplifies near-zero noise.",
                }
            )
        outlier = hs.get("token_norm_max_ratio")
        if outlier is not None and outlier >= 5.0:
            findings.append(
                {
                    "kind": "token_sink",
                    "severity": "alert",
                    "layers": [name],
                    "title": f"Token norm outlier ({outlier:.1f}x median) in '{name}'",
                    "detail": "Attention sink / register-like token spike detected inside spatial/sequence tokens (invisible after global pooling).",
                }
            )
        tok_cos = hs.get("token_cosine_mean")
        if tok_cos is not None and tok_cos >= 0.85 and not _is_embedding_layer(name, hs):
            # Raw token cosine is inflated by any shared offset (positional/bias terms, DC).
            # Over-smoothing means nothing is left after removing the per-sample mean token.
            resid_er = hs.get("token_residual_erank")
            dc_frac = hs.get("token_dc_fraction")
            n_tok = _token_count(hs)
            er_thr = 8.0 if not n_tok else min(8.0, 0.5 * (float(n_tok) - 1.0))
            dc_txt = f", DC={dc_frac * 100:.0f}%" if dc_frac is not None else ""
            if resid_er is not None and resid_er >= er_thr:
                findings.append(
                    {
                        "kind": "token_dc",
                        "severity": "info",
                        "layers": [name],
                        "title": f"Shared token offset in '{name}' (raw cos={tok_cos:.2f}{dc_txt}, residual erank={resid_er:.1f})",
                        "detail": "Tokens share a large common component but stay diverse after removing it: not over-smoothing. "
                        "Attention logits may still be dominated by the shared part.",
                    }
                )
            else:
                er_txt = f", residual erank={resid_er:.1f}" if resid_er is not None else ""
                findings.append(
                    {
                        "kind": "oversmoothing",
                        "severity": "warn",
                        "layers": [name],
                        "title": f"Token over-smoothing (cos={tok_cos:.2f}{dc_txt}{er_txt}) in '{name}'",
                        "detail": "Tokens within each sample converge to the same vector: little diversity remains after removing the per-sample mean token.",
                    }
                )
        upd = hs.get("residual_update_ratio")
        if upd is not None and upd < 0.02:
            findings.append(
                {
                    "kind": "dead_block",
                    "severity": "warn",
                    "layers": [name],
                    "title": f"Near-identity block '{name}' (||Δ||/||x||={upd:.3f})",
                    "detail": "This block contributes almost zero update to the residual stream.",
                }
            )
        bn_drift = hs.get("bn_var_ratio")
        if bn_drift is not None and (bn_drift > 2.5 or bn_drift < 0.4):
            findings.append(
                {
                    "kind": "bn_drift",
                    "severity": "warn",
                    "layers": [name],
                    "title": f"BatchNorm stat drift ({bn_drift:.2f}x) in '{name}'",
                    "detail": "Batch variance diverges significantly from stored running_var; train vs eval representations will shift.",
                }
            )

    # 6. Gradient conflict & regularizer penetration pathologies (Task vs Reg)
    if grad_stats:
        for name in names:
            gs = grad_stats.get(name) or {}
            cos_val = gs.get("grad_cosine")
            ratio = gs.get("reg_to_task_ratio")
            if (
                cos_val is not None
                and cos_val <= -0.25
                and (ratio is None or 0.08 <= ratio <= 20.0)
            ):
                sev = "alert" if cos_val <= -0.45 else "warn"
                r_txt = f", reg/task={ratio:.2f}x" if ratio is not None else ""
                findings.append(
                    {
                        "kind": "grad_conflict",
                        "severity": sev,
                        "layers": [name],
                        "title": f"Gradient conflict in '{name}' (cos={cos_val:.2f}{r_txt})",
                        "detail": "Task and regularizer gradients point in opposing directions at this layer, causing destructive interference.",
                    }
                )
            if ratio is not None and ratio >= 5.0 and (cos_val is None or cos_val < 0.15):
                findings.append(
                    {
                        "kind": "task_drowning",
                        "severity": "alert",
                        "layers": [name],
                        "title": f"Regularizer drowning task gradient in '{name}' (reg/task={ratio:.1f}x)",
                        "detail": "Regularizer gradient vastly outweighs task gradient; consider reducing λ or warming up the regularizer.",
                    }
                )

        # Cosmetic regularizer: strong reg gradient at head/projector, vanishes in shared backbone blocks
        # Works for both single-head models and branched JEPA (predictor vs projector) models!
        reg_active = [
            (n, float(grad_stats[n].get("reg_grad_norm") or 0.0))
            for n in names
            if n in grad_stats and float(grad_stats[n].get("reg_grad_norm") or 0.0) > 1e-9
        ]
        if len(reg_active) >= 2:
            head_name, head_reg_norm = reg_active[-1]
            head_idx = names.index(head_name)
            earlier_reg = [
                (n, rn)
                for n, rn in reg_active[:-1]
                if names.index(n) < head_idx
                and float((grad_stats.get(n) or {}).get("task_grad_norm") or 0.0) > 1e-9
            ]
            if earlier_reg and head_reg_norm > 1e-6:
                weak_name, weak_reg_norm = min(earlier_reg, key=lambda item: item[1])
                pen_ratio = weak_reg_norm / head_reg_norm
                weak_rt = (grad_stats.get(weak_name) or {}).get("reg_to_task_ratio")
                if pen_ratio < 0.06 and (weak_rt is None or weak_rt < 0.05):
                    findings.append(
                        {
                            "kind": "cosmetic_regularizer",
                            "severity": "warn",
                            "layers": [weak_name, head_name],
                            "title": f"Cosmetic regularizer: {pen_ratio * 100:.1f}% reg grad reaches '{weak_name}' from '{head_name}'",
                            "detail": f"||∇L_reg|| drops from {head_reg_norm:.4f} at '{head_name}' to {weak_reg_norm:.4f} in '{weak_name}' — the projector absorbs the penalty instead of shaping the backbone.",
                        }
                    )

    return findings


def cross_run_unbiased_cka(
    layers_a: Sequence[str],
    acts_a: Mapping[str, np.ndarray],
    layers_b: Sequence[str],
    acts_b: Mapping[str, np.ndarray],
) -> list[list[float | None]]:
    """Compute a rectangular len(layers_a) x len(layers_b) unbiased linear CKA matrix."""
    names_a = list(layers_a)
    names_b = list(layers_b)
    if not names_a or not names_b:
        return []
    mats_a = [_as_matrix(acts_a[name], f"A:{name}") for name in names_a]
    mats_b = [_as_matrix(acts_b[name], f"B:{name}") for name in names_b]
    n = mats_a[0].shape[0]
    if any(m.shape[0] != n for m in mats_a) or any(m.shape[0] != n for m in mats_b):
        raise ValueError(
            "Cross-run comparison requires both runs to be evaluated on the same N aligned samples"
        )
    if n < 4:
        return [[None for _ in names_b] for _ in names_a]

    grams_a = [_zero_diag_gram(m) for m in mats_a]
    grams_b = [_zero_diag_gram(m) for m in mats_b]
    self_a = [_unbiased_hsic_from_grams(g, g) for g in grams_a]
    self_b = [_unbiased_hsic_from_grams(g, g) for g in grams_b]

    out: list[list[float | None]] = []
    for i in range(len(names_a)):
        row: list[float | None] = []
        for j in range(len(names_b)):
            if self_a[i] <= 1e-24 or self_b[j] <= 1e-24:
                row.append(0.0)
            else:
                xy = _unbiased_hsic_from_grams(grams_a[i], grams_b[j])
                val = xy / math.sqrt(self_a[i] * self_b[j])
                row.append(float(min(1.0, max(0.0, val))))
        out.append(row)
    return out


# ==================== HELD-OUT PROCRUSTES RETRIEVAL ====================

GROUP_COLUMN_CANDIDATES = (
    "episode",
    "episode_id",
    "episode_idx",
    "ep",
    "ep_id",
    "traj",
    "traj_id",
    "trajectory",
    "trajectory_id",
    "sequence",
    "sequence_id",
    "seq_id",
    "video",
    "video_id",
    "clip_id",
)


def detect_group_column(
    metadata: Mapping[str, Any] | None, preferred: str | None = None
) -> str | None:
    """Return the metadata column identifying episodes / trajectories, for leakage-free splits."""
    if not metadata:
        return None
    if preferred:
        return preferred if preferred in metadata else None
    lower = {str(key).lower(): key for key in metadata}
    for cand in GROUP_COLUMN_CANDIDATES:
        if cand in lower:
            return str(lower[cand])
    return None


def _as_state_matrix(states: Any, n: int) -> np.ndarray | None:
    """Coerce a ground-truth state column (scalars or vectors per sample) into [N, S] floats."""
    if states is None:
        return None
    try:
        arr = np.asarray(states, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 0 or arr.shape[0] != n:
        return None
    arr = arr.reshape(n, -1)
    if not np.isfinite(arr).all():
        return None
    return arr


def _split_fit_test(
    n: int, groups: Sequence[Any] | None, fit_fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Random fit/test split. With groups, whole groups (episodes) stay on one side."""
    target = int(round(n * float(fit_fraction)))
    target = min(max(target, 2), n - 2)
    if groups is not None:
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        n_groups = int(inv.max()) + 1 if inv.size else 0
        if n_groups >= 2:
            counts = np.bincount(inv, minlength=n_groups)
            chosen: list[int] = []
            total = 0
            for gi in rng.permutation(n_groups):
                if total >= target:
                    break
                chosen.append(int(gi))
                total += int(counts[gi])
            if n - total < 2 and len(chosen) > 1:
                total -= int(counts[chosen.pop()])
            fit_mask = np.isin(inv, np.asarray(chosen, dtype=np.int64))
            n_fit = int(fit_mask.sum())
            if 2 <= n_fit <= n - 2:
                return np.flatnonzero(fit_mask), np.flatnonzero(~fit_mask), True
    perm = rng.permutation(n)
    return np.sort(perm[:target]), np.sort(perm[target:]), False


def _pca_project(
    X: np.ndarray, fit_idx: np.ndarray, test_idx: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Center with the fit split mean and project both splits on the top-k fit principal axes."""
    fit = X[fit_idx]
    mu = fit.mean(axis=0, keepdims=True)
    fit_c = fit - mu
    _, _, vt = np.linalg.svd(fit_c, full_matrices=False)
    basis = vt[:k].T
    return fit_c @ basis, (X[test_idx] - mu) @ basis


def _row_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms > 1e-12, norms, 1.0)


def _ridge_map(A_fit: np.ndarray, B_fit: np.ndarray, A_test: np.ndarray) -> np.ndarray:
    """General linear map A -> B (ridge, alpha chosen by inner CV on the fit split only)."""
    alpha = _cv_ridge_predict(A_fit, B_fit, folds=5, seed=0).get("best_alpha") or 1e-2
    xm = A_fit.mean(axis=0, keepdims=True)
    ym = B_fit.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(A_fit - xm, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.repeat(ym, A_test.shape[0], axis=0)
    filt = s / (s * s + float(alpha) * float(s[0] * s[0]))
    weights = vt.T @ (filt[:, None] * (u.T @ (B_fit - ym)))
    return (A_test - xm) @ weights + ym


def _retrieval_stats(
    queries: np.ndarray,
    candidates: np.ndarray,
    topk: Sequence[int],
    states: np.ndarray | None = None,
    group_ids: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Row i of `queries` must retrieve row i of `candidates` (both row-normalized)."""
    sims = queries @ candidates.T
    true = np.diag(sims)
    ranks = np.sum(sims > true[:, None], axis=1)  # 0 = correct match ranked first
    out: dict[str, float | None] = {f"top{k}": float(np.mean(ranks < k)) for k in topk}
    out["mrr"] = float(np.mean(1.0 / (ranks + 1.0)))
    out["median_rank"] = float(np.median(ranks) + 1.0)
    out["match_cos"] = float(np.mean(true))  # continuous; does not saturate like top-1
    best = np.argmax(sims, axis=1)
    if states is not None:
        err = np.linalg.norm(states - states[best], axis=1)
        dists = pairwise_distances(states)
        m = dists.shape[0]
        mean_pair = float(dists.sum() / max(m * (m - 1), 1))
        out["state_err_top1"] = float(err.mean() / mean_pair) if mean_pair > 1e-12 else None
    if group_ids is not None:
        # Episode-level hit: the top-1 lands in the right episode (near-duplicate frames are
        # legitimate distractors for exact top-1 in video data).
        out["group_top1"] = float(np.mean(group_ids[best] == group_ids))
        same = group_ids[:, None] == group_ids[None, :]
        out["group_chance"] = float(np.mean(same.sum(axis=1) / same.shape[1]))
    return out


def _mean_std(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def _aggregate_retrieval(per_repeat: list[dict[str, float | None]]) -> dict[str, float | None]:
    keys = sorted({key for rep in per_repeat for key in rep})
    out: dict[str, float | None] = {}
    for key in keys:
        mean_v, std_v = _mean_std([rep.get(key) for rep in per_repeat])
        out[key] = mean_v
        out[f"{key}_std"] = std_v
    return out


def procrustes_retrieval(
    X_a: np.ndarray,
    X_b: np.ndarray,
    *,
    groups: Sequence[Any] | None = None,
    states: Any = None,
    fit_fraction: float = 0.7,
    n_components: int | None = None,
    topk: Sequence[int] = (1, 10),
    n_repeats: int = 5,
    seed: int = 0,
    with_ridge: bool = True,
    with_null: bool = True,
) -> dict[str, Any]:
    """Held-out retrieval after an orthogonal (Procrustes) alignment between two representations.

    Both spaces describe the SAME N samples (two runs, two layers, or a model vs a frozen
    reference). For each repeat:

    1. Split samples into fit / test. Pass ``groups`` (episode ids) so whole episodes stay on
       one side; with consecutive video frames a per-sample split leaks near-duplicates.
    2. Center each space with the fit mean and project on its top-k fit principal axes.
       By default ``k = min(d_a, d_b, n_fit // 4)``: an orthogonal map has ~k^2/2 parameters
       and is undetermined outside the span of the fit samples.
    3. Row-normalize, fit R = U V^T from SVD(A_fit^T B_fit), map the held-out rows and rank
       all held-out candidates by cosine. Reports top-k, MRR and median rank in both directions.

    Extras:
    - ``match_cos``: mean cosine between a mapped query and its true partner. Continuous, so it
      still separates runs when top-1 saturates at 1.0 (few, well-spread test samples).
    - ``ridge``: same protocol with a general linear map (alpha by inner CV on the fit split).
      ``isometry_gap_top1 = top1_ridge - top1`` (and ``isometry_gap_cos``) > ~0.15 means the
      spaces are linearly related but not by a rotation: Procrustes is then the wrong map to
      transfer latents (e.g. goals) between them.
    - ``state_err_top1`` (if ``states`` is given): ground-truth state distance between each
      query and its top-1 retrieval, divided by the mean pairwise state distance
      (0 = perfect, ~1 = random). It rewards shared state geometry, not image identity.
    - ``group_top1`` (if ``groups`` is given): fraction of top-1 hits inside the right episode,
      with its chance ``group_chance``. In video, frames of the same held-out episode are
      near-duplicate distractors, so exact top-1 is strict; read it with ``state_err_top1``.
    - ``null_permuted_top1``: the rotation is fitted on shuffled pairs (should sit at chance).
    - ``chance``: k / n_test. Always compare against an untrained (step 0) encoder too:
      random features often preserve enough pixel geometry to align well above chance.

    The inner CV that picks the ridge alpha is not grouped; if episodes leak inside the fit
    split, alpha comes out smaller and the ridge map overfits, which can only shrink the gap.
    """
    a = _as_matrix(X_a, "X_a")
    b = _as_matrix(X_b, "X_b")
    n = a.shape[0]
    if b.shape[0] != n:
        raise ValueError(
            f"procrustes_retrieval requires aligned rows; got {a.shape[0]} and {b.shape[0]}"
        )
    if groups is not None and len(groups) != n:
        raise ValueError(f"groups length {len(groups)} != number of samples {n}")

    warnings: list[str] = []
    group_codes: np.ndarray | None = None
    if groups is not None:
        _, group_codes = np.unique(np.asarray(groups), return_inverse=True)
        group_codes = group_codes.reshape(-1)
    result: dict[str, Any] = {
        "n": int(n),
        "n_fit": None,
        "n_test": None,
        "k_dims": None,
        "repeats": 0,
        "grouped": False,
        "n_groups": int(group_codes.max()) + 1 if group_codes is not None and group_codes.size else None,
        "metric": "cosine",
        "topk": [],
        "orthogonal": None,
        "ridge": None,
        "top1": None,
        "top1_std": None,
        "top10": None,
        "mrr": None,
        "match_cos": None,
        "top1_ridge": None,
        "match_cos_ridge": None,
        "isometry_gap_top1": None,
        "isometry_gap_cos": None,
        "chance": None,
        "null_permuted_top1": None,
        "lift_over_chance": None,
        "state_err_top1": None,
        "group_top1": None,
        "group_chance": None,
        "warnings": warnings,
    }
    if n < 8:
        warnings.append("too_few_samples")
        return result
    if _is_constant(a) or _is_constant(b):
        warnings.append("zero_variance")
        return result

    state_mat = _as_state_matrix(states, n)
    if states is not None and state_mat is not None:
        # Standardize each state dimension so coordinates in pixels, radians and velocities
        # contribute equally to the retrieval error (orientation should be passed as sin/cos).
        state_mean = state_mat.mean(axis=0, keepdims=True)
        state_std = state_mat.std(axis=0, keepdims=True)
        keep_state = state_std[0] > 1e-12
        state_mat = (
            (state_mat[:, keep_state] - state_mean[:, keep_state]) / state_std[:, keep_state]
            if bool(np.any(keep_state))
            else None
        )
    if states is not None and state_mat is None:
        warnings.append("states_ignored")
    if groups is None:
        warnings.append("no_groups")

    rng = np.random.default_rng(seed)
    topk_req = sorted({int(k) for k in topk if int(k) >= 1}) or [1]
    reps = max(1, int(n_repeats))
    recs: dict[str, list[dict[str, float | None]]] = {
        "orth_ab": [],
        "orth_ba": [],
        "ridge_ab": [],
        "ridge_ba": [],
    }
    null_top1: list[float] = []
    n_fits: list[int] = []
    n_tests: list[int] = []
    grouped_flags: list[bool] = []
    k_used: list[int] = []
    topk_used = topk_req

    for _ in range(reps):
        fit_idx, test_idx, grouped = _split_fit_test(n, group_codes, fit_fraction, rng)
        n_fit, n_test = int(fit_idx.size), int(test_idx.size)
        k_cap = max(1, min(a.shape[1], b.shape[1], n_fit - 1))
        if n_components is None:
            k = max(min(2, k_cap), min(k_cap, n_fit // 4))
        else:
            k = max(1, min(int(n_components), k_cap))
        a_fit, a_test = _pca_project(a, fit_idx, test_idx, k)
        b_fit, b_test = _pca_project(b, fit_idx, test_idx, k)
        a_fit_n, a_test_n = _row_normalize(a_fit), _row_normalize(a_test)
        b_fit_n, b_test_n = _row_normalize(b_fit), _row_normalize(b_test)

        u, _, vt = np.linalg.svd(a_fit_n.T @ b_fit_n)
        rot = u @ vt
        topk_used = [kk for kk in topk_req if kk <= n_test] or [1]
        extra = {
            "states": state_mat[test_idx] if state_mat is not None else None,
            "group_ids": group_codes[test_idx] if group_codes is not None else None,
        }

        recs["orth_ab"].append(_retrieval_stats(_row_normalize(a_test_n @ rot), b_test_n, topk_used, **extra))
        recs["orth_ba"].append(_retrieval_stats(_row_normalize(b_test_n @ rot.T), a_test_n, topk_used, **extra))
        if with_ridge:
            map_ab = _ridge_map(a_fit_n, b_fit_n, a_test_n)
            map_ba = _ridge_map(b_fit_n, a_fit_n, b_test_n)
            recs["ridge_ab"].append(_retrieval_stats(_row_normalize(map_ab), b_test_n, topk_used, **extra))
            recs["ridge_ba"].append(_retrieval_stats(_row_normalize(map_ba), a_test_n, topk_used, **extra))
        if with_null:
            perm = rng.permutation(n_fit)
            u0, _, vt0 = np.linalg.svd(a_fit_n.T @ b_fit_n[perm])
            null_top1.append(
                _retrieval_stats(_row_normalize(a_test_n @ (u0 @ vt0)), b_test_n, [1])["top1"] or 0.0
            )
        n_fits.append(n_fit)
        n_tests.append(n_test)
        grouped_flags.append(grouped)
        k_used.append(k)

    orth = {"a_to_b": _aggregate_retrieval(recs["orth_ab"]), "b_to_a": _aggregate_retrieval(recs["orth_ba"])}
    ridge = (
        {"a_to_b": _aggregate_retrieval(recs["ridge_ab"]), "b_to_a": _aggregate_retrieval(recs["ridge_ba"])}
        if with_ridge
        else None
    )

    def _both(block: Mapping[str, Mapping[str, float | None]] | None, key: str) -> float | None:
        if block is None:
            return None
        vals = [block[d].get(key) for d in ("a_to_b", "b_to_a")]
        vals = [float(v) for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    mean_test = float(np.mean(n_tests))
    pair_top1 = [
        0.5 * ((x.get("top1") or 0.0) + (y.get("top1") or 0.0))
        for x, y in zip(recs["orth_ab"], recs["orth_ba"])
    ]
    top1 = _both(orth, "top1")
    top1_ridge = _both(ridge, "top1")
    cos_orth = _both(orth, "match_cos")
    cos_ridge = _both(ridge, "match_cos")
    chance = {f"top{k}": float(min(1.0, k / mean_test)) for k in topk_used}

    k_final = int(round(float(np.mean(k_used))))
    if k_final < min(a.shape[1], b.shape[1]):
        warnings.append("pca_reduced")
    if groups is not None and not all(grouped_flags):
        warnings.append("group_split_fallback")
    if mean_test < 20:
        warnings.append("few_test_samples")
    if float(np.mean(n_fits)) < 4.0 * k_final:
        warnings.append("few_fit_samples")

    result.update(
        {
            "n_fit": int(round(float(np.mean(n_fits)))),
            "n_test": int(round(mean_test)),
            "k_dims": k_final,
            "repeats": reps,
            "grouped": bool(groups is not None and all(grouped_flags)),
            "topk": list(topk_used),
            "orthogonal": orth,
            "ridge": ridge,
            "top1": top1,
            "top1_std": float(np.std(pair_top1)),
            "top10": _both(orth, "top10"),
            "mrr": _both(orth, "mrr"),
            "match_cos": cos_orth,
            "top1_ridge": top1_ridge,
            "match_cos_ridge": cos_ridge,
            "isometry_gap_top1": (
                float(top1_ridge - top1) if top1_ridge is not None and top1 is not None else None
            ),
            "isometry_gap_cos": (
                float(cos_ridge - cos_orth) if cos_ridge is not None and cos_orth is not None else None
            ),
            "chance": chance,
            "null_permuted_top1": (float(np.mean(null_top1)) if null_top1 else None),
            "lift_over_chance": (
                float(top1 / chance["top1"]) if top1 is not None and chance.get("top1") else None
            ),
            "state_err_top1": _both(orth, "state_err_top1"),
            "group_top1": _both(orth, "group_top1"),
            "group_chance": _both(orth, "group_chance"),
        }
    )
    return result


def _safe_delta(b: float | None, a: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(b - a)


def compare_runs(
    layers_a: Sequence[str],
    acts_a: Mapping[str, np.ndarray],
    layers_b: Sequence[str],
    acts_b: Mapping[str, np.ndarray],
    *,
    geom_a: Mapping[str, Mapping[str, Any]] | None = None,
    geom_b: Mapping[str, Mapping[str, Any]] | None = None,
    dir_a: Mapping[str, Mapping[str, Any]] | None = None,
    dir_b: Mapping[str, Mapping[str, Any]] | None = None,
    k: int = 10,
    groups: Sequence[Any] | None = None,
    states: Any = None,
    procrustes: bool = True,
    procrustes_repeats: int = 3,
    procrustes_max_samples: int = 2000,
) -> dict[str, Any]:
    """Compare Baseline/Original run (A) vs Regularized/Modified run (B) on aligned samples.

    Answers:
    - Did the regularizer propagate into internal encoder blocks, or only cosmetically whiten Z?
    - How did effective rank, anisotropy, off-diagonal correlation, and Gaussianity (kurtosis) shift?
    - Does B preserve A's representations (R^2(B->A), cross-CKA, kNN overlap) or overwrite them?
    - Are both runs the same geometry up to a rotation? (held-out Procrustes retrieval; pass
      ``groups`` = episode ids so no episode is used both to fit and to test the rotation, and
      ``states`` = ground-truth state vectors to score retrieval errors in state space)
    """
    la = list(layers_a)
    lb = list(layers_b)
    if not la or not lb:
        raise ValueError("Both runs must expose at least one layer")

    ga = dict(geom_a) if geom_a is not None else {n: layer_geometry(acts_a[n]) for n in la}
    gb = dict(geom_b) if geom_b is not None else {n: layer_geometry(acts_b[n]) for n in lb}
    cross_cka = cross_run_unbiased_cka(la, acts_a, lb, acts_b)

    # Align layers: exact shared names first; otherwise proportional depth matching
    shared = [name for name in la if name in set(lb)]
    if len(shared) >= max(2, min(len(la), len(lb)) // 2):
        pairs = [(name, name, name) for name in shared]
    else:
        m = min(len(la), len(lb))
        idx_a = np.round(np.linspace(0, len(la) - 1, m)).astype(int)
        idx_b = np.round(np.linspace(0, len(lb) - 1, m)).astype(int)
        pairs = [
            (la[int(ia)], lb[int(ib)], la[int(ia)] if la[int(ia)] == lb[int(ib)] else f"{la[int(ia)]} vs {lb[int(ib)]}")
            for ia, ib in zip(idx_a, idx_b)
        ]

    idx_map_a = {name: i for i, name in enumerate(la)}
    idx_map_b = {name: i for i, name in enumerate(lb)}

    # Held-out Procrustes retrieval: cheap per-layer version (no ridge / null) on a common
    # deterministic subsample, full version (ridge isometry gap + permuted null) on the final pair.
    proc_rows: np.ndarray | None = None
    proc_groups: list[Any] | None = None
    proc_states: np.ndarray | None = None
    if procrustes and pairs:
        n_rows = _as_matrix(acts_a[pairs[0][0]]).shape[0]
        proc_rows = np.arange(n_rows)
        if procrustes_max_samples and n_rows > int(procrustes_max_samples):
            sub_rng = np.random.default_rng(12345)
            proc_rows = np.sort(sub_rng.choice(n_rows, size=int(procrustes_max_samples), replace=False))
        if groups is not None and len(groups) == n_rows:
            g_arr = np.asarray(groups)
            proc_groups = list(g_arr[proc_rows])
        st = _as_state_matrix(states, n_rows)
        if st is not None:
            proc_states = st[proc_rows]
    final_alignment: dict[str, Any] | None = None

    matched: list[dict[str, Any]] = []
    for pair_idx, (name_a, name_b, label) in enumerate(pairs):
        xa = acts_a[name_a]
        xb = acts_b[name_b]
        dire = directional_analysis(xa, xb)
        nb = neighborhood_preservation(xa, xb, k=k)
        proc: dict[str, Any] | None = None
        if proc_rows is not None:
            is_final = pair_idx == len(pairs) - 1
            proc = procrustes_retrieval(
                _as_matrix(xa)[proc_rows],
                _as_matrix(xb)[proc_rows],
                groups=proc_groups,
                states=proc_states,
                n_repeats=procrustes_repeats,
                with_ridge=is_final,
                with_null=is_final,
            )
            if is_final:
                final_alignment = proc
        cka_val = cross_cka[idx_map_a[name_a]][idx_map_b[name_b]]
        g_a = ga[name_a]
        g_b = gb[name_b]
        hv_a = (dir_a or {}).get(name_a, {}).get("hidden_variance_fraction")
        hv_b = (dir_b or {}).get(name_b, {}).get("hidden_variance_fraction")
        matched.append(
            {
                "label": label,
                "layer_a": name_a,
                "layer_b": name_b,
                "a": {
                    "effective_rank": g_a.get("effective_rank"),
                    "effective_rank_ratio": g_a.get("effective_rank_ratio"),
                    "anisotropy_raw": g_a.get("anisotropy_raw"),
                    "centered_energy_fraction": g_a.get("centered_energy_fraction"),
                    "offdiag_corr_rms": g_a.get("offdiag_corr_rms"),
                    "var_uniformity_cv": g_a.get("var_uniformity_cv"),
                    "mean_abs_excess_kurtosis": g_a.get("mean_abs_excess_kurtosis"),
                    "mean_abs_skew": g_a.get("mean_abs_skew"),
                    "alpha_req": g_a.get("alpha_req"),
                    "hidden_variance_fraction": hv_a,
                    "spectrum_ranks": g_a.get("spectrum_ranks", []),
                    "spectrum_values": g_a.get("spectrum_values", []),
                },
                "b": {
                    "effective_rank": g_b.get("effective_rank"),
                    "effective_rank_ratio": g_b.get("effective_rank_ratio"),
                    "anisotropy_raw": g_b.get("anisotropy_raw"),
                    "centered_energy_fraction": g_b.get("centered_energy_fraction"),
                    "offdiag_corr_rms": g_b.get("offdiag_corr_rms"),
                    "var_uniformity_cv": g_b.get("var_uniformity_cv"),
                    "mean_abs_excess_kurtosis": g_b.get("mean_abs_excess_kurtosis"),
                    "mean_abs_skew": g_b.get("mean_abs_skew"),
                    "alpha_req": g_b.get("alpha_req"),
                    "hidden_variance_fraction": hv_b,
                    "spectrum_ranks": g_b.get("spectrum_ranks", []),
                    "spectrum_values": g_b.get("spectrum_values", []),
                },
                "deltas": {
                    "effective_rank": _safe_delta(g_b.get("effective_rank"), g_a.get("effective_rank")),
                    "effective_rank_ratio": _safe_delta(g_b.get("effective_rank_ratio"), g_a.get("effective_rank_ratio")),
                    "anisotropy_raw": _safe_delta(g_b.get("anisotropy_raw"), g_a.get("anisotropy_raw")),
                    "centered_energy_fraction": _safe_delta(g_b.get("centered_energy_fraction"), g_a.get("centered_energy_fraction")),
                    "offdiag_corr_rms": _safe_delta(g_b.get("offdiag_corr_rms"), g_a.get("offdiag_corr_rms")),
                    "mean_abs_excess_kurtosis": _safe_delta(g_b.get("mean_abs_excess_kurtosis"), g_a.get("mean_abs_excess_kurtosis")),
                    "hidden_variance_fraction": _safe_delta(hv_b, hv_a),
                },
                "cross": {
                    "unbiased_cka": cka_val,
                    "r2_a_to_b": dire["r2_layer_to_ref"],
                    "r2_b_to_a": dire["r2_ref_to_layer"],
                    "info_lost_from_a": dire["hidden_variance_fraction"],
                    "knn_overlap": nb["knn_overlap"],
                    "trustworthiness": nb["trustworthiness"],
                    "continuity": nb["continuity"],
                    "procrustes_top1": (proc or {}).get("top1"),
                    "procrustes_top10": (proc or {}).get("top10"),
                    "procrustes_match_cos": (proc or {}).get("match_cos"),
                    "procrustes_chance_top1": ((proc or {}).get("chance") or {}).get("top1"),
                    "procrustes_state_err": (proc or {}).get("state_err_top1"),
                    "procrustes_isometry_gap": (proc or {}).get("isometry_gap_top1"),
                },
            }
        )

    # Automatic Regularizer Verdicts
    verdicts: list[dict[str, Any]] = []
    if len(matched) >= 2:
        final = matched[-1]
        internal = matched[:-1]
        d_rank_final = final["deltas"]["effective_rank_ratio"] or 0.0
        internal_rank_deltas = [
            m["deltas"]["effective_rank_ratio"]
            for m in internal
            if m["deltas"]["effective_rank_ratio"] is not None
        ]
        d_rank_internal = float(np.mean(internal_rank_deltas)) if internal_rank_deltas else 0.0

        if d_rank_final > 0.08 and d_rank_internal < 0.025:
            verdicts.append(
                {
                    "severity": "alert",
                    "kind": "cosmetic_whitening",
                    "title": f"Cosmetic final-layer effect: Z rank ratio +{d_rank_final*100:.1f}%, internal avg {d_rank_internal*100:+.1f}%",
                    "detail": "The regularizer expanded the final projection without substantially improving internal backbone rank.",
                }
            )
        elif d_rank_internal >= 0.04:
            verdicts.append(
                {
                    "severity": "ok",
                    "kind": "backbone_propagation",
                    "title": f"Backbone-wide improvement: internal rank ratio +{d_rank_internal*100:.1f}%, final {d_rank_final*100:+.1f}%",
                    "detail": "Regularizer gradients propagated into internal encoder blocks rather than only whitening the final layer.",
                }
            )

        d_corr = final["deltas"]["offdiag_corr_rms"]
        if d_corr is not None and d_corr <= -0.05:
            verdicts.append(
                {
                    "severity": "ok",
                    "kind": "decorrelation",
                    "title": f"Strong decorrelation in '{final['layer_b']}' (off-diag corr {d_corr:+.3f})",
                    "detail": "Off-diagonal feature redundancy dropped substantially compared to baseline.",
                }
            )
        d_kurt = final["deltas"]["mean_abs_excess_kurtosis"]
        if d_kurt is not None and d_kurt <= -0.25:
            verdicts.append(
                {
                    "severity": "ok",
                    "kind": "gaussianity",
                    "title": f"Closer to isotropic Gaussian in '{final['layer_b']}' (|excess kurtosis| {d_kurt:+.2f})",
                    "detail": "Marginal feature distributions moved closer to Gaussian (excess kurtosis -> 0).",
                }
            )
        final_cka = final["cross"]["unbiased_cka"]
        if final_cka is not None and final_cka < 0.55:
            verdicts.append(
                {
                    "severity": "warn",
                    "kind": "representation_shift",
                    "title": f"Substantial final representation shift (Cross-CKA = {final_cka:.2f})",
                    "detail": "Check Probes A vs B to verify whether the regularizer preserved task-relevant signal.",
                }
            )

    if final_alignment is not None and final_alignment.get("top1") is not None and matched:
        fin_label = matched[-1]["label"]
        top1 = float(final_alignment["top1"])
        chance1 = float((final_alignment.get("chance") or {}).get("top1") or 0.0)
        state_err = final_alignment.get("state_err_top1")
        gap = final_alignment.get("isometry_gap_top1")
        split_note = (
            "episode-grouped split"
            if final_alignment.get("grouped")
            else "random split; pass episode ids as groups to avoid near-duplicate leakage"
        )
        if top1 <= max(2.0 * chance1, chance1 + 0.02) and (state_err is None or state_err >= 0.8):
            verdicts.append(
                {
                    "severity": "warn",
                    "kind": "no_shared_geometry",
                    "title": f"Held-out Procrustes retrieval at chance in '{fin_label}' (top-1 {top1:.2f} vs chance {chance1:.2f})",
                    "detail": f"No rotation maps one final space onto the other on unseen samples ({split_note}).",
                }
            )
        elif top1 >= 0.8:
            verdicts.append(
                {
                    "severity": "ok",
                    "kind": "shared_geometry",
                    "title": f"Same geometry up to rotation in '{fin_label}' (held-out Procrustes top-1 {top1:.2f}, chance {chance1:.2f})",
                    "detail": f"A single orthogonal map aligns unseen samples ({split_note}); the runs differ mostly by rotation.",
                }
            )
        if gap is not None and gap >= 0.15:
            verdicts.append(
                {
                    "severity": "warn",
                    "kind": "non_isometric_alignment",
                    "title": f"Linearly related but not by a rotation (ridge top-1 exceeds Procrustes by {gap:.2f})",
                    "detail": "Scales/shears differ between the runs: transfer latents with a general linear map, not Procrustes.",
                }
            )

    return {
        "layers_a": la,
        "layers_b": lb,
        "cross_cka_matrix": cross_cka,
        "matched": matched,
        "verdicts": verdicts,
        "alignment": final_alignment,
    }


# ==================== CHEN (2026) arXiv:2612.26987 DIAGNOSTICS ====================

def sigreg_characteristic_stats(
    X: np.ndarray,
    *,
    num_slices: int = 48,
    seed: int = 0,
    eps: float = 1e-8,
    normalize: bool = True,
) -> dict[str, Any]:
    """Empirical SIGReg characteristic-function discrepancy on the LeJEPA grid (Eq. 4).

    Grid from Balestriero & LeCun / Chen (2026) Sec. 2.2:
      t_j = 5j / 8 for -8 <= j <= 8, p_j = exp(-t_j^2 / 2),
      w_j = (5/8) * p_j with endpoint weights halved.

    ``rn`` uses the complex discrepancy |phi_hat(t) - exp(-t^2/2)|^2 (real AND imaginary parts),
    averaged over deterministic random unit directions.

    - ``normalize=True`` (default, "shape" statistic): X is centered and divided by its global
      RMS per dimension first, so a mean offset or a global scale are NOT penalized; only
      anisotropy, correlations and non-Gaussian shape remain.
    - ``normalize=False`` ("raw" statistic): X is used as is, which is what a SIGReg loss on
      these embeddings sees (offsets rotate the phase, scale != 1 changes the decay).

    ``cf_mae`` and ``curve`` use the modulus |phi_hat|, which is blind to the phase (offsets).
    """
    arr = _as_matrix(X)
    n, dim = arr.shape
    j = np.arange(-8, 9, dtype=np.float64)
    t_full = (5.0 / 8.0) * j
    p_full = np.exp(-0.5 * t_full * t_full)
    w_full = (5.0 / 8.0) * p_full
    w_full[0] *= 0.5
    w_full[-1] *= 0.5
    # Exact expected finite-N floor when true law is N(0, 1): sum w_j (1 - p_j^2)
    finite_n_floor = float(np.sum(w_full * (1.0 - p_full * p_full)))

    pos_mask = j >= 0
    t_pos = [float(v) for v in t_full[pos_mask]]
    target_pos = [float(v) for v in p_full[pos_mask]]

    if n < 4:
        return {
            "rn": None,
            "finite_n_floor": finite_n_floor,
            "cf_mae": None,
            "curve": {"t": t_pos, "target": target_pos, "empirical": [None] * len(t_pos)},
        }

    if normalize:
        centered = arr - arr.mean(axis=0, keepdims=True)
        rms_per_dim = math.sqrt(float(np.mean(centered * centered)))
        if rms_per_dim <= eps:
            # Constant / collapsed code: phi_hat = 1 everywhere
            rn_const = float(np.sum(w_full * float(n) * (1.0 - p_full) ** 2))
            mae_const = float(np.mean(np.abs(1.0 - p_full[pos_mask])))
            return {
                "rn": rn_const,
                "finite_n_floor": finite_n_floor,
                "cf_mae": mae_const,
                "curve": {"t": t_pos, "target": target_pos, "empirical": [1.0] * len(t_pos)},
            }
        scaled = centered / rms_per_dim  # [N, D]
    else:
        scaled = arr  # raw embeddings, exactly as the regularizer sees them
    if dim == 1:
        proj = scaled  # [N, 1]
    else:
        rng = np.random.default_rng(seed)
        dirs = rng.normal(size=(dim, int(num_slices)))
        dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
        proj = scaled @ dirs  # [N, S]

    # Compute empirical characteristic function phi_hat(t_j, s) = mean_n exp(i t_j proj_{n, s})
    # Vectorized over frequencies t_j: [F, N, S] -> average over N -> [F, S]
    phases = t_full[:, None, None] * proj[None, :, :]
    phi_re = np.mean(np.cos(phases), axis=1)  # [17, S]
    phi_im = np.mean(np.sin(phases), axis=1)  # [17, S]
    diff_sq = (phi_re - p_full[:, None]) ** 2 + phi_im ** 2  # [17, S]
    rn_per_slice = float(n) * np.sum(w_full[:, None] * diff_sq, axis=0)
    rn = float(np.mean(rn_per_slice))

    phi_abs_pos = np.mean(np.sqrt(phi_re[pos_mask] ** 2 + phi_im[pos_mask] ** 2), axis=1)
    cf_mae = float(np.mean(np.abs(phi_abs_pos - p_full[pos_mask])))

    return {
        "rn": rn,
        "finite_n_floor": finite_n_floor,
        "cf_mae": cf_mae,
        "curve": {
            "t": t_pos,
            "target": target_pos,
            "empirical": [float(v) for v in phi_abs_pos],
        },
    }


def readout_robustness(
    X: np.ndarray,
    targets: Sequence[Any],
    *,
    sigmas: Sequence[float] = (0.0, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 2.0),
    task: str = "auto",
    folds: int = 5,
    repeats: int = 3,
    seed: int = 0,
    eps: float = 1e-8,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate readout accuracy/R^2 under additive Gaussian readout noise sigma * W_0.

    Implements Chen (2026) Sec. 4.2-4.3 & Theorem 3 (Fig. 2B):
    Exposes microscopic / fragile encodings where clean (sigma=0) accuracy is ~99%
    but collapses immediately under tiny readout noise sigma > 0.
    """
    arr = _as_matrix(X)
    n, dim = arr.shape
    sigma_list = [float(s) for s in sigmas]
    resolved = _infer_probe_task(targets) if task == "auto" else task

    centered = arr - arr.mean(axis=0, keepdims=True)
    noise_unit = math.sqrt(float(np.mean(centered * centered)))

    chance = 0.0
    if resolved == "classification":
        n_cls = int(np.unique(np.asarray(targets)).size)
        chance = 1.0 / float(max(1, n_cls))

    if n < 6 or noise_unit <= eps:
        return {
            "task": resolved,
            "metric": "balanced_accuracy" if resolved == "classification" else "r2",
            "chance_level": chance,
            "sigmas": sigma_list,
            "scores": [None] * len(sigma_list),
            "clean_score": None,
            "sigma_50": None,
            "auc_robustness": None,
            "fragile": False,
        }

    scores: list[float | None] = []
    metric_name = "balanced_accuracy" if resolved == "classification" else "r2"
    for idx_s, sigma in enumerate(sigma_list):
        if sigma <= 0.0:
            res = probe_layer(arr, targets, task=resolved, folds=folds, seed=seed, n_boot=0, groups=groups)
            metric_name = res.get("metric") or metric_name
            scores.append(res["linear_score"])
        else:
            reps: list[float] = []
            for rep in range(max(1, int(repeats))):
                rng = np.random.default_rng(seed + 1009 * idx_s + 37 * rep)
                noisy = arr + (sigma * noise_unit) * rng.normal(size=arr.shape)
                res = probe_layer(noisy, targets, task=resolved, folds=folds, seed=seed, n_boot=0, groups=groups)
                if res["linear_score"] is not None:
                    reps.append(float(res["linear_score"]))
            scores.append(float(np.mean(reps)) if reps else None)

    clean = scores[0]
    sigma_50: float | None = None
    auc_robustness: float | None = None
    fragile = False

    if clean is not None:
        clean_excess = max(0.0, float(clean) - chance)
        if clean_excess > 1e-4:
            target_half = chance + 0.5 * clean_excess
            # Interpolate sigma_50 on log-spaced sigma axis
            sigma_50 = float(sigma_list[-1])
            for i in range(1, len(sigma_list)):
                s_prev, s_cur = scores[i - 1], scores[i]
                if s_prev is None or s_cur is None:
                    continue
                if s_cur <= target_half:
                    denom = max(1e-12, s_prev - s_cur)
                    frac = min(1.0, max(0.0, (s_prev - target_half) / denom))
                    sigma_50 = float(sigma_list[i - 1] + frac * (sigma_list[i] - sigma_list[i - 1]))
                    break

            # Normalized AUC over log1p(sigma)
            xs = np.log1p(np.asarray(sigma_list, dtype=np.float64))
            ys = np.array(
                [
                    min(1.0, max(0.0, ((s if s is not None else chance) - chance) / clean_excess))
                    for s in scores
                ],
                dtype=np.float64,
            )
            span = float(xs[-1] - xs[0])
            if span > 1e-12:
                auc_robustness = float(np.trapezoid(ys, xs) / span)

            # Fragile encoding alert: strong clean score (> 0.35 excess) that halves below sigma = 0.08
            if clean_excess >= 0.35 and sigma_50 < 0.08:
                fragile = True

    return {
        "task": resolved,
        "metric": metric_name,
        "chance_level": float(chance),
        "sigmas": sigma_list,
        "scores": scores,
        "clean_score": clean,
        "sigma_50": sigma_50,
        "auc_robustness": auc_robustness,
        "fragile": fragile,
    }


def readout_robustness_by_depth(
    layer_names: Sequence[str],
    matrices: Mapping[str, np.ndarray],
    targets: Sequence[Any],
    *,
    sigmas: Sequence[float] = (0.0, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 2.0),
    task: str = "auto",
    folds: int = 5,
    repeats: int = 2,
    seed: int = 0,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    names = list(layer_names)
    resolved = _infer_probe_task(targets) if task == "auto" else task
    per_layer = {
        name: readout_robustness(
            matrices[name],
            targets,
            sigmas=sigmas,
            task=resolved,
            folds=folds,
            repeats=repeats,
            seed=seed,
            groups=groups,
        )
        for name in names
    }
    first = next(iter(per_layer.values()), {})
    return {
        "task": resolved,
        "metric": first.get("metric"),
        "chance_level": first.get("chance_level", 0.0),
        "sigmas": list(sigmas),
        "layers": names,
        "per_layer": per_layer,
        "clean_scores": [per_layer[n]["clean_score"] for n in names],
        "sigma_50_by_layer": [per_layer[n]["sigma_50"] for n in names],
        "auc_by_layer": [per_layer[n]["auc_robustness"] for n in names],
        "fragile_layers": [n for n in names if per_layer[n]["fragile"]],
    }


def _encode_factor_design(values: Sequence[Any]) -> np.ndarray:
    """Encode discrete (one-hot) or continuous (standardized poly degree-3) factor as 2D design matrix."""
    arr = np.asarray(values)
    n = arr.shape[0]
    kind = _infer_probe_task(values)
    if kind == "classification":
        classes, inv = np.unique(arr, return_inverse=True)
        design = np.eye(classes.size, dtype=np.float64)[inv]
        return design
    y = np.asarray(values, dtype=np.float64)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    mu = float(y.mean())
    std = float(y.std())
    z = (y - mu) / (std if std > 1e-12 else 1.0)
    # Degree-3 polynomial captures monotonic, U-shaped, and cubic dependencies without overfitting
    return np.column_stack([z, z * z, z * z * z])


def _constant_within_groups(values: Sequence[Any], codes: np.ndarray) -> bool:
    arr = np.asarray(values)
    keys = arr.astype(str) if arr.ndim == 1 else np.array([str(v) for v in arr.tolist()])
    first: dict[int, str] = {}
    for g, v in zip(codes.tolist(), keys.tolist()):
        if first.setdefault(g, v) != v:
            return False
    return True


def factor_variance_decomposition(
    X: np.ndarray,
    factor_a: Sequence[Any],
    factor_b: Sequence[Any] | None = None,
    *,
    folds: int = 5,
    seed: int = 0,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Out-of-fold orthogonal variance decomposition for background/slow A vs task B (Lemma 1).

    Computes:
      - var_explained_by_a = R^2(phi(A) -> X)
      - h_fraction = 1 - var_explained_by_a  (approx E[Var(Z | A)] / Var(Z), Chen 2026 Lemma 1!)
      - var_explained_by_b, unique_b_fraction, shared_ab_fraction, residual_fraction
      - hijacking_ratio = var_a / (var_a + var_b)
    """
    arr = _as_matrix(X)
    n = arr.shape[0]
    if len(factor_a) != n:
        raise ValueError(f"factor_a length {len(factor_a)} != X rows {n}")
    if factor_b is not None and len(factor_b) != n:
        raise ValueError(f"factor_b length {len(factor_b)} != X rows {n}")

    group_note = None
    if groups is not None:
        codes = _group_codes(groups, n)
        # A categorical factor that is constant inside every episode (e.g. a per-episode
        # background id) has unseen categories in every held-out episode: a grouped split would
        # report R^2 ~ 0 by construction. Use a per-sample split for that decomposition instead.
        for fac in (factor_a, factor_b):
            if fac is not None and _infer_probe_task(fac) == "classification" and _constant_within_groups(fac, codes):
                groups = None
                group_note = "categorical_factor_nested_in_groups"
                break
    des_a = _encode_factor_design(factor_a)
    r2_a_raw = _cv_ridge_predict(des_a, arr, folds=folds, seed=seed, groups=groups)["r2"]
    var_a = float(min(1.0, max(0.0, r2_a_raw))) if r2_a_raw is not None else None
    h_frac = float(1.0 - var_a) if var_a is not None else None

    if factor_b is None:
        return {
            "var_explained_by_a": var_a,
            "h_fraction": h_frac,
            "var_explained_by_b": None,
            "unique_b_fraction": None,
            "unique_a_fraction": var_a,
            "shared_ab_fraction": None,
            "residual_fraction": h_frac,
            "hijacking_ratio": None,
            "grouped": groups is not None,
            "group_split_skipped": group_note,
        }

    des_b = _encode_factor_design(factor_b)
    r2_b_raw = _cv_ridge_predict(des_b, arr, folds=folds, seed=seed, groups=groups)["r2"]
    var_b = float(min(1.0, max(0.0, r2_b_raw))) if r2_b_raw is not None else None

    des_ab = np.hstack([des_a, des_b])
    r2_ab_raw = _cv_ridge_predict(des_ab, arr, folds=folds, seed=seed, groups=groups)["r2"]
    if var_a is None or var_b is None or r2_ab_raw is None:
        return {
            "var_explained_by_a": var_a,
            "h_fraction": h_frac,
            "var_explained_by_b": var_b,
            "unique_b_fraction": None,
            "unique_a_fraction": None,
            "shared_ab_fraction": None,
            "residual_fraction": None,
            "hijacking_ratio": None,
            "grouped": groups is not None,
            "group_split_skipped": group_note,
        }

    var_ab = float(min(1.0, max(var_a, var_b, r2_ab_raw)))
    unique_b = float(max(0.0, var_ab - var_a))
    unique_a = float(max(0.0, var_ab - var_b))
    shared_ab = float(max(0.0, var_a + var_b - var_ab))
    residual = float(max(0.0, 1.0 - var_ab))
    denom = var_a + var_b
    hijacking = float(var_a / denom) if denom > 1e-8 else 0.0

    return {
        "var_explained_by_a": var_a,
        "h_fraction": h_frac,
        "var_explained_by_b": var_b,
        "unique_b_fraction": unique_b,
        "unique_a_fraction": unique_a,
        "shared_ab_fraction": shared_ab,
        "residual_fraction": residual,
        "hijacking_ratio": hijacking,
        "grouped": groups is not None,
        "group_split_skipped": group_note,
    }


def factor_decomposition_by_depth(
    layer_names: Sequence[str],
    matrices: Mapping[str, np.ndarray],
    factor_a: Sequence[Any],
    factor_b: Sequence[Any] | None = None,
    *,
    folds: int = 5,
    seed: int = 0,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    names = list(layer_names)
    per_layer = {
        name: factor_variance_decomposition(
            matrices[name], factor_a, factor_b, folds=folds, seed=seed, groups=groups
        )
        for name in names
    }
    final = per_layer[names[-1]] if names else {}
    h_final = final.get("h_fraction")
    var_a_final = final.get("var_explained_by_a")
    uniq_b_final = final.get("unique_b_fraction")
    hijacked = bool(
        (h_final is not None and h_final < 0.20)
        or (
            var_a_final is not None
            and uniq_b_final is not None
            and var_a_final > 0.65
            and uniq_b_final < 0.08
        )
    )
    return {
        "layers": names,
        "per_layer": per_layer,
        "var_a": [per_layer[n]["var_explained_by_a"] for n in names],
        "var_b": [per_layer[n]["var_explained_by_b"] for n in names],
        "h_fraction": [per_layer[n]["h_fraction"] for n in names],
        "unique_b": [per_layer[n]["unique_b_fraction"] for n in names],
        "residual": [per_layer[n]["residual_fraction"] for n in names],
        "hijacking_detected": hijacked,
    }


def intrinsic_dim_twonn(
    X: np.ndarray,
    *,
    trim_fraction: float = 0.10,
    max_samples: int = 2000,
    seed: int = 0,
    eps: float = 1e-12,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> float | None:
    """Estimate non-linear local intrinsic dimension via TwoNN (Facco et al., 2017).

    Uses the ratio mu_i = r_{2,i} / r_{1,i} of the 2nd to 1st nearest distinct Euclidean
    neighbor distances. Under a locally uniform d-dimensional manifold,
    -log(1 - F(mu)) = d * log(mu). Trimming the top 10% extreme ratios prevents outliers
    from skewing the through-origin regression slope.

    With ``groups`` (episode ids), neighbors from the same episode are excluded when finding
    r_1 and r_2. Consecutive video frames are near-duplicates of their own episode, so the
    ungrouped estimator measures the 1-D temporal trajectory instead of state-space geometry.
    """
    arr = _as_matrix(X)
    n, _ = arr.shape
    codes = _group_codes(groups, n) if groups is not None else None
    if n < 6:
        return None
    if codes is not None and int(codes.max()) + 1 < 2:
        return None
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        arr = arr[idx]
        codes = codes[idx] if codes is not None else None
        n = max_samples

    dists = pairwise_distances(arr, metric="euclidean")
    np.fill_diagonal(dists, np.inf)
    part = np.sort(dists, axis=1) if codes is None else None
    ratios: list[float] = []
    for i in range(n):
        if codes is not None:
            row = dists[i].copy()
            row[codes == codes[i]] = np.inf
            row = np.sort(row)
        else:
            row = part[i]
        nz = row[row > eps]
        if nz.size >= 2 and np.isfinite(nz[0]) and np.isfinite(nz[1]):
            mu = float(nz[1] / nz[0])
            if mu > 1.0 + 1e-12 and math.isfinite(mu):
                ratios.append(mu)
    if len(ratios) < 5:
        return None

    mu_sorted = np.sort(np.asarray(ratios, dtype=np.float64))
    m = mu_sorted.size
    # Empirical CDF F_i = i / (m + 1) for i = 1..m (strictly in (0, 1))
    cdf = np.arange(1, m + 1, dtype=np.float64) / float(m + 1)
    keep = max(4, int(math.floor(m * (1.0 - float(trim_fraction)))))
    x = np.log(mu_sorted[:keep])
    y = -np.log(1.0 - cdf[:keep])
    denom = float(np.dot(x, x))
    if denom <= eps:
        return None
    slope = float(np.dot(x, y) / denom)
    if not math.isfinite(slope) or slope <= 0.0:
        return None
    return float(slope)


def gradient_conflict_stats(
    grad_task: np.ndarray | None,
    grad_reg: np.ndarray | None,
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Quantify directional conflict and magnitude balance between task and regularizer gradients.

    Accepts arbitrary-shape arrays [B, ...] for the two gradients with respect to the same layer
    activation h_l. Either input may be None (if that loss does not flow through h_l).
    """
    gt = (
        np.nan_to_num(np.asarray(grad_task, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if grad_task is not None
        else None
    )
    gr = (
        np.nan_to_num(np.asarray(grad_reg, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if grad_reg is not None
        else None
    )
    if gt is None and gr is None:
        return {
            "task_grad_norm": 0.0,
            "reg_grad_norm": 0.0,
            "combined_grad_norm": 0.0,
            "grad_cosine": None,
            "reg_to_task_ratio": None,
            "log10_reg_to_task_ratio": None,
            "conflict_fraction": None,
            "cancel_ratio": None,
        }

    if gt is None:
        gt = np.zeros_like(gr)
    if gr is None:
        gr = np.zeros_like(gt)
    if gt.shape != gr.shape:
        raise ValueError(f"grad_task shape {gt.shape} != grad_reg shape {gr.shape}")

    gt_flat = gt.reshape(-1)
    gr_flat = gr.reshape(-1)
    norm_t = float(np.linalg.norm(gt_flat))
    norm_r = float(np.linalg.norm(gr_flat))
    norm_c = float(np.linalg.norm(gt_flat + gr_flat))

    if norm_t > eps and norm_r > eps:
        cos_val = float(np.clip(np.dot(gt_flat, gr_flat) / (norm_t * norm_r), -1.0, 1.0))
        cancel = float(min(1.0, max(0.0, 1.0 - norm_c / (norm_t + norm_r))))
    else:
        cos_val = None
        cancel = 0.0 if (norm_t > eps or norm_r > eps) else None

    if norm_t > eps:
        ratio = float(norm_r / norm_t)
        log10_ratio = float(math.log10(max(ratio, 1e-6))) if norm_r > 0.0 else None
    else:
        ratio = None
        log10_ratio = None

    # Per-sample directional conflict fraction (fraction of samples where cos(g_t, g_r) < -0.1)
    conflict_frac: float | None = None
    if gt.ndim >= 2 and gt.shape[0] >= 2 and norm_t > eps and norm_r > eps:
        b = gt.shape[0]
        gt_b = gt.reshape(b, -1)
        gr_b = gr.reshape(b, -1)
        nt_b = np.linalg.norm(gt_b, axis=1)
        nr_b = np.linalg.norm(gr_b, axis=1)
        valid = (nt_b > eps) & (nr_b > eps)
        if np.any(valid):
            dots = np.sum(gt_b[valid] * gr_b[valid], axis=1)
            cos_b = np.clip(dots / (nt_b[valid] * nr_b[valid]), -1.0, 1.0)
            conflict_frac = float(np.mean(cos_b < -0.1))

    return {
        "task_grad_norm": norm_t,
        "reg_grad_norm": norm_r,
        "combined_grad_norm": norm_c,
        "grad_cosine": cos_val,
        "reg_to_task_ratio": ratio,
        "log10_reg_to_task_ratio": log10_ratio,
        "conflict_fraction": conflict_frac,
        "cancel_ratio": cancel,
    }


def summarize_gradient_penetration(
    layer_names: Sequence[str],
    grad_stats: Mapping[str, Mapping[str, Any]] | None,
    ref_layer: str | None = None,
) -> dict[str, float | None]:
    """Summarize worst conflict cosine and regularizer backbone penetration across depth."""
    if not grad_stats or not layer_names:
        return {
            "min_grad_cosine": None,
            "mean_grad_cosine": None,
            "final_reg_task_ratio": None,
            "reg_penetration": None,
        }
    names = list(layer_names)
    ref = ref_layer or names[-1]
    cos_vals = [
        float(grad_stats[n]["grad_cosine"])
        for n in names
        if n in grad_stats and grad_stats[n].get("grad_cosine") is not None
    ]
    ref_ratio = (grad_stats.get(ref) or {}).get("reg_to_task_ratio")

    # Penetration = median(||∇L_reg|| in earlier shared backbone layers) / max(||∇L_reg|| at reg head)
    reg_active = [
        (n, float(grad_stats[n].get("reg_grad_norm") or 0.0))
        for n in names
        if n in grad_stats and float(grad_stats[n].get("reg_grad_norm") or 0.0) > 1e-9
    ]
    penetration: float | None = None
    if len(reg_active) >= 2:
        head_name, head_norm = reg_active[-1]
        head_idx = names.index(head_name)
        earlier = [
            rn
            for n, rn in reg_active[:-1]
            if names.index(n) < head_idx
            and float((grad_stats.get(n) or {}).get("task_grad_norm") or 0.0) > 1e-9
        ]
        if earlier and head_norm > 1e-9:
            penetration = float(np.median(earlier) / head_norm)

    return {
        "min_grad_cosine": float(min(cos_vals)) if cos_vals else None,
        "mean_grad_cosine": float(np.mean(cos_vals)) if cos_vals else None,
        "final_reg_task_ratio": float(ref_ratio) if ref_ratio is not None else None,
        "reg_penetration": penetration,
    }


@lru_cache(maxsize=128)
def gaussian_reference(
    n: int,
    dim: int,
    *,
    num_draws: int = 3,
    seed: int = 0,
) -> dict[str, float | None]:
    """Exact Monte Carlo isotropic Gaussian N(0, I_D) reference for the SAME (N, D) shape.

    Eliminates Marchenko-Pastur / finite-sample bias when interpreting effective_rank,
    off-diagonal correlation RMS, TwoNN intrinsic dimension, and SIGReg R_N.
    """
    n_i = int(n)
    d_i = int(dim)
    if n_i < 4 or d_i < 1:
        return {
            "n": n_i,
            "dim": d_i,
            "effective_rank": None,
            "effective_rank_ratio": None,
            "centered_energy_fraction": None,
            "anisotropy_raw": None,
            "offdiag_corr_rms": None,
            "sigreg_rn": None,
            "intrinsic_dim_twonn": None,
            "folding_ratio": None,
        }
    draws = max(1, int(num_draws))
    ers: list[float] = []
    ratios: list[float] = []
    cefs: list[float] = []
    anisos: list[float] = []
    corrs: list[float] = []
    rns: list[float] = []
    ids: list[float] = []
    folds: list[float] = []
    twonn_cap = min(n_i, 512)

    for k in range(draws):
        rng = np.random.default_rng(seed + 10007 * n_i + 101 * d_i + k)
        g = rng.normal(0.0, 1.0, size=(n_i, d_i))
        centered = g - g.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(centered, compute_uv=False)
        eigs = np.clip((sv * sv) / float(n_i), 0.0, None)
        esum = float(eigs.sum())
        max_r = max(1, min(n_i - 1, d_i))
        if esum > 1e-12:
            p = eigs / esum
            nz = p > 0.0
            er = float(math.exp(float(-(p[nz] * np.log(p[nz])).sum())))
            ers.append(er)
            ratios.append(min(1.0, er / float(max_r)))
        tot_e = float(np.mean(np.sum(g * g, axis=1)))
        cefs.append(float(esum / max(tot_e, 1e-12)))
        an = _exact_anisotropy(g)
        if an is not None:
            anisos.append(an)
        if d_i >= 2:
            std = np.sqrt(np.clip(np.mean(centered * centered, axis=0), 1e-12, None))
            z_std = centered / (std[None, :] * math.sqrt(float(n_i)))
            if n_i < d_i:
                gram = z_std @ z_std.T
                fsq = float(np.sum(gram * gram))
            else:
                corr = z_std.T @ z_std
                fsq = float(np.sum(corr * corr))
            corrs.append(float(math.sqrt(max(0.0, fsq - float(d_i)) / float(d_i * (d_i - 1)))))
        sr = sigreg_characteristic_stats(g, num_slices=min(64, max(32, d_i)))
        if sr["rn"] is not None:
            rns.append(float(sr["rn"]))
        if n_i >= 6:
            id_v = intrinsic_dim_twonn(g[:twonn_cap], max_samples=twonn_cap, seed=k)
            if id_v is not None:
                ids.append(id_v)
                if ers:
                    folds.append(ers[-1] / max(id_v, 0.5))

    return {
        "n": n_i,
        "dim": d_i,
        "effective_rank": float(np.mean(ers)) if ers else None,
        "effective_rank_ratio": float(np.mean(ratios)) if ratios else None,
        "centered_energy_fraction": float(np.mean(cefs)) if cefs else None,
        "anisotropy_raw": float(np.mean(anisos)) if anisos else None,
        "offdiag_corr_rms": float(np.mean(corrs)) if corrs else None,
        "sigreg_rn": float(np.mean(rns)) if rns else None,
        "intrinsic_dim_twonn": float(np.mean(ids)) if ids else None,
        "folding_ratio": float(np.mean(folds)) if folds else None,
    }


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 300,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float | int | None]:
    """Percentile bootstrap confidence interval for the mean of any 1D sample array."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"mean": None, "std": None, "ci_low": None, "ci_high": None, "n": 0}
    mean_v = float(arr.mean())
    std_v = float(arr.std(ddof=1)) if n >= 2 else 0.0
    if n < 2 or n_boot <= 0:
        return {"mean": mean_v, "std": std_v, "ci_low": mean_v, "ci_high": mean_v, "n": n}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    alpha = max(0.0, min(0.5, (1.0 - float(ci)) * 0.5))
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": mean_v,
        "std": std_v,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": n,
    }


def _bootstrap_r2_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_boot: int = 120,
    ci: float = 0.95,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Bootstrap CI for multi-output variance-weighted R^2 from out-of-fold predictions.

    With ``groups`` (episode codes) whole episodes are resampled (cluster bootstrap).
    """
    n = int(y_true.shape[0])
    if n < 4 or n_boot <= 0:
        return {"ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    err_sq = np.sum((y_true - y_pred) ** 2, axis=1)
    r2s = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = _bootstrap_indices(rng, n, groups)
        yb = y_true[idx]
        yc = yb - yb.mean(axis=0, keepdims=True)
        sst = float(np.sum(yc * yc))
        r2s[b] = 1.0 - float(err_sq[idx].sum()) / max(sst, 1e-12) if sst > 1e-12 else 0.0
    alpha = max(0.0, min(0.5, (1.0 - float(ci)) * 0.5))
    lo, hi = np.quantile(r2s, [alpha, 1.0 - alpha])
    return {"ci_low": float(lo), "ci_high": float(hi)}


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class recall over the classes present in y_true (chance = 1 / C)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    if classes.size == 0:
        return 0.0
    recalls = [float(np.mean(y_pred[y_true == c] == c)) for c in classes]
    return float(np.mean(recalls))


def _bootstrap_balanced_accuracy_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_boot: int = 120,
    ci: float = 0.95,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Percentile bootstrap CI for balanced accuracy (cluster bootstrap when groups are given)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = int(y_true.shape[0])
    if n < 4 or n_boot <= 0:
        return {"ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    vals = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = _bootstrap_indices(rng, n, groups)
        vals[b] = _balanced_accuracy(y_true[idx], y_pred[idx])
    alpha = max(0.0, min(0.5, (1.0 - float(ci)) * 0.5))
    lo, hi = np.quantile(vals, [alpha, 1.0 - alpha])
    return {"ci_low": float(lo), "ci_high": float(hi)}


def bootstrap_layer_geometry(
    X: np.ndarray,
    *,
    n_boot: int = 25,
    ci: float = 0.95,
    max_twonn_samples: int = 512,
    seed: int = 0,
    groups: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, dict[str, float | None]]:
    """Bootstrap 95% CIs for key layer geometry metrics (effective_rank, CEF, aniso, R_N, TwoNN ID).

    With ``groups`` (episode ids) whole episodes are resampled (cluster bootstrap). A resample
    with replacement duplicates ~37% of the rows; rank-like and distribution statistics are
    biased by duplicates, so the interval is the bootstrap spread shifted so that its median
    sits on the full-sample estimate (``bias`` = bootstrap median - estimate).
    """
    arr = _as_matrix(X)
    n = arr.shape[0]
    codes = _group_codes(groups, n) if groups is not None else None
    keys = ("effective_rank", "centered_energy_fraction", "anisotropy_raw", "sigreg_rn", "intrinsic_dim_twonn")
    if n < 8 or not _has_variance(arr):
        return {k: {"ci_low": None, "ci_high": None, "bias": None} for k in keys}

    point: dict[str, float | None] = {}
    centered_full = arr - arr.mean(axis=0, keepdims=True)
    sv_full = np.linalg.svd(centered_full, compute_uv=False)
    eig_full = np.clip((sv_full * sv_full) / float(n), 0.0, None)
    esum_full = float(eig_full.sum())
    point["effective_rank"] = _entropy_effective_rank(eig_full) if esum_full > 1e-12 else None
    tot_full = float(np.mean(np.sum(arr * arr, axis=1)))
    point["centered_energy_fraction"] = float(min(1.0, max(0.0, esum_full / max(tot_full, 1e-12))))
    point["anisotropy_raw"] = _exact_anisotropy(arr)
    point["sigreg_rn"] = sigreg_characteristic_stats(arr, num_slices=64, seed=seed)["rn"]
    point["intrinsic_dim_twonn"] = intrinsic_dim_twonn(
        arr, max_samples=max_twonn_samples, seed=seed, groups=codes,
    )

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for b in range(max(4, int(n_boot))):
        idx = _bootstrap_indices(rng, n, codes)
        xb = arr[idx]
        centered = xb - xb.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(centered, compute_uv=False)
        eigs = np.clip((sv * sv) / float(n), 0.0, None)
        esum = float(eigs.sum())
        if esum > 1e-12:
            p = eigs / esum
            nz = p > 0.0
            samples["effective_rank"].append(float(math.exp(float(-(p[nz] * np.log(p[nz])).sum()))))
        tot_e = float(np.mean(np.sum(xb * xb, axis=1)))
        samples["centered_energy_fraction"].append(float(min(1.0, max(0.0, esum / max(tot_e, 1e-12)))))
        an = _exact_anisotropy(xb)
        if an is not None:
            samples["anisotropy_raw"].append(an)
        sr = sigreg_characteristic_stats(xb, num_slices=64, seed=seed + b)
        if sr["rn"] is not None:
            samples["sigreg_rn"].append(float(sr["rn"]))
        if codes is not None:
            id_v = intrinsic_dim_twonn(
                xb, max_samples=max_twonn_samples, seed=seed + b, groups=codes[idx],
            )
        else:
            # For TwoNN bootstrap, subsample distinct rows (duplicates have r_1 = 0)
            uniq_idx = np.unique(idx)
            id_v = None
            if uniq_idx.size >= 8:
                sub = arr[uniq_idx[:max_twonn_samples]]
                id_v = intrinsic_dim_twonn(sub, max_samples=max_twonn_samples, seed=seed + b)
        if id_v is not None:
            samples["intrinsic_dim_twonn"].append(id_v)

    alpha = max(0.0, min(0.5, (1.0 - float(ci)) * 0.5))
    bounds = {
        "centered_energy_fraction": (0.0, 1.0),
        "anisotropy_raw": (-1.0, 1.0),
        "effective_rank": (1.0, float(min(n, arr.shape[1]))),
    }
    out: dict[str, dict[str, float | None]] = {}
    for k in keys:
        vals = np.asarray(samples[k], dtype=np.float64)
        est = point.get(k)
        if vals.size >= 3:
            lo, hi, med = np.quantile(vals, [alpha, 1.0 - alpha, 0.5])
            shift = float(med - est) if est is not None else 0.0
            lo_b, hi_b = bounds.get(k, (0.0, float("inf")))
            out[k] = {
                "ci_low": float(min(max(lo - shift, lo_b), hi_b)),
                "ci_high": float(min(max(hi - shift, lo_b), hi_b)),
                "bias": shift if est is not None else None,
            }
        else:
            out[k] = {"ci_low": None, "ci_high": None, "bias": None}
    return out
