from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import balanced_accuracy_score, pairwise_distances
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


def _has_variance(arr: np.ndarray, eps: float = 1e-12) -> bool:
    """Return True if [N, D] matrix has strictly non-zero variance across samples."""
    if arr.shape[0] < 2:
        return False
    centered = arr - arr.mean(axis=0, keepdims=True)
    return float(np.mean(np.sum(centered * centered, axis=1))) > eps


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


def layer_geometry(
    X: np.ndarray,
    *,
    snr: float = 9.0,
    eps: float = 1e-8,
    max_spectrum_bins: int = 256,
    include_gaussian_ref: bool = True,
) -> dict[str, Any]:
    """Compute dimension-invariant geometry, spectrum, anisotropy, Gaussian null ref, and health warnings."""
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
    zero_variance = bool(n < 2 or trace <= eps)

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

    median_std = float(np.median(std_per_dim))
    dead_thresh = max(median_std * 1e-4, 1e-6)
    dead_dim_fraction = 1.0 if zero_variance else float(np.mean(std_per_dim < dead_thresh))

    # Fast economy SVD: O(min(N, D)^2 * max(N, D)), avoids D x D allocation when N << D
    if not zero_variance:
        singular_values = np.linalg.svd(centered, compute_uv=False)
        eigenvalues = (singular_values * singular_values) / float(n)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
    else:
        eigenvalues = np.zeros(min(n, dim), dtype=np.float64)

    eig_sum = float(eigenvalues.sum())
    if zero_variance or eig_sum <= eps:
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
        id_twonn = None
        folding_ratio = None
    else:
        sigreg = sigreg_characteristic_stats(arr)
        id_twonn = intrinsic_dim_twonn(arr)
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
        "sigreg_floor": sigreg["finite_n_floor"],
        "sigreg_cf_mae": sigreg["cf_mae"],
        "sigreg_cf": sigreg["curve"],
        "intrinsic_dim_twonn": id_twonn,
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
) -> dict[str, Any]:
    """Fast SVD-based K-fold cross-validated multi-output Ridge regression.

    Returns out-of-fold variance-weighted R^2, best relative alpha, and
    per-sample normalized out-of-fold reconstruction error.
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
            "per_sample_error": [0.0] * n,
        }

    y_mean_all = y_arr.mean(axis=0, keepdims=True)
    y_centered_all = y_arr - y_mean_all
    sst = float(np.sum(y_centered_all * y_centered_all))
    if sst <= eps:
        return {
            "r2": 0.0,
            "best_alpha": None,
            "per_sample_error": [0.0] * n,
        }

    n_splits = max(2, min(int(folds), n))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    alpha_list = [float(a) for a in alphas]
    oof_preds = [np.zeros_like(y_arr, dtype=np.float64) for _ in alpha_list]

    for tr_idx, va_idx in splitter.split(x_arr):
        x_tr = x_arr[tr_idx]
        y_tr = y_arr[tr_idx]
        x_va = x_arr[va_idx]
        xm = x_tr.mean(axis=0, keepdims=True)
        ym = y_tr.mean(axis=0, keepdims=True)
        x_tr_c = x_tr - xm
        y_tr_c = y_tr - ym
        x_va_c = x_va - xm

        U, s, Vt = np.linalg.svd(x_tr_c, full_matrices=False)
        if s.size == 0 or s[0] <= eps:
            for idx_a in range(len(alpha_list)):
                oof_preds[idx_a][va_idx] = ym
            continue

        # Scale penalty relative to top singular value squared so alpha is scale-invariant
        s2 = s * s
        scale = float(s2[0])
        ut_y = U.T @ y_tr_c  # [r, dy]
        x_va_v = x_va_c @ Vt.T  # [n_va, r]
        for idx_a, alpha in enumerate(alpha_list):
            filt = s / (s2 + alpha * scale)
            oof_preds[idx_a][va_idx] = (x_va_v * filt[None, :]) @ ut_y + ym

    best_r2 = -float("inf")
    best_idx = 0
    for idx_a, pred in enumerate(oof_preds):
        residual = y_arr - pred
        sse = float(np.sum(residual * residual))
        r2 = 1.0 - sse / sst
        if r2 > best_r2:
            best_r2 = r2
            best_idx = idx_a

    best_pred = oof_preds[best_idx]
    sample_err_sq = np.sum((y_arr - best_pred) ** 2, axis=1)
    rms_target_var = math.sqrt(sst / float(n))
    per_sample_error = np.sqrt(np.clip(sample_err_sq, 0.0, None)) / max(rms_target_var, eps)

    return {
        "r2": float(best_r2),
        "best_alpha": float(alpha_list[best_idx]),
        "per_sample_error": [float(v) for v in per_sample_error],
    }


def directional_analysis(
    X_layer: np.ndarray,
    X_ref: np.ndarray,
    *,
    folds: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Asymmetric linear predictability between an internal layer and a reference (e.g. Z).

    - r2_layer_to_ref: how much of Z is linearly predictable from L.
    - r2_ref_to_layer: how much of L can be linearly reconstructed from Z.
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

    fwd = _cv_ridge_predict(x_arr, y_arr, folds=folds, seed=seed)
    rev = _cv_ridge_predict(y_arr, x_arr, folds=folds, seed=seed)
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
) -> dict[str, Any]:
    """Compare local neighborhoods between L and reference Z.

    Returns global kNN overlap, per-sample distortion (1 - overlap_i),
    Venna-Kaski Trustworthiness (detects false neighbors / collisions in Z),
    and Continuity (detects true neighbors from L torn apart in Z).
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
            "knn_overlap": None,
            "trustworthiness": None,
            "continuity": None,
            "zero_variance": not has_var,
            "per_sample_distortion": [0.0] * n,
        }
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
        "knn_overlap": float(overlaps.mean()),
        "trustworthiness": trustworthiness,
        "continuity": continuity,
        "per_sample_distortion": [float(1.0 - v) for v in overlaps],
    }


def knn_neighbors(
    X: np.ndarray, row_index: int, *, k: int = 10, metric: str = "cosine"
) -> list[dict[str, Any]]:
    arr = _as_matrix(X)
    n = arr.shape[0]
    if row_index < 0 or row_index >= n:
        raise ValueError(f"row_index {row_index} out of range [0, {n})")
    if n < 2:
        return []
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


def probe_layer(
    X: np.ndarray,
    targets: Sequence[Any] | np.ndarray,
    *,
    task: str = "auto",
    folds: int = 5,
    seed: int = 0,
    n_boot: int = 120,
) -> dict[str, Any]:
    """Cross-validated linear & kNN probe (supports 1D or multi-output [N, K] regression + bootstrap CI).

    Reports `knn_minus_linear` and `folded_information`: when kNN substantially beats linear Ridge
    on the same layer, information is present in the latent space but non-linearly folded.
    """
    arr = _as_matrix(X)
    n = arr.shape[0]
    if len(targets) != n:
        raise ValueError(f"targets length {len(targets)} != X rows {n}")
    if n < 6:
        return {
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
        if not np.isfinite(y).all():
            return {
                "task": "regression",
                "linear_score": None,
                "knn_score": None,
                "knn_minus_linear": None,
                "folded_information": False,
                "metric": "r2",
            }
        y_c = y - y.mean(axis=0, keepdims=True)
        sst = float(np.sum(y_c * y_c))
        if sst <= 1e-12:
            return {
                "task": "regression",
                "linear_score": 0.0,
                "knn_score": 0.0,
                "knn_minus_linear": 0.0,
                "folded_information": False,
                "metric": "r2",
            }

        # Standardize X globally only inside each fold for kNN; Ridge uses SVD-exact CV
        n_splits = max(2, min(int(folds), n))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(arr))

        alphas = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
        oof_lin = [np.zeros_like(y, dtype=np.float64) for _ in alphas]
        oof_knn = np.zeros_like(y, dtype=np.float64)
        min_train = min(len(tr) for tr, _ in splits)
        k_nn = max(1, min(15, max(5, min_train // 20), min_train - 1))

        for tr_idx, va_idx in splits:
            x_tr, x_va = arr[tr_idx], arr[va_idx]
            y_tr = y[tr_idx]
            xm = x_tr.mean(axis=0, keepdims=True)
            ym = y_tr.mean(axis=0, keepdims=True)
            x_tr_c = x_tr - xm
            y_tr_c = y_tr - ym
            x_va_c = x_va - xm

            U, s, Vt = np.linalg.svd(x_tr_c, full_matrices=False)
            if s.size > 0 and s[0] > 1e-12:
                s2 = s * s
                scale = float(s2[0])
                ut_y = U.T @ y_tr_c
                x_va_v = x_va_c @ Vt.T
                for idx_a, alpha in enumerate(alphas):
                    filt = s / (s2 + alpha * scale)
                    oof_lin[idx_a][va_idx] = (x_va_v * filt[None, :]) @ ut_y + ym
            else:
                for idx_a in range(len(alphas)):
                    oof_lin[idx_a][va_idx] = ym

            # Distance-weighted kNN regressor on centered features (captures non-linearly folded manifolds)
            knn = KNeighborsRegressor(n_neighbors=max(1, k_nn), weights="distance", metric="euclidean")
            knn.fit(x_tr_c, y_tr)
            oof_knn[va_idx] = knn.predict(x_va_c)

        best_lin_idx = 0
        best_lin_r2 = -float("inf")
        for idx_a, pred in enumerate(oof_lin):
            r2_a = 1.0 - float(np.sum((y - pred) ** 2)) / sst
            if r2_a > best_lin_r2:
                best_lin_r2 = r2_a
                best_lin_idx = idx_a
        best_pred = oof_lin[best_lin_idx]
        knn_r2 = 1.0 - float(np.sum((y - oof_knn) ** 2)) / sst
        gap = float(knn_r2 - best_lin_r2)

        # Bootstrap 95% CIs on out-of-fold R^2 by resampling sample indices
        lin_ci = _bootstrap_r2_ci(y, best_pred, n_boot=n_boot, seed=seed)
        knn_ci = _bootstrap_r2_ci(y, oof_knn, n_boot=n_boot, seed=seed + 1)
        return {
            "task": "regression",
            "target_dim": int(y.shape[1]),
            "linear_score": float(best_lin_r2),
            "knn_score": float(knn_r2),
            "knn_minus_linear": gap,
            "folded_information": bool(knn_r2 >= 0.35 and gap >= 0.10),
            "linear_ci": lin_ci,
            "knn_ci": knn_ci,
            "metric": "r2",
        }

    # Classification probe: multi-class one-hot CV Ridge + cosine kNN
    raw = np.asarray(targets)
    classes, y_int = np.unique(raw, return_inverse=True)
    if classes.size < 2:
        return {
            "task": "classification",
            "linear_score": None,
            "knn_score": None,
            "metric": "balanced_accuracy",
            "num_classes": int(classes.size),
        }
    counts = np.bincount(y_int)
    min_count = int(counts.min())
    n_splits = max(2, min(int(folds), min_count))
    if min_count < 2:
        splitter = KFold(n_splits=max(2, min(int(folds), n)), shuffle=True, random_state=seed)
        split_iter = list(splitter.split(arr))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = list(splitter.split(arr, y_int))

    # One-hot Ridge classification (fast, SVD-exact, works smoothly for N << D)
    one_hot = np.eye(classes.size, dtype=np.float64)[y_int]
    alphas = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    oof_scores = [np.zeros((n, classes.size), dtype=np.float64) for _ in alphas]
    oof_knn = np.zeros(n, dtype=np.int64)
    k_nn = max(1, min(5, n - max(len(va) for _, va in split_iter) - 1))

    for tr_idx, va_idx in split_iter:
        x_tr, x_va = arr[tr_idx], arr[va_idx]
        xm = x_tr.mean(axis=0, keepdims=True)
        ym = one_hot[tr_idx].mean(axis=0, keepdims=True)
        x_tr_c = x_tr - xm
        y_tr_c = one_hot[tr_idx] - ym
        x_va_c = x_va - xm

        U, s, Vt = np.linalg.svd(x_tr_c, full_matrices=False)
        if s.size > 0 and s[0] > 1e-12:
            s2 = s * s
            scale = float(s2[0])
            ut_y = U.T @ y_tr_c
            x_va_v = x_va_c @ Vt.T
            for idx_a, alpha in enumerate(alphas):
                filt = s / (s2 + alpha * scale)
                oof_scores[idx_a][va_idx] = (x_va_v * filt[None, :]) @ ut_y + ym
        else:
            for idx_a in range(len(alphas)):
                oof_scores[idx_a][va_idx] = ym

        knn = KNeighborsClassifier(n_neighbors=max(1, k_nn), metric="cosine")
        knn.fit(x_tr, y_int[tr_idx])
        oof_knn[va_idx] = knn.predict(x_va)

    best_lin = max(
        float(balanced_accuracy_score(y_int, np.argmax(pred, axis=1)))
        for pred in oof_scores
    )
    knn_acc = float(balanced_accuracy_score(y_int, oof_knn))
    gap = float(knn_acc - best_lin)
    return {
        "task": "classification",
        "linear_score": best_lin,
        "knn_score": knn_acc,
        "knn_minus_linear": gap,
        "folded_information": bool(knn_acc >= 0.45 and gap >= 0.10),
        "metric": "balanced_accuracy",
        "num_classes": int(classes.size),
    }


def probe_by_depth(
    layer_names: Sequence[str],
    matrices: Mapping[str, np.ndarray],
    targets: Sequence[Any] | np.ndarray,
    *,
    task: str = "auto",
    folds: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    names = list(layer_names)
    resolved = _infer_probe_task(targets) if task == "auto" else task
    per_layer = {
        name: probe_layer(matrices[name], targets, task=resolved, folds=folds, seed=seed)
        for name in names
    }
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
    }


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
        if tok_cos is not None and tok_cos >= 0.85:
            findings.append(
                {
                    "kind": "oversmoothing",
                    "severity": "warn",
                    "layers": [name],
                    "title": f"Token over-smoothing (cos={tok_cos:.2f}) in '{name}'",
                    "detail": "Spatial/sequence tokens within each sample are collapsing toward the same direction.",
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
) -> dict[str, Any]:
    """Compare Baseline/Original run (A) vs Regularized/Modified run (B) on aligned samples.

    Answers:
    - Did the regularizer propagate into internal encoder blocks, or only cosmetically whiten Z?
    - How did effective rank, anisotropy, off-diagonal correlation, and Gaussianity (kurtosis) shift?
    - Does B preserve A's representations (R^2(B->A), cross-CKA, kNN overlap) or overwrite them?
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

    matched: list[dict[str, Any]] = []
    for name_a, name_b, label in pairs:
        xa = acts_a[name_a]
        xb = acts_b[name_b]
        dire = directional_analysis(xa, xb)
        nb = neighborhood_preservation(xa, xb, k=k)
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

    return {
        "layers_a": la,
        "layers_b": lb,
        "cross_cka_matrix": cross_cka,
        "matched": matched,
        "verdicts": verdicts,
    }


# ==================== CHEN (2026) arXiv:2612.26987 DIAGNOSTICS ====================

def sigreg_characteristic_stats(
    X: np.ndarray,
    *,
    num_slices: int = 48,
    seed: int = 0,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Exact empirical SIGReg characteristic-function discrepancy on the LeJEPA grid (Eq. 4).

    Grid from Balestriero & LeCun / Chen (2026) Sec. 2.2:
      t_j = 5j / 8 for -8 <= j <= 8, p_j = exp(-t_j^2 / 2),
      w_j = (5/8) * p_j with endpoint weights halved.
    Evaluated on globally RMS-scaled centered X along deterministic random unit directions
    so anisotropy and off-diagonal correlations are penalized (not hidden by per-dim whitening).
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
            res = probe_layer(arr, targets, task=resolved, folds=folds, seed=seed)
            metric_name = res.get("metric") or metric_name
            scores.append(res["linear_score"])
        else:
            reps: list[float] = []
            for rep in range(max(1, int(repeats))):
                rng = np.random.default_rng(seed + 1009 * idx_s + 37 * rep)
                noisy = arr + (sigma * noise_unit) * rng.normal(size=arr.shape)
                res = probe_layer(noisy, targets, task=resolved, folds=folds, seed=seed)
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


def factor_variance_decomposition(
    X: np.ndarray,
    factor_a: Sequence[Any],
    factor_b: Sequence[Any] | None = None,
    *,
    folds: int = 5,
    seed: int = 0,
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

    des_a = _encode_factor_design(factor_a)
    r2_a_raw = _cv_ridge_predict(des_a, arr, folds=folds, seed=seed)["r2"]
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
        }

    des_b = _encode_factor_design(factor_b)
    r2_b_raw = _cv_ridge_predict(des_b, arr, folds=folds, seed=seed)["r2"]
    var_b = float(min(1.0, max(0.0, r2_b_raw))) if r2_b_raw is not None else None

    des_ab = np.hstack([des_a, des_b])
    r2_ab_raw = _cv_ridge_predict(des_ab, arr, folds=folds, seed=seed)["r2"]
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
    }


def factor_decomposition_by_depth(
    layer_names: Sequence[str],
    matrices: Mapping[str, np.ndarray],
    factor_a: Sequence[Any],
    factor_b: Sequence[Any] | None = None,
    *,
    folds: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    names = list(layer_names)
    per_layer = {
        name: factor_variance_decomposition(
            matrices[name], factor_a, factor_b, folds=folds, seed=seed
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
) -> float | None:
    """Estimate non-linear local intrinsic dimension via TwoNN (Facco et al., 2017).

    Uses the ratio mu_i = r_{2,i} / r_{1,i} of the 2nd to 1st nearest distinct Euclidean
    neighbor distances. Under a locally uniform d-dimensional manifold,
    -log(1 - F(mu)) = d * log(mu). Trimming the top 10% extreme ratios prevents outliers
    from skewing the through-origin regression slope.
    """
    arr = _as_matrix(X)
    n, _ = arr.shape
    if n < 6:
        return None
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        arr = arr[idx]
        n = max_samples

    dists = pairwise_distances(arr, metric="euclidean")
    np.fill_diagonal(dists, np.inf)
    # Sort each row to locate first two strictly positive distinct neighbors
    part = np.sort(dists, axis=1)
    ratios: list[float] = []
    for i in range(n):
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
) -> dict[str, float | None]:
    """Bootstrap CI for multi-output variance-weighted R^2 from out-of-fold predictions."""
    n = int(y_true.shape[0])
    if n < 4 or n_boot <= 0:
        return {"ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    err_sq = np.sum((y_true - y_pred) ** 2, axis=1)
    r2s = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        yc = yb - yb.mean(axis=0, keepdims=True)
        sst = float(np.sum(yc * yc))
        r2s[b] = 1.0 - float(err_sq[idx].sum()) / max(sst, 1e-12) if sst > 1e-12 else 0.0
    alpha = max(0.0, min(0.5, (1.0 - float(ci)) * 0.5))
    lo, hi = np.quantile(r2s, [alpha, 1.0 - alpha])
    return {"ci_low": float(lo), "ci_high": float(hi)}


def bootstrap_layer_geometry(
    X: np.ndarray,
    *,
    n_boot: int = 25,
    ci: float = 0.95,
    max_twonn_samples: int = 512,
    seed: int = 0,
) -> dict[str, dict[str, float | None]]:
    """Bootstrap 95% CIs for key layer geometry metrics (effective_rank, CEF, aniso, R_N, TwoNN ID)."""
    arr = _as_matrix(X)
    n = arr.shape[0]
    keys = ("effective_rank", "centered_energy_fraction", "anisotropy_raw", "sigreg_rn", "intrinsic_dim_twonn")
    if n < 8 or not _has_variance(arr):
        return {k: {"ci_low": None, "ci_high": None} for k in keys}

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for b in range(max(4, int(n_boot))):
        idx = rng.integers(0, n, size=n)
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
        # For TwoNN bootstrap, subsample distinct rows (duplicates have r_1 = 0)
        uniq_idx = np.unique(idx)
        if uniq_idx.size >= 8:
            sub = arr[uniq_idx[:max_twonn_samples]]
            id_v = intrinsic_dim_twonn(sub, max_samples=max_twonn_samples, seed=seed + b)
            if id_v is not None:
                samples["intrinsic_dim_twonn"].append(id_v)

    alpha = max(0.0, min(0.5, (1.0 - float(ci)) * 0.5))
    out: dict[str, dict[str, float | None]] = {}
    for k in keys:
        vals = samples[k]
        if len(vals) >= 3:
            lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [alpha, 1.0 - alpha])
            out[k] = {"ci_low": float(lo), "ci_high": float(hi)}
        else:
            out[k] = {"ci_low": None, "ci_high": None}
    return out
