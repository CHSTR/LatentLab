"""Token-level (spatial) probes and attention diagnostics, dataset-agnostic.

Everything here works on arrays only (NumPy), so it applies to any environment (PushT,
TwoRoom, Cube, ...) and any encoder that exposes tokens:

- ``infer_token_layout``: how many prefix tokens (CLS / registers) precede the patch grid and
  the grid shape, inferred from the token count or declared explicitly.
- ``reduce_tokens_pca``: compress [N, T, D] tokens to [N, T, k] with a PCA fitted on tokens.
- ``spatial_feature_sets``: readouts built from the same tokens: the pooled vector (CLS or
  mean), the mean patch token, and a coarse spatial grid of patch tokens (layout preserved).
- ``spatial_probe_layer``: grouped, nested-CV probes on each readout plus a paired episode
  bootstrap for ``grid - pooled``: is the variable present in the patches but not collected
  by the pooled readout?
- ``pixel_control_probe``: the same probe on (downsampled) pixels, as a positive control: if
  pixels cannot predict a target either, the target (not the encoder) is the first suspect.
- ``attention_head_stats``: per-head shape of attention (normalized entropy, mass on prefix
  tokens, mean attention distance, redundancy between heads).
- ``cls_attention_on_masks``: how much of the CLS/query attention falls on object masks,
  relative to the masks' area (1.0 = no preference).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from latentlab.metrics import (
    _group_codes,
    _infer_probe_task,
    paired_r2_difference,
    probe_layer,
)

# --------------------------------------------------------------------------- layout


def infer_token_layout(
    num_tokens: int,
    *,
    grid: Sequence[int] | None = None,
    num_prefix: int | None = None,
) -> dict[str, Any]:
    """Return {"num_prefix", "grid": [gh, gw] | None, "kind": "grid" | "sequence"}.

    With no declaration, tries: square grid (no prefix), 1 prefix (CLS), 1 + 4 (CLS +
    registers) and 1 + 1 (CLS + distillation token). If nothing fits, the layout is a plain
    sequence and spatial readouts fall back to contiguous chunks of tokens.
    """
    t = int(num_tokens)
    if grid is not None:
        gh, gw = int(grid[0]), int(grid[1])
        prefix = int(num_prefix) if num_prefix is not None else t - gh * gw
        if prefix < 0 or prefix + gh * gw != t:
            raise ValueError(f"token layout grid={grid} prefix={prefix} does not match T={t}")
        return {"num_prefix": prefix, "grid": [gh, gw], "kind": "grid", "declared": True}
    candidates = [int(num_prefix)] if num_prefix is not None else [0, 1, 5, 2]
    for prefix in candidates:
        n_patch = t - prefix
        if n_patch <= 0:
            continue
        side = int(round(math.sqrt(n_patch)))
        if side * side == n_patch and side >= 2:
            return {"num_prefix": prefix, "grid": [side, side], "kind": "grid", "declared": False}
    return {
        "num_prefix": int(num_prefix) if num_prefix is not None else 0,
        "grid": None,
        "kind": "sequence",
        "declared": False,
    }


def reduce_tokens_pca(
    tokens: np.ndarray,
    n_components: int = 16,
    *,
    max_fit_tokens: int = 60000,
    seed: int = 0,
) -> dict[str, Any]:
    """PCA over all tokens (rows = sample x position). Returns coefficients [N, T, k] (float16)."""
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"tokens must be [N, T, D], got {arr.shape}")
    n, t, d = arr.shape
    flat = arr.reshape(n * t, d)
    rng = np.random.default_rng(seed)
    fit = flat if flat.shape[0] <= max_fit_tokens else flat[rng.choice(flat.shape[0], max_fit_tokens, replace=False)]
    mean = fit.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd((fit - mean).astype(np.float64), full_matrices=False)
    k = int(max(1, min(n_components, vt.shape[0])))
    basis = vt[:k].T.astype(np.float32)
    coeffs = ((flat - mean) @ basis).reshape(n, t, k)
    var = s * s
    explained = float(var[:k].sum() / var.sum()) if var.sum() > 0 else 0.0
    return {"coeffs": coeffs.astype(np.float16), "explained_variance": explained, "k": k}


# --------------------------------------------------------------------------- readouts


def _pool_grid(patches: np.ndarray, grid: Sequence[int], cells: int) -> np.ndarray:
    """Average patch tokens [N, gh*gw, k] into a cells x cells grid -> [N, cells*cells*k]."""
    n, _, k = patches.shape
    gh, gw = int(grid[0]), int(grid[1])
    ch, cw = min(cells, gh), min(cells, gw)
    g = patches.reshape(n, gh, gw, k)
    rows = np.array_split(np.arange(gh), ch)
    cols = np.array_split(np.arange(gw), cw)
    out = np.empty((n, ch, cw, k), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            out[:, i, j, :] = g[:, r][:, :, c].mean(axis=(1, 2))
    return out.reshape(n, ch * cw * k)


def _pool_chunks(patches: np.ndarray, chunks: int) -> np.ndarray:
    n, t, k = patches.shape
    parts = np.array_split(np.arange(t), min(chunks, t))
    return np.concatenate([patches[:, p, :].mean(axis=1) for p in parts], axis=1)


def spatial_feature_sets(
    tokens_pca: np.ndarray,
    layout: Mapping[str, Any],
    *,
    pooled: np.ndarray | None = None,
    grid_cells: int = 4,
) -> dict[str, np.ndarray]:
    """Readouts from one layer's tokens.

    - ``pooled``: what the pipeline already uses (CLS, mean, ...), passed in by the caller;
      if missing, the first prefix token (CLS) or the mean of all tokens.
    - ``patch_mean``: mean over patch tokens (position-blind).
    - ``grid``: patch tokens averaged into ``grid_cells x grid_cells`` cells and concatenated
      (keeps where things are). Sequence layouts use contiguous chunks instead.
    """
    tok = np.asarray(tokens_pca, dtype=np.float32)
    prefix = int(layout.get("num_prefix") or 0)
    patches = tok[:, prefix:, :]
    out: dict[str, np.ndarray] = {}
    if pooled is not None:
        out["pooled"] = np.asarray(pooled, dtype=np.float32)
    elif prefix >= 1:
        out["pooled"] = tok[:, 0, :]
    else:
        out["pooled"] = tok.mean(axis=1)
    if patches.shape[1] >= 1:
        out["patch_mean"] = patches.mean(axis=1)
        if layout.get("kind") == "grid" and layout.get("grid"):
            out["grid"] = _pool_grid(patches, layout["grid"], grid_cells)
        else:
            out["grid"] = _pool_chunks(patches, grid_cells * grid_cells)
    return out


def _probe_with_errors(X: np.ndarray, targets: Any, groups: Any, task: str, n_boot: int) -> dict[str, Any]:
    return probe_layer(
        X, targets, task=task, groups=groups, n_boot=n_boot, include_sample_errors=(task == "regression")
    )


def _compact_probe(res: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "linear_score",
        "knn_score",
        "linear_ci",
        "knn_ci",
        "per_dim_linear_r2",
        "metric",
        "task",
        "grouped",
        "ill_posed",
        "chance_level",
    )
    return {k: res.get(k) for k in keys if k in res}


def spatial_probe_layer(
    tokens_pca: np.ndarray,
    targets: Sequence[Any],
    layout: Mapping[str, Any],
    *,
    pooled: np.ndarray | None = None,
    groups: Sequence[Any] | None = None,
    grid_cells: int = 4,
    n_boot: int = 300,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe the same target from the pooled readout, the mean patch and the spatial grid.

    ``grid_minus_pooled`` is a paired episode bootstrap of R^2(grid) - R^2(pooled) on the same
    rows (regression only): a significant positive value means the variable is linearly
    present in the patch tokens but the pooled readout does not carry it.
    """
    task = _infer_probe_task(targets)
    feats = spatial_feature_sets(tokens_pca, layout, pooled=pooled, grid_cells=grid_cells)
    raw: dict[str, dict[str, Any]] = {
        name: _probe_with_errors(X, targets, groups, task, n_boot) for name, X in feats.items()
    }
    out: dict[str, Any] = {
        "task": task,
        "layout": dict(layout),
        "grid_cells": int(grid_cells),
        "feature_dims": {name: int(X.shape[1]) for name, X in feats.items()},
        "readouts": {name: _compact_probe(r) for name, r in raw.items()},
        "grid_minus_pooled": None,
        "patch_mean_minus_pooled": None,
    }
    if task == "regression" and "pooled" in raw:
        base = raw["pooled"]
        for other, key in (("grid", "grid_minus_pooled"), ("patch_mean", "patch_mean_minus_pooled")):
            r = raw.get(other)
            if not r or "sample_sq_error_linear" not in r or "sample_sq_error_linear" not in base:
                continue
            out[key] = paired_r2_difference(
                r["sample_sq_error_linear"],
                base["sample_sq_error_linear"],
                r["target_ss_row"],
                groups=groups,
                n_boot=n_boot,
                seed=seed,
            )
    return out


def images_to_pixel_features(images: np.ndarray, *, size: int = 32) -> np.ndarray:
    """[N, H, W, 3] uint8/float -> [N, size*size*3] float features (box-downsampled, [0, 1])."""
    from PIL import Image

    arr = np.asarray(images)
    feats = []
    for img in arr:
        im = img
        if im.dtype != np.uint8:
            lo, hi = float(im.min()), float(im.max())
            im = np.uint8(np.clip((im - lo) / (hi - lo + 1e-8), 0, 1) * 255)
        pil = Image.fromarray(im[..., :3] if im.ndim == 3 else im).convert("RGB")
        pil = pil.resize((size, size), Image.Resampling.BOX)
        feats.append(np.asarray(pil, dtype=np.float32).reshape(-1) / 255.0)
    return np.stack(feats, axis=0)


def pixel_control_probe(
    pixel_features: np.ndarray,
    targets: Sequence[Any],
    *,
    groups: Sequence[Any] | None = None,
    n_components: int = 64,
    n_boot: int = 300,
) -> dict[str, Any]:
    """Positive control: probe the target from PCA-reduced pixels (grouped, nested CV).

    A target that neither pixels (linear and kNN) nor any representation can predict is either
    not observable in a single frame (e.g. velocity) or wrongly constructed. Pixels are a weak
    linear control for rotation-like variables, so read kNN and linear together.
    """
    X = np.asarray(pixel_features, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    k = int(max(2, min(n_components, X.shape[0] - 1, X.shape[1])))
    u, s, _ = np.linalg.svd(Xc, full_matrices=False)
    Z = u[:, :k] * s[:k]
    res = probe_layer(Z, targets, groups=groups, n_boot=n_boot)
    out = _compact_probe(res)
    out["n_components"] = k
    out["note"] = "PCA de píxeles (miniaturas); control positivo débil para rotaciones"
    return out


# --------------------------------------------------------------------------- attention


def _patch_coords(layout: Mapping[str, Any]) -> np.ndarray | None:
    if layout.get("kind") != "grid" or not layout.get("grid"):
        return None
    gh, gw = int(layout["grid"][0]), int(layout["grid"][1])
    yy, xx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    return np.stack([yy.reshape(-1), xx.reshape(-1)], axis=1).astype(np.float64)


def attention_head_stats(
    attn: np.ndarray,
    layout: Mapping[str, Any],
    *,
    max_samples: int = 128,
) -> dict[str, Any]:
    """Shape of full attention maps [N, H, T, T] (rows = queries, sum to 1) per head.

    - ``entropy_norm``: mean over queries of H(row) / log(T) (1 = uniform mixing, 0 = one key).
    - ``query0_entropy_norm``: same for the first query (the CLS row when there is a prefix).
    - ``prefix_mass``: attention from patch queries to prefix tokens (sinks / registers).
    - ``mean_distance``: attention-weighted distance (in patches) between a patch query and the
      patch keys, renormalized over patch keys; ``distance_norm`` divides by the grid diagonal.
    - ``redundancy``: mean pairwise cosine similarity between heads' average attention maps.

    Uses an evenly spaced subset of samples (``max_samples``), not the first ones.
    """
    a = np.asarray(attn, dtype=np.float32)
    if a.ndim != 4 or a.shape[2] != a.shape[3]:
        raise ValueError(f"attention must be [N, H, T, T], got {a.shape}")
    n, h, t, _ = a.shape
    if n > max_samples:
        a = a[np.unique(np.linspace(0, n - 1, max_samples).astype(int))]
    prefix = int(layout.get("num_prefix") or 0)
    eps = 1e-12
    p = np.clip(a, eps, 1.0)
    ent = -(p * np.log(p)).sum(axis=-1) / math.log(t)  # [n, h, t]
    out: dict[str, Any] = {
        "num_heads": int(h),
        "num_tokens": int(t),
        "entropy_norm": ent.mean(axis=(0, 2)).tolist(),
        "query0_entropy_norm": ent[:, :, 0].mean(axis=0).tolist(),
        "prefix_mass": None,
        "mean_distance": None,
        "distance_norm": None,
    }
    if prefix > 0 and t > prefix:
        out["prefix_mass"] = a[:, :, prefix:, :prefix].sum(axis=-1).mean(axis=(0, 2)).tolist()
    coords = _patch_coords(layout)
    if coords is not None and coords.shape[0] == t - prefix:
        dist = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))  # [P, P]
        pp = a[:, :, prefix:, prefix:]
        pp = pp / np.clip(pp.sum(axis=-1, keepdims=True), eps, None)
        md = (pp * dist[None, None]).sum(axis=-1).mean(axis=(0, 2))
        gh, gw = layout["grid"]
        out["mean_distance"] = md.tolist()
        out["distance_norm"] = (md / math.hypot(gh - 1, gw - 1)).tolist() if max(gh, gw) > 1 else None
    maps = a.mean(axis=0).reshape(h, -1)
    norms = np.linalg.norm(maps, axis=1, keepdims=True)
    unit = maps / np.clip(norms, eps, None)
    sim = unit @ unit.T
    out["redundancy"] = float((sim.sum() - h) / (h * (h - 1))) if h > 1 else None
    return out


def query0_attention(attn: np.ndarray) -> np.ndarray:
    """First-query attention rows [N, H, T] from full maps [N, H, T, T]."""
    a = np.asarray(attn)
    return a[:, :, 0, :] if a.ndim == 4 else a


def masks_to_grid(mask: np.ndarray, grid: Sequence[int]) -> np.ndarray:
    """Pixel masks [N, Hm, Wm] (bool / [0, 1]) -> per-patch area fractions [N, gh, gw]."""
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 2:
        m = m[None]
    n, hm, wm = m.shape
    gh, gw = int(grid[0]), int(grid[1])
    if (hm, wm) == (gh, gw):
        return m
    rows = np.array_split(np.arange(hm), gh)
    cols = np.array_split(np.arange(wm), gw)
    out = np.empty((n, gh, gw), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            out[:, i, j] = m[:, r][:, :, c].mean(axis=(1, 2))
    return out


def cls_attention_on_masks(
    cls_attn: np.ndarray,
    masks: Mapping[str, np.ndarray],
    layout: Mapping[str, Any],
    *,
    groups: Sequence[Any] | None = None,
    n_boot: int = 300,
    seed: int = 0,
) -> dict[str, Any]:
    """Attention of the first query (CLS) on each object mask, relative to the mask area.

    For each head: attention is renormalized over patch keys; ``mass`` = attention landing on
    the object (patches weighted by their covered fraction), ``area`` = fraction of the grid the
    object covers, ``enrichment`` = mean mass / mean area over samples where the object is
    visible (1 = no preference, >1 = the CLS looks at the object). CIs resample episodes.
    ``prefix_mass`` reports how much of the raw CLS attention goes to prefix tokens instead.
    """
    a = np.asarray(cls_attn, dtype=np.float64)
    if a.ndim != 3:
        raise ValueError(f"cls_attn must be [N, H, T], got {a.shape}")
    n, h, t = a.shape
    prefix = int(layout.get("num_prefix") or 0)
    grid = layout.get("grid")
    if layout.get("kind") != "grid" or not grid or prefix + int(grid[0]) * int(grid[1]) != t:
        return {"available": False, "reason": "layout_not_grid"}
    patch = a[:, :, prefix:]
    patch_mass_raw = patch.sum(axis=-1)  # [n, h]
    patch = patch / np.clip(patch.sum(axis=-1, keepdims=True), 1e-12, None)
    codes = _group_codes(groups, n)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {
        "available": True,
        "num_heads": int(h),
        "prefix_mass": (1.0 - patch_mass_raw).mean(axis=0).tolist() if prefix > 0 else None,
        "objects": {},
    }
    for name, m in masks.items():
        mg = masks_to_grid(m, grid).reshape(n, -1)  # [n, P]
        area = mg.mean(axis=1)  # [n]
        vis = area > 1e-6
        if vis.sum() < 4:
            out["objects"][name] = {"visible_samples": int(vis.sum())}
            continue
        mass = (patch * mg[:, None, :]).sum(axis=-1)  # [n, h]
        idx_vis = np.flatnonzero(vis)
        enr = mass[idx_vis].mean(axis=0) / area[idx_vis].mean()
        boots = []
        for _ in range(max(0, int(n_boot))):
            if codes is not None:
                g_vis = codes[idx_vis]
                ug = np.unique(g_vis)
                pick = rng.choice(ug, size=ug.size, replace=True)
                sel = np.concatenate([idx_vis[g_vis == g] for g in pick])
            else:
                sel = rng.choice(idx_vis, size=idx_vis.size, replace=True)
            boots.append(mass[sel].mean(axis=0) / max(area[sel].mean(), 1e-12))
        boots_arr = np.asarray(boots) if boots else np.empty((0, h))
        lo = np.quantile(boots_arr, 0.025, axis=0).tolist() if boots_arr.size else [None] * h
        hi = np.quantile(boots_arr, 0.975, axis=0).tolist() if boots_arr.size else [None] * h
        best = int(np.argmax(enr))
        out["objects"][name] = {
            "visible_samples": int(vis.sum()),
            "area_mean": float(area[idx_vis].mean()),
            "mass_mean": mass[idx_vis].mean(axis=0).tolist(),
            "enrichment": enr.tolist(),
            "enrichment_ci_low": lo,
            "enrichment_ci_high": hi,
            "best_head": best,
            "best_enrichment": float(enr[best]),
            "mean_enrichment": float(mass[idx_vis].mean() / area[idx_vis].mean()),
        }
    return out


def aggregate_head_stats(chunks: Sequence[tuple[int, Mapping[str, Any]]]) -> dict[str, Any]:
    """Weighted mean of per-batch ``attention_head_stats`` outputs (weights = batch sizes)."""
    if not chunks:
        return {}
    base = dict(chunks[0][1])
    total = float(sum(w for w, _ in chunks))
    for key in ("entropy_norm", "query0_entropy_norm", "prefix_mass", "mean_distance", "distance_norm"):
        vals = [(w, np.asarray(d[key], dtype=np.float64)) for w, d in chunks if d.get(key) is not None]
        if vals:
            base[key] = (sum(w * v for w, v in vals) / max(sum(w for w, _ in vals), 1.0)).tolist()
    reds = [(w, d["redundancy"]) for w, d in chunks if d.get("redundancy") is not None]
    if reds:
        base["redundancy"] = float(sum(w * v for w, v in reds) / max(sum(w for w, _ in reds), 1.0))
    base["samples"] = int(total)
    return base
