from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
from sklearn.decomposition import PCA

Method = str | Callable[[np.ndarray], np.ndarray]


def align_procrustes(coords: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Orthogonally align coords [N, d] to reference [N, d] (rotation/reflection + scale).

    Centers both clouds, finds orthogonal R minimizing ||coords_c @ R - ref_c||_F,
    and rescales to match reference RMS spread so scrubbing layers feels continuous.
    """
    src = np.asarray(coords, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if src.shape != ref.shape or src.ndim != 2:
        raise ValueError(
            f"Procrustes requires matching 2D shapes, got {src.shape} and {ref.shape}"
        )
    if src.shape[0] < 2:
        return np.asarray(src, dtype=np.float32)

    src_c = src - src.mean(axis=0, keepdims=True)
    ref_c = ref - ref.mean(axis=0, keepdims=True)
    src_norm = float(np.linalg.norm(src_c))
    ref_norm = float(np.linalg.norm(ref_c))
    if src_norm < 1e-12 or ref_norm < 1e-12:
        return np.asarray(src_c, dtype=np.float32)

    u, _, vt = np.linalg.svd(src_c.T @ ref_c, full_matrices=False)
    rotation = u @ vt
    aligned = (src_c @ rotation) * (ref_norm / src_norm)
    return np.ascontiguousarray(aligned, dtype=np.float32)


class Projector:
    """Deterministic 2D/3D projector (PCA, t-SNE, UMAP, or custom callable)."""

    def __init__(
        self,
        method: Method = "pca",
        dims: int = 2,
        standardize: bool = False,
        seed: int = 0,
    ) -> None:
        if dims not in (2, 3):
            raise ValueError(f"dims must be 2 or 3, got {dims}")
        if not callable(method) and method not in {"pca", "tsne", "umap"}:
            raise ValueError(f"Unknown projection method: {method!r}")
        self.method = method
        self.dims = int(dims)
        self.standardize = bool(standardize)
        self.seed = int(seed)
        self._ratios = [0.0] * self.dims

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"X must be a non-empty 2D array, got {arr.shape}")
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        n, d = arr.shape
        self._ratios = [0.0] * self.dims
        if n < 2:
            return np.zeros((n, self.dims), dtype=np.float32)

        # Zero-variance guard: constant layers (e.g. pre-data CLS token) cause PCA divide-by-zero
        # and Cython Barnes-Hut TSNE segfaults if passed directly to sklearn.
        centered = arr - arr.mean(axis=0, keepdims=True)
        if float(np.max(np.abs(centered))) < 1e-10:
            return np.zeros((n, self.dims), dtype=np.float32)

        if self.standardize:
            std = centered.std(axis=0, keepdims=True)
            std = np.where(std < 1e-12, 1.0, std)
            scaled = centered / std
        else:
            scaled = arr

        if callable(self.method):
            out = np.asarray(self.method(scaled), dtype=np.float32)
            return self._pad(out)

        if self.method == "pca":
            eff = min(self.dims, n, d)
            solver = "full" if n * d <= 2_000_000 else "randomized"
            pca = PCA(n_components=eff, svd_solver=solver, random_state=self.seed)
            coords = pca.fit_transform(scaled)
            ratios = np.nan_to_num(
                np.asarray(pca.explained_variance_ratio_, dtype=np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            padded = list(ratios) + [0.0] * (self.dims - len(ratios))
            self._ratios = [float(v) for v in padded[: self.dims]]
            return self._pad(coords)

        if self.method == "tsne":
            from sklearn.manifold import TSNE

            perplexity = max(1.0, min(30.0, float(n - 1) / 3.0))
            # Only use PCA init when at least `dims` singular directions carry non-degenerate variance;
            # rank-1 / near-collapsed layers cause PCA init to divide by zero inside sklearn TSNE!
            init = "random"
            if n > self.dims + 1 and d >= self.dims:
                sv = np.linalg.svd(centered, compute_uv=False)
                if sv.size >= self.dims and sv[0] > 1e-10 and (sv[self.dims - 1] / sv[0]) > 1e-5:
                    init = "pca"
            coords = TSNE(
                n_components=self.dims,
                random_state=self.seed,
                perplexity=perplexity,
                init=init,
                learning_rate="auto",
            ).fit_transform(scaled)
            coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
            return self._pad(coords)

        if self.method == "umap":
            try:
                import umap  # type: ignore
            except ImportError as error:
                raise RuntimeError(
                    "Optional dependency umap-learn is required for method 'umap'"
                ) from error
            coords = umap.UMAP(
                n_components=self.dims,
                random_state=self.seed,
                n_neighbors=max(2, min(15, n - 1)),
            ).fit_transform(scaled)
            return self._pad(coords)

        raise ValueError(f"Unknown projection method: {self.method!r}")

    def _pad(self, coords: np.ndarray) -> np.ndarray:
        arr = np.asarray(coords, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D coords, got {arr.shape}")
        if arr.shape[1] > self.dims:
            arr = arr[:, : self.dims]
        elif arr.shape[1] < self.dims:
            pad = np.zeros((arr.shape[0], self.dims - arr.shape[1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)
        return np.ascontiguousarray(arr, dtype=np.float32)

    @property
    def explained_variance_ratio_(self) -> list[float]:
        return list(self._ratios)


def project_layers_aligned(
    layer_names: Sequence[str],
    matrices: Mapping[str, np.ndarray],
    *,
    method: str = "pca",
    dims: int = 2,
    standardize: bool = False,
    align: bool = True,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Project every layer and optionally Procrustes-align backward from the final layer.

    Also returns true high-dimensional L2 norms per sample (fixing the 2D-coord norm bug).
    """
    names = list(layer_names)
    if not names:
        return {}
    raw_coords: dict[str, np.ndarray] = {}
    ratios: dict[str, list[float]] = {}
    norms: dict[str, list[float]] = {}
    for name in names:
        mat = np.asarray(matrices[name], dtype=np.float64)
        proj = Projector(method=method, dims=dims, standardize=standardize, seed=seed)
        raw_coords[name] = proj.fit_transform(mat)
        ratios[name] = proj.explained_variance_ratio_
        norms[name] = [float(v) for v in np.linalg.norm(mat, axis=1)]

    aligned: dict[str, np.ndarray] = {}
    if align and len(names) >= 2:
        # Anchor at the final layer and align backwards layer by layer for smooth scrubbing
        aligned[names[-1]] = raw_coords[names[-1]]
        for idx in range(len(names) - 2, -1, -1):
            cur = names[idx]
            nxt = names[idx + 1]
            aligned[cur] = align_procrustes(raw_coords[cur], aligned[nxt])
    else:
        aligned = raw_coords

    return {
        name: {
            "coords": [float(v) for v in aligned[name].reshape(-1)],
            "dims": int(dims),
            "explained_variance_ratio": ratios[name],
            "norms": norms[name],
        }
        for name in names
    }
