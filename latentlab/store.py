from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

import numpy as np
from PIL import Image

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None

from latentlab.schema.experiment import validate_roles
from latentlab.metrics import (
    detect_anomalies,
    detect_group_column,
    directional_analysis,
    layer_geometry,
    neighborhood_preservation,
    unbiased_cka_matrix,
)


def _tmp_path(path: Path) -> Path:
    suffix = f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    if path.suffix:
        return path.with_name(path.name + suffix + path.suffix)
    return path.with_name(path.name + suffix)


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        _unlink_quietly(tmp)
        raise


def _atomic_savez(path: Path, payload: Mapping[str, np.ndarray], *, compressed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        if compressed:
            np.savez_compressed(tmp, **payload)
        else:
            np.savez(tmp, **payload)
        os.replace(tmp, path)
    except BaseException:
        _unlink_quietly(tmp)
        raise


def _atomic_save_jpeg(pil: Image.Image, path: Path, *, quality: int = 84) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        pil.save(tmp, format="JPEG", quality=quality)
        os.replace(tmp, path)
    except BaseException:
        _unlink_quietly(tmp)
        raise


_LOCAL_LOCKS: dict[str, threading.RLock] = {}
_LOCAL_LOCKS_GUARD = threading.Lock()
_LOCK_TLS = threading.local()


def _get_local_lock(key: str) -> threading.RLock:
    with _LOCAL_LOCKS_GUARD:
        lock = _LOCAL_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCAL_LOCKS[key] = lock
        return lock


@contextmanager
def _exclusive_lock(local_lock: threading.RLock, lock_path: Path):
    """Serialize access in-process (RLock) and across processes (flock when available)."""
    with local_lock:
        if fcntl is None:
            yield
            return
        depths = getattr(_LOCK_TLS, "depths", None)
        if depths is None:
            depths = {}
            _LOCK_TLS.depths = depths
        key = str(lock_path)
        depth = depths.get(key, 0)
        if depth > 0:
            depths[key] = depth + 1
            try:
                yield
            finally:
                depths[key] = depth
            return
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(fd)
            raise
        depths[key] = 1
        try:
            yield
        finally:
            depths.pop(key, None)
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _to_json_value(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_to_json_value(v) for v in value]
    if value is None:
        return None
    return str(value)


def _normalize_image_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected image shape [H,W,3], [3,H,W], or [H,W], got {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        lo, hi = float(arr.min()), float(arr.max())
        if lo < 0.0 or hi > 1.0:
            # Rescale arbitrary float range (e.g. normalized ImageNet tensors) cleanly for preview
            span = hi - lo
            arr = (arr - lo) / span if span > 1e-8 else np.zeros_like(arr)
        arr = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


class RunStore:
    """Framework-agnostic, appendable multi-step store for internal encoder representations.

    Directory layout:
      <root>/
        run.json
        thumbs/<sample_idx>.jpg        (optional, when image samples are provided)
        steps/
          step_00000000/
            activations.npz            (layer_name -> float32 [N, D])
            token_maps.npz             (optional, layer_name -> float32 [N, T])
            tokens.npz                 (optional, layer -> float16 [N, T, k] PCA token coefficients)
            attention.npz              (optional, layer -> float16 [N, heads, T] first-query rows)
        masks.npz                      (optional, object name -> uint8 [N, H, W] coverage 0-255)
            summary.json               (precomputed geometry, CKA, hidden variance, anomalies)
    """

    VERSION = 2

    def __init__(
        self,
        root: str | Path,
        *,
        name: str | None = None,
        model_info: dict[str, Any] | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.steps_dir = self.root / "steps"
        self.thumbs_dir = self.root / "thumbs"
        self.dynamics_dir = self.root / "dynamics"
        self.planning_dir = self.root / "planning"
        self.run_path = self.root / "run.json"
        self.lock_path = self.root / ".run.lock"
        self._local_lock = _get_local_lock(str(self.run_path))

        with self._lock():
            if not self.run_path.exists():
                meta = {
                    "version": self.VERSION,
                    "name": name or self.root.name,
                    "created_at": time.time(),
                    "updated_at": time.time(),
                    "model": model_info or {},
                    "num_samples": 0,
                    "has_images": False,
                    "has_texts": False,
                    "metadata_columns": [],
                    "metadata": {},
                    "texts": [],
                    "steps": [],
                    "roles": {},
                    "dynamics_steps": [],
                    "has_planning": False,
                }
                _atomic_write_json(self.run_path, meta)
            elif name or model_info:
                def _apply_init(m: dict[str, Any]) -> None:
                    if name:
                        m["name"] = name
                    if model_info:
                        m["model"] = {**m.get("model", {}), **model_info}

                self._update_meta(_apply_init)

    @contextmanager
    def _lock(self):
        with _exclusive_lock(self._local_lock, self.lock_path):
            yield

    def read_meta(self) -> dict[str, Any]:
        return json.loads(self.run_path.read_text(encoding="utf-8"))

    def _update_meta(self, mutator: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        """Re-read run.json under lock, apply ``mutator`` to fresh state, write atomically."""
        with self._lock():
            meta = self.read_meta()
            result = mutator(meta)
            if isinstance(result, dict):
                meta = result
            meta["updated_at"] = time.time()
            _atomic_write_json(self.run_path, meta)
            return meta

    def set_samples(
        self,
        num_samples: int,
        *,
        metadata: Mapping[str, Sequence[Any]] | None = None,
        texts: Sequence[str] | None = None,
        images: Sequence[np.ndarray] | np.ndarray | None = None,
        thumb_size: int = 96,
    ) -> None:
        """Attach sample metadata, optional text snippets, and optional image thumbnails."""
        n = int(num_samples)
        if n <= 0:
            raise ValueError("num_samples must be positive")

        clean_metadata: dict[str, list[Any]] = {}
        if metadata is not None:
            for col, values in metadata.items():
                seq = list(values)
                if len(seq) != n:
                    raise ValueError(
                        f"Metadata column {col!r} has {len(seq)} entries, expected {n}"
                    )
                clean_metadata[str(col)] = [_to_json_value(v) for v in seq]

        text_list: list[str] | None = None
        if texts is not None:
            text_list = [str(t) for t in texts]
            if len(text_list) != n:
                raise ValueError(f"texts length {len(text_list)} != num_samples {n}")

        if images is not None:
            if len(images) != n:
                raise ValueError(f"images length {len(images)} != num_samples {n}")
            self.thumbs_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(n):
                rgb = _normalize_image_uint8(images[idx])
                pil = Image.fromarray(rgb, mode="RGB")
                pil.thumbnail((thumb_size, thumb_size), Image.Resampling.BILINEAR)
                _atomic_save_jpeg(pil, self.thumbs_dir / f"{idx:06d}.jpg", quality=84)

        def _apply_samples(meta: dict[str, Any]) -> None:
            meta["num_samples"] = n
            meta["metadata"] = clean_metadata
            meta["metadata_columns"] = list(clean_metadata.keys())
            if text_list is not None:
                meta["texts"] = text_list
                meta["has_texts"] = True
            if images is not None:
                meta["has_images"] = True

        self._update_meta(_apply_samples)

    def _step_dir(self, step: int) -> Path:
        return self.steps_dir / f"step_{int(step):08d}"

    def set_masks(self, masks: Mapping[str, np.ndarray]) -> None:
        """Attach per-sample object masks {name: [N, H, W]} (bool or [0, 1] coverage).

        Any environment: names are free ("agent", "block", "wall", "cube", ...). They are
        downsampled to each layer's patch grid for the attention-on-object diagnostics.
        """
        with self._lock():
            meta = self.read_meta()
            n = int(meta.get("num_samples") or 0)
            payload: dict[str, np.ndarray] = {}
            for name, m in masks.items():
                arr = np.asarray(m)
                if arr.ndim != 3:
                    raise ValueError(f"mask {name!r} must be [N, H, W], got {arr.shape}")
                if n and arr.shape[0] != n:
                    raise ValueError(f"mask {name!r} has {arr.shape[0]} rows, expected {n}")
                cov = arr.astype(np.float32)
                if cov.max() > 1.0:
                    cov = cov / 255.0
                payload[str(name)] = np.rint(np.clip(cov, 0.0, 1.0) * 255.0).astype(np.uint8)
            _atomic_savez(self.root / "masks.npz", payload, compressed=True)
            self._update_meta(lambda m: m.update({"masks": sorted(payload.keys())}))

    def load_masks(self) -> dict[str, np.ndarray]:
        """Object masks as float32 coverage in [0, 1] ({} if none were attached)."""
        path = self.root / "masks.npz"
        if not path.exists():
            return {}
        with np.load(path, allow_pickle=False) as archive:
            return {k: archive[k].astype(np.float32) / 255.0 for k in archive.files}

    def load_thumbnails(self) -> np.ndarray | None:
        """All sample thumbnails as uint8 [N, h, w, 3], or None if images were not attached."""
        meta = self.read_meta()
        n = int(meta.get("num_samples") or 0)
        if not meta.get("has_images") or n <= 0:
            return None
        imgs = []
        for idx in range(n):
            path = self.thumb_path(idx)
            if path is None:
                return None
            with Image.open(path) as im:
                imgs.append(np.asarray(im.convert("RGB")))
        shapes = {im.shape for im in imgs}
        if len(shapes) != 1:
            target = min(shapes)
            imgs = [np.asarray(Image.fromarray(im).resize((target[1], target[0]))) for im in imgs]
        return np.stack(imgs, axis=0)

    def log_step(
        self,
        step: int,
        activations: Mapping[str, np.ndarray],
        *,
        layer_order: Sequence[str] | None = None,
        hook_stats: Mapping[str, dict[str, Any]] | None = None,
        token_maps: Mapping[str, np.ndarray] | None = None,
        graph: Mapping[str, Any] | None = None,
        edges: Sequence[tuple[str, str]] | None = None,
        grad_stats: Mapping[str, Mapping[str, Any]] | None = None,
        grad_meta: Mapping[str, Any] | None = None,
        scalars: Mapping[str, float] | None = None,
        ref_layer: str | None = None,
        roles: Mapping[str, str] | None = None,
        compute: str = "eager",
        compute_directional: bool = True,
        knn_k: int = 10,
        group_col: str | None = None,
        tokens: Mapping[str, np.ndarray] | None = None,
        attention: Mapping[str, np.ndarray] | None = None,
        attention_stats: Mapping[str, Mapping[str, Any]] | None = None,
        token_layout: Mapping[str, Any] | None = None,
        token_pca_dims: int = 16,
    ) -> dict[str, Any]:
        """Persist activations and precomputed hidden-signal diagnostics for a single step.

        ``group_col`` names the episode column in the sample metadata (auto-detected: episode,
        episode_id, traj_id, ...). When present, the cross-validated Z<->L regressions keep whole
        episodes inside one fold, so near-duplicate frames do not inflate R^2.

        Token-level diagnostics (optional, any architecture / dataset):

        - ``tokens``: {layer: [N, T, D]} raw tokens of that layer; stored as a PCA reduction to
          ``token_pca_dims`` components per token (float16) for spatial probes.
        - ``attention``: {layer: [N, heads, T, T]} full attention maps (per-head shape
          statistics are computed here and only the first-query rows are stored) or
          {layer: [N, heads, T]} first-query (CLS) rows only.
        - ``attention_stats``: precomputed per-head statistics (e.g. aggregated over batches).
        - ``token_layout``: {"num_prefix": int, "grid": [gh, gw]} for all layers, or
          {layer: {...}} per layer. Inferred from the token count when omitted.
        """
        step_id = int(step)
        order = list(layer_order) if layer_order is not None else list(activations.keys())
        if not order:
            raise ValueError("activations must contain at least one layer")

        matrices: dict[str, np.ndarray] = {}
        n_samples: int | None = None
        for layer in order:
            if layer not in activations:
                raise ValueError(f"Layer {layer!r} missing from activations")
            arr = np.asarray(activations[layer], dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError(
                    f"Activation for layer {layer!r} must be 2D [N, D], got {arr.shape}"
                )
            if n_samples is None:
                n_samples = int(arr.shape[0])
            elif arr.shape[0] != n_samples:
                raise ValueError(
                    f"Layer {layer!r} has {arr.shape[0]} rows, expected {n_samples}"
                )
            matrices[layer] = np.ascontiguousarray(arr, dtype=np.float32)

        assert n_samples is not None
        meta = self.read_meta()
        if meta["num_samples"] == 0:
            meta["num_samples"] = n_samples
        elif meta["num_samples"] != n_samples:
            raise ValueError(
                f"Run has {meta['num_samples']} samples, but step {step_id} logged {n_samples}"
            )

        if compute not in ("eager", "deferred"):
            raise ValueError(f"compute must be 'eager' or 'deferred', got {compute!r}")
        clean_roles = validate_roles(roles, order)
        ref = ref_layer if (ref_layer and ref_layer in matrices) else (
            clean_roles.get("latent") or clean_roles.get("post_proj") or order[-1]
        )

        clean_hooks: dict[str, dict[str, Any]] = {}
        if hook_stats:
            for layer in order:
                if layer in hook_stats:
                    clean_hooks[layer] = dict(hook_stats[layer])

        clean_grads: dict[str, dict[str, Any]] = {}
        if grad_stats:
            for layer in order:
                if layer in grad_stats and grad_stats[layer] is not None:
                    clean_grads[layer] = {
                        str(k): _to_json_value(v) for k, v in grad_stats[layer].items()
                    }
        clean_grad_meta: dict[str, Any] = (
            {str(k): _to_json_value(v) for k, v in grad_meta.items()} if grad_meta else {}
        )

        if graph is not None and isinstance(graph, Mapping) and graph.get("nodes"):
            clean_graph: dict[str, Any] = {
                "nodes": [dict(n) for n in graph.get("nodes", [])],
                "edges": [dict(e) for e in graph.get("edges", [])],
            }
        else:
            g_nodes: list[dict[str, Any]] = []
            for layer in order:
                hs = clean_hooks.get(layer) or {}
                g_nodes.append(
                    {
                        "id": layer,
                        "kind": "layer",
                        "label": layer,
                        "module_type": hs.get("module_type", "array"),
                        "shape": hs.get("raw_shape") or [int(matrices[layer].shape[1])],
                        "params": hs.get("params"),
                    }
                )
            if edges is not None:
                g_edges = [
                    {"source": str(src), "target": str(dst), "kind": "flow"}
                    for src, dst in edges
                ]
            else:
                g_edges = [
                    {"source": order[i], "target": order[i + 1], "kind": "flow"}
                    for i in range(len(order) - 1)
                ]
            if clean_grads:
                t_lbl = str(clean_grad_meta.get("task_label") or "L_task")
                r_lbl = str(clean_grad_meta.get("reg_label") or "L_reg")
                g_nodes.append(
                    {
                        "id": "__loss_task__",
                        "kind": "loss",
                        "role": "task",
                        "label": t_lbl,
                        "value": clean_grad_meta.get("task_loss"),
                        "active": True,
                    }
                )
                g_nodes.append(
                    {
                        "id": "__loss_reg__",
                        "kind": "loss",
                        "role": "reg",
                        "label": r_lbl,
                        "value": clean_grad_meta.get("reg_loss"),
                        "active": any(
                            (clean_grads.get(l) or {}).get("reg_grad_norm", 0.0) > 0.0
                            for l in order
                        ),
                    }
                )
                g_edges.append({"source": ref, "target": "__loss_task__", "kind": "loss_task"})
                g_edges.append({"source": ref, "target": "__loss_reg__", "kind": "loss_reg"})
            clean_graph = {"nodes": g_nodes, "edges": g_edges}

        step_dir = self._step_dir(step_id)
        step_dir.mkdir(parents=True, exist_ok=True)
        npz_payload = {f"layer_{i}": matrices[name] for i, name in enumerate(order)}
        _atomic_savez(step_dir / "activations.npz", npz_payload)

        has_token_maps: list[str] = []
        if token_maps:
            t_payload: dict[str, np.ndarray] = {}
            for i, name in enumerate(order):
                if name in token_maps and token_maps[name] is not None:
                    arr = np.asarray(token_maps[name], dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[0] == n_samples:
                        t_payload[f"layer_{i}"] = arr
                        has_token_maps.append(name)
            if t_payload:
                _atomic_savez(step_dir / "token_maps.npz", t_payload)

        token_layers_info, attention_layers_info, token_keys = self._save_token_level(
            step_dir,
            order,
            n_samples,
            tokens=tokens,
            attention=attention,
            attention_stats=attention_stats,
            token_layout=token_layout,
            token_pca_dims=token_pca_dims,
        )

        capture_manifest = {
            "step": step_id,
            "timestamp": time.time(),
            "num_samples": n_samples,
            "layers": order,
            "layer_keys": {name: f"layer_{i}" for i, name in enumerate(order)},
            "ref_layer": ref,
            "roles": clean_roles,
            "scalars": {str(k): _to_json_value(v) for k, v in (scalars or {}).items()},
            "hook_stats": clean_hooks,
            "graph": clean_graph,
            "gradients": clean_grads,
            "grad_meta": clean_grad_meta,
            "token_map_layers": has_token_maps,
            "token_layers": token_layers_info,
            "attention_layers": attention_layers_info,
            "token_keys": token_keys,
            "compute_directional": bool(compute_directional),
            "knn_k": int(knn_k),
            "group_col": group_col,
        }

        def _record_step(fresh_meta: dict[str, Any]) -> None:
            if int(fresh_meta.get("num_samples") or 0) == 0:
                fresh_meta["num_samples"] = n_samples
            existing_steps = {int(s) for s in fresh_meta.get("steps", [])}
            existing_steps.add(step_id)
            fresh_meta["steps"] = sorted(existing_steps)
            if clean_roles:
                fresh_meta["roles"] = {**dict(fresh_meta.get("roles") or {}), **clean_roles}

        if compute == "deferred":
            _atomic_write_json(step_dir / "capture.json", capture_manifest)
            _unlink_quietly(step_dir / "summary.json")
            self._update_meta(_record_step)
            return {
                "step": step_id,
                "status": "deferred",
                "num_samples": n_samples,
                "layers": order,
                "ref_layer": ref,
                "roles": clean_roles,
            }

        summary = self._compute_step_summary(matrices=matrices, manifest=capture_manifest, meta=meta)
        _atomic_write_json(step_dir / "summary.json", summary)
        _unlink_quietly(step_dir / "capture.json")
        self._update_meta(_record_step)
        return summary

    def _compute_step_summary(
        self,
        *,
        matrices: Mapping[str, np.ndarray],
        manifest: Mapping[str, Any],
        meta: Mapping[str, Any],
    ) -> dict[str, Any]:
        order = list(manifest["layers"])
        ref = str(manifest["ref_layer"])
        n_samples = int(manifest["num_samples"])
        metadata = meta.get("metadata") or {}
        g_col = detect_group_column(metadata, manifest.get("group_col"))
        groups = metadata.get(g_col) if g_col else None
        if groups is not None and len(groups) != n_samples:
            groups, g_col = None, None

        geometry = {
            layer: layer_geometry(matrices[layer], groups=groups) for layer in order
        }
        cka = unbiased_cka_matrix(order, matrices)
        ref_idx = order.index(ref)
        cka_to_ref = [cka[i][ref_idx] for i in range(len(order))]

        directional: dict[str, dict[str, Any]] = {}
        neighborhoods: dict[str, dict[str, Any]] = {}
        per_sample_hidden: dict[str, list[float]] = {}
        per_sample_distortion: dict[str, list[float]] = {}

        if manifest.get("compute_directional", True):
            ref_mat = matrices[ref]
            knn_k = int(manifest.get("knn_k", 10))
            for layer in order:
                if layer == ref:
                    directional[layer] = {
                        "r2_layer_to_ref": 1.0,
                        "r2_ref_to_layer": 1.0,
                        "hidden_variance_fraction": 0.0,
                        "asymmetry": 0.0,
                    }
                    per_sample_hidden[layer] = [0.0] * n_samples
                    neighborhoods[layer] = {
                        "k": min(knn_k, max(0, n_samples - 2)),
                        "metric": "cosine",
                        "knn_overlap": 1.0 if n_samples >= 3 else None,
                        "trustworthiness": 1.0 if n_samples >= 3 else None,
                        "continuity": 1.0 if n_samples >= 3 else None,
                    }
                    per_sample_distortion[layer] = [0.0] * n_samples
                else:
                    d_res = directional_analysis(matrices[layer], ref_mat, groups=groups)
                    per_sample_hidden[layer] = d_res.pop("per_sample_hidden_error")
                    directional[layer] = d_res

                    nb_res = neighborhood_preservation(matrices[layer], ref_mat, k=knn_k)
                    per_sample_distortion[layer] = nb_res.pop("per_sample_distortion")
                    neighborhoods[layer] = nb_res

        clean_hooks = manifest.get("hook_stats") or {}
        clean_grads = manifest.get("gradients") or {}
        anomalies = detect_anomalies(
            order,
            geometry,
            directional,
            hook_stats=clean_hooks,
            grad_stats=clean_grads or None,
            ref_layer=ref,
        )

        return {
            "step": int(manifest["step"]),
            "timestamp": manifest.get("timestamp", time.time()),
            "num_samples": n_samples,
            "layers": order,
            "layer_keys": dict(manifest["layer_keys"]),
            "ref_layer": ref,
            "roles": dict(manifest.get("roles") or {}),
            "cv_group_col": g_col,
            "scalars": dict(manifest.get("scalars") or {}),
            "geometry": geometry,
            "directional_vs_ref": directional,
            "neighborhoods_vs_ref": neighborhoods,
            "per_sample_hidden_error": per_sample_hidden,
            "per_sample_distortion": per_sample_distortion,
            "cka_to_ref": cka_to_ref,
            "cka_matrix": cka,
            "hook_stats": clean_hooks,
            "graph": manifest.get("graph") or {"nodes": [], "edges": []},
            "gradients": clean_grads,
            "grad_meta": manifest.get("grad_meta") or {},
            "token_map_layers": list(manifest.get("token_map_layers") or []),
            "token_layers": dict(manifest.get("token_layers") or {}),
            "attention_layers": dict(manifest.get("attention_layers") or {}),
            "token_keys": dict(manifest.get("token_keys") or {}),
            "anomalies": anomalies,
        }

    def analyze_step(self, step: int, *, force: bool = False) -> dict[str, Any]:
        """Compute and cache summary.json for a deferred (or existing) step."""
        step_id = int(step)
        step_dir = self._step_dir(step_id)
        summary_path = step_dir / "summary.json"
        capture_path = step_dir / "capture.json"
        act_path = step_dir / "activations.npz"

        if summary_path.exists() and not force:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        if not act_path.exists():
            raise KeyError(f"Step {step_id} has no activations.npz in {self.root}")

        if capture_path.exists():
            manifest = json.loads(capture_path.read_text(encoding="utf-8"))
        elif summary_path.exists():
            manifest = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            raise KeyError(f"Step {step_id} missing capture.json / summary.json in {self.root}")

        meta = self.read_meta()
        key_map: dict[str, str] = manifest["layer_keys"]
        matrices: dict[str, np.ndarray] = {}
        with np.load(act_path, allow_pickle=False) as archive:
            for layer in manifest["layers"]:
                matrices[layer] = np.asarray(archive[key_map[layer]], dtype=np.float32)

        summary = self._compute_step_summary(matrices=matrices, manifest=manifest, meta=meta)
        with self._lock():
            _atomic_write_json(summary_path, summary)
            _unlink_quietly(capture_path)
        return summary

    def analyze_all(self, *, force: bool = False) -> list[int]:
        """Materialize cached summaries for all deferred steps and dynamics rollouts."""
        analyzed: list[int] = []
        for s in self.list_steps():
            step_dir = self._step_dir(s)
            if force or (not (step_dir / "summary.json").exists() and (step_dir / "capture.json").exists()):
                self.analyze_step(s, force=force)
                analyzed.append(s)
        for ds in self.list_dynamics_steps():
            d_dir = self.dynamics_dir / f"step_{int(ds):08d}"
            if force or (not (d_dir / "summary.json").exists() and (d_dir / "rollout.npz").exists()):
                self.analyze_dynamics(ds, force=force)
        return analyzed

    # -------------------- Dynamics rollout storage (Option A) --------------------

    def log_rollouts(
        self,
        step: int,
        z_real: np.ndarray,
        z_pred: np.ndarray,
        *,
        actions: np.ndarray | None = None,
        z_counterfactual: np.ndarray | None = None,
        states: Mapping[str, np.ndarray] | None = None,
        episode_ids: np.ndarray | None = None,
        task: str = "default",
        compute: str = "deferred",
    ) -> dict[str, Any]:
        """Persist open-loop rollout tensors; computes dynamics summary eagerly or lazily."""
        if compute not in ("eager", "deferred"):
            raise ValueError(f"compute must be 'eager' or 'deferred', got {compute!r}")
        step_id = int(step)
        d_dir = self.dynamics_dir / f"step_{step_id:08d}"
        d_dir.mkdir(parents=True, exist_ok=True)

        payload: dict[str, np.ndarray] = {
            "z_real": np.ascontiguousarray(np.asarray(z_real, dtype=np.float32)),
            "z_pred": np.ascontiguousarray(np.asarray(z_pred, dtype=np.float32)),
        }
        if actions is not None:
            payload["actions"] = np.ascontiguousarray(np.asarray(actions, dtype=np.float32))
        if z_counterfactual is not None:
            payload["z_counterfactual"] = np.ascontiguousarray(
                np.asarray(z_counterfactual, dtype=np.float32)
            )
        if episode_ids is not None:
            payload["episode_ids"] = np.asarray(episode_ids)
        state_keys: list[str] = []
        if states:
            for i, (k, arr) in enumerate(states.items()):
                sk = f"state_{i}"
                payload[sk] = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
                state_keys.append(str(k))

        _atomic_savez(d_dir / "rollout.npz", payload)
        meta_doc = {
            "step": step_id,
            "task": str(task),
            "timestamp": time.time(),
            "state_keys": state_keys,
            "has_actions": actions is not None,
            "has_counterfactual": z_counterfactual is not None,
        }
        _atomic_write_json(d_dir / "meta.json", meta_doc)
        _unlink_quietly(d_dir / "summary.json")

        def _rec(m: dict[str, Any]) -> None:
            existing = {int(s) for s in m.get("dynamics_steps", [])}
            existing.add(step_id)
            m["dynamics_steps"] = sorted(existing)

        self._update_meta(_rec)
        if compute == "eager":
            return self.analyze_dynamics(step_id, force=True)
        return {"step": step_id, "task": str(task), "status": "deferred"}

    def list_dynamics_steps(self) -> list[int]:
        if not self.run_path.exists():
            return []
        meta = self.read_meta()
        steps = [int(s) for s in meta.get("dynamics_steps", [])]
        if not steps and self.dynamics_dir.exists():
            for p in sorted(self.dynamics_dir.glob("step_*")):
                if (p / "rollout.npz").exists() or (p / "summary.json").exists():
                    try:
                        steps.append(int(p.name.split("_", 1)[1]))
                    except ValueError:
                        pass
        return sorted(set(steps))

    def analyze_dynamics(self, step: int, *, force: bool = False) -> dict[str, Any]:
        """Compute and cache World-Model dynamics summary for a logged rollout step."""
        from latentlab.metrics.dynamics import summarize_dynamics

        step_id = int(step)
        d_dir = self.dynamics_dir / f"step_{step_id:08d}"
        summary_path = d_dir / "summary.json"
        if summary_path.exists() and not force:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        npz_path = d_dir / "rollout.npz"
        meta_path = d_dir / "meta.json"
        if not npz_path.exists():
            raise KeyError(f"Dynamics rollout for step {step_id} not found in {self.root}")
        d_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        with np.load(npz_path, allow_pickle=False) as arc:
            z_real = np.asarray(arc["z_real"], dtype=np.float32)
            z_pred = np.asarray(arc["z_pred"], dtype=np.float32)
            z_cf = np.asarray(arc["z_counterfactual"], dtype=np.float32) if "z_counterfactual" in arc.files else None
            ep_ids = np.asarray(arc["episode_ids"]) if "episode_ids" in arc.files else None
            states: dict[str, np.ndarray] = {}
            for i, k in enumerate(d_meta.get("state_keys", [])):
                sk = f"state_{i}"
                if sk in arc.files:
                    states[k] = np.asarray(arc[sk], dtype=np.float32)
        summary = summarize_dynamics(
            z_real,
            z_pred,
            z_counterfactual=z_cf,
            states=states or None,
            episode_ids=ep_ids,
        )
        summary["step"] = step_id
        summary["task"] = d_meta.get("task", "default")
        with self._lock():
            _atomic_write_json(summary_path, summary)
        return summary

    def read_dynamics_summary(self, step: int | None = None) -> dict[str, Any]:
        steps = self.list_dynamics_steps()
        if not steps:
            raise KeyError(f"No dynamics rollouts found in {self.root}")
        target = int(step) if step is not None else steps[-1]
        return self.analyze_dynamics(target, force=False)

    def load_rollout_arrays(self, step: int | None = None) -> dict[str, Any]:
        """Load a rollout.npz as aligned windowed arrays (z_anchor, z_true_h, z_pred_h, ...)."""
        from latentlab.schema.dynamics import normalize_rollout_arrays

        steps = self.list_dynamics_steps()
        if not steps:
            raise KeyError(f"No dynamics rollouts found in {self.root}")
        target = int(step) if step is not None else steps[-1]
        npz_path = self.dynamics_dir / f"step_{target:08d}" / "rollout.npz"
        if not npz_path.exists():
            raise KeyError(f"Dynamics rollout for step {target} not found in {self.root}")
        with np.load(npz_path, allow_pickle=False) as arc:
            z_real = np.asarray(arc["z_real"], dtype=np.float32)
            z_pred = np.asarray(arc["z_pred"], dtype=np.float32)
            ep_ids = np.asarray(arc["episode_ids"]) if "episode_ids" in arc.files else None
        norm = normalize_rollout_arrays(z_real, z_pred, episode_ids=ep_ids)
        norm["step"] = target
        return norm

    @staticmethod
    def _layout_for(token_layout: Mapping[str, Any] | None, layer: str, num_tokens: int) -> dict[str, Any]:
        from latentlab.spatial import infer_token_layout

        spec: Mapping[str, Any] | None = None
        if token_layout:
            if layer in token_layout and isinstance(token_layout[layer], Mapping):
                spec = token_layout[layer]
            elif "grid" in token_layout or "num_prefix" in token_layout:
                spec = token_layout
        spec = spec or {}
        return infer_token_layout(num_tokens, grid=spec.get("grid"), num_prefix=spec.get("num_prefix"))

    def _save_token_level(
        self,
        step_dir: Path,
        order: Sequence[str],
        n_samples: int,
        *,
        tokens: Mapping[str, np.ndarray] | None,
        attention: Mapping[str, np.ndarray] | None,
        attention_stats: Mapping[str, Mapping[str, Any]] | None,
        token_layout: Mapping[str, Any] | None,
        token_pca_dims: int,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
        from latentlab.spatial import attention_head_stats, query0_attention, reduce_tokens_pca

        # Token/attention layers need not have a pooled activation (e.g. intermediate ViT blocks whose
        # pooled vector is not logged): give them their own keys after the activation layers.
        key_of = {name: f"layer_{i}" for i, name in enumerate(order)}
        for name in [*(tokens or {}), *(attention or {}), *(attention_stats or {})]:
            if name not in key_of:
                key_of[name] = f"layer_{len(key_of)}"
        tok_info: dict[str, Any] = {}
        att_info: dict[str, Any] = {}
        if tokens:
            payload: dict[str, np.ndarray] = {}
            for layer, arr in tokens.items():
                if arr is None:
                    continue
                t_arr = np.asarray(arr, dtype=np.float32)
                if t_arr.ndim == 4:  # CNN feature map [N, C, H, W] -> tokens [N, H*W, C]
                    nb, c, hh, ww = t_arr.shape
                    t_arr = np.transpose(t_arr, (0, 2, 3, 1)).reshape(nb, hh * ww, c)
                    layout = self._layout_for({"grid": [hh, ww], "num_prefix": 0}, layer, hh * ww)
                else:
                    layout = None
                if t_arr.ndim != 3 or t_arr.shape[0] != n_samples:
                    raise ValueError(f"tokens[{layer!r}] must be [N, T, D] with N={n_samples}, got {t_arr.shape}")
                if layout is None:
                    layout = self._layout_for(token_layout, layer, t_arr.shape[1])
                red = reduce_tokens_pca(t_arr, n_components=token_pca_dims)
                payload[key_of[layer]] = red["coeffs"]
                tok_info[layer] = {
                    "num_tokens": int(t_arr.shape[1]),
                    "dim": int(t_arr.shape[2]),
                    "pca_dims": int(red["k"]),
                    "pca_explained_variance": red["explained_variance"],
                    "layout": layout,
                }
            if payload:
                _atomic_savez(step_dir / "tokens.npz", payload)
        if attention or attention_stats:
            payload = {}
            for layer in [*(attention or {}), *(attention_stats or {})]:
                if layer in att_info:
                    continue
                info: dict[str, Any] = {}
                arr = (attention or {}).get(layer)
                if arr is not None:
                    a = np.asarray(arr, dtype=np.float32)
                    if a.shape[0] != n_samples or a.ndim not in (3, 4):
                        raise ValueError(
                            f"attention[{layer!r}] must be [N, H, T, T] or [N, H, T] with N={n_samples}, got {a.shape}"
                        )
                    layout = self._layout_for(token_layout, layer, a.shape[-1])
                    info["layout"] = layout
                    info["num_heads"] = int(a.shape[1])
                    if a.ndim == 4:
                        info["head_stats"] = attention_head_stats(a, layout)
                    payload[key_of[layer]] = query0_attention(a).astype(np.float16)
                if attention_stats and layer in attention_stats:
                    info["head_stats"] = dict(attention_stats[layer])
                    if "layout" not in info and attention_stats[layer].get("layout"):
                        info["layout"] = attention_stats[layer]["layout"]
                att_info[layer] = info
            if payload:
                _atomic_savez(step_dir / "attention.npz", payload)
        used = set(tok_info) | set(att_info)
        return tok_info, att_info, {k: v for k, v in key_of.items() if k in used}

    def load_tokens(self, step: int, layer: str) -> np.ndarray | None:
        """PCA token coefficients [N, T, k] (float32) for a layer, or None."""
        summary = self.read_step_summary(step)
        if layer not in (summary.get("token_layers") or {}):
            return None
        path = self._step_dir(step) / "tokens.npz"
        key = (summary.get("token_keys") or summary["layer_keys"]).get(layer)
        if not path.exists() or not key:
            return None
        with np.load(path, allow_pickle=False) as archive:
            return archive[key].astype(np.float32) if key in archive.files else None

    def load_attention_query0(self, step: int, layer: str) -> np.ndarray | None:
        """First-query (CLS) attention rows [N, heads, T] for a layer, or None."""
        summary = self.read_step_summary(step)
        path = self._step_dir(step) / "attention.npz"
        key = (summary.get("token_keys") or summary["layer_keys"]).get(layer)
        if not path.exists() or not key:
            return None
        with np.load(path, allow_pickle=False) as archive:
            return archive[key].astype(np.float32) if key in archive.files else None

    def list_steps(self) -> list[int]:
        if not self.run_path.exists():
            return []
        meta = self.read_meta()
        return [int(s) for s in meta.get("steps", [])]

    def read_step_summary(self, step: int) -> dict[str, Any]:
        step_dir = self._step_dir(step)
        path = step_dir / "summary.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if (step_dir / "capture.json").exists() and (step_dir / "activations.npz").exists():
            return self.analyze_step(step)
        raise KeyError(f"Step {step} not found in {self.root}")

    def load_activations(
        self, step: int, layers: Sequence[str] | None = None
    ) -> dict[str, np.ndarray]:
        summary = self.read_step_summary(step)
        key_map: dict[str, str] = summary["layer_keys"]
        target_layers = list(layers) if layers is not None else list(summary["layers"])
        path = self._step_dir(step) / "activations.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing activations file for step {step}")
        result: dict[str, np.ndarray] = {}
        with np.load(path, allow_pickle=False) as archive:
            for layer in target_layers:
                if layer not in key_map:
                    raise KeyError(f"Unknown layer {layer!r} at step {step}")
                result[layer] = np.asarray(archive[key_map[layer]], dtype=np.float32)
        return result

    def load_token_map(self, step: int, layer: str) -> np.ndarray | None:
        summary = self.read_step_summary(step)
        if layer not in summary.get("token_map_layers", []):
            return None
        key = summary["layer_keys"].get(layer)
        path = self._step_dir(step) / "token_maps.npz"
        if not key or not path.exists():
            return None
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive:
                return None
            return np.asarray(archive[key], dtype=np.float32)

    def thumb_path(self, sample_idx: int) -> Path | None:
        path = self.thumbs_dir / f"{int(sample_idx):06d}.jpg"
        return path if path.exists() else None

    def training_evolution(self) -> dict[str, Any]:
        """Aggregate lightweight (step x layer) matrices across all logged training steps."""
        steps = self.list_steps()
        if not steps:
            return {"steps": [], "layers": [], "metrics": {}, "scalars": {}, "skipped_steps": []}
        valid_steps: list[int] = []
        skipped_steps: list[int] = []
        summaries: list[dict[str, Any]] = []
        for s in steps:
            try:
                summary = self.read_step_summary(s)
                if not isinstance(summary, dict) or "layers" not in summary:
                    raise KeyError(f"Step {s} summary missing 'layers'")
            except (FileNotFoundError, KeyError, json.JSONDecodeError, OSError):
                skipped_steps.append(int(s))
                continue
            valid_steps.append(int(s))
            summaries.append(summary)
        if not summaries:
            return {
                "steps": [],
                "layers": [],
                "metrics": {},
                "scalars": {},
                "skipped_steps": skipped_steps,
            }
        steps = valid_steps
        # Use layers from the latest valid step as canonical column axis
        layers = list(summaries[-1]["layers"])
        metric_names = [
            "effective_rank",
            "effective_rank_ratio",
            "intrinsic_dim_twonn",
            "folding_ratio",
            "anisotropy_raw",
            "centered_energy_fraction",
            "alpha_req",
            "hidden_variance_fraction",
            "cka_to_ref",
            "knn_overlap",
            "residual_update_ratio",
            "pre_bn_std_median",
            "pre_bn_dead_frac",
            "pre_bn_cef",
            "grad_cosine",
            "reg_to_task_ratio",
            "log10_reg_to_task_ratio",
            "cancel_ratio",
            "task_grad_norm",
            "reg_grad_norm",
        ]
        grids: dict[str, list[list[float | None]]] = {m: [] for m in metric_names}
        scalar_keys: list[str] = []
        has_gradients = False
        for s in summaries:
            if s.get("gradients"):
                has_gradients = True
            for k in (s.get("scalars") or {}).keys():
                if k not in scalar_keys:
                    scalar_keys.append(k)
        scalar_series: dict[str, list[float | None]] = {k: [] for k in scalar_keys}

        for s in summaries:
            s_layers = s["layers"]
            idx_map = {name: i for i, name in enumerate(s_layers)}
            geom = s.get("geometry") or {}
            dire = s.get("directional_vs_ref") or {}
            nb = s.get("neighborhoods_vs_ref") or {}
            hs = s.get("hook_stats") or {}
            grads = s.get("gradients") or {}
            cka_ref = s.get("cka_to_ref") or []
            for k in scalar_keys:
                scalar_series[k].append((s.get("scalars") or {}).get(k))

            row_vals: dict[str, list[float | None]] = {m: [] for m in metric_names}
            for layer in layers:
                g = geom.get(layer) or {}
                d = dire.get(layer) or {}
                n_info = nb.get(layer) or {}
                h = hs.get(layer) or {}
                gr = grads.get(layer) or {}
                row_vals["effective_rank"].append(g.get("effective_rank"))
                row_vals["effective_rank_ratio"].append(g.get("effective_rank_ratio"))
                row_vals["intrinsic_dim_twonn"].append(g.get("intrinsic_dim_twonn"))
                row_vals["folding_ratio"].append(g.get("folding_ratio"))
                row_vals["anisotropy_raw"].append(g.get("anisotropy_raw"))
                row_vals["centered_energy_fraction"].append(g.get("centered_energy_fraction"))
                row_vals["alpha_req"].append(g.get("alpha_req"))
                row_vals["hidden_variance_fraction"].append(d.get("hidden_variance_fraction"))
                row_vals["cka_to_ref"].append(
                    cka_ref[idx_map[layer]] if layer in idx_map and idx_map[layer] < len(cka_ref) else None
                )
                row_vals["knn_overlap"].append(n_info.get("knn_overlap"))
                row_vals["residual_update_ratio"].append(h.get("residual_update_ratio"))
                row_vals["pre_bn_std_median"].append(h.get("pre_bn_std_median"))
                row_vals["pre_bn_dead_frac"].append(h.get("pre_bn_dead_frac"))
                row_vals["pre_bn_cef"].append(h.get("pre_bn_cef"))
                row_vals["grad_cosine"].append(gr.get("grad_cosine"))
                row_vals["reg_to_task_ratio"].append(gr.get("reg_to_task_ratio"))
                row_vals["log10_reg_to_task_ratio"].append(gr.get("log10_reg_to_task_ratio"))
                row_vals["cancel_ratio"].append(gr.get("cancel_ratio"))
                row_vals["task_grad_norm"].append(gr.get("task_grad_norm"))
                row_vals["reg_grad_norm"].append(gr.get("reg_grad_norm"))
            for m in metric_names:
                grids[m].append(row_vals[m])

        return {
            "steps": steps,
            "layers": layers,
            "metrics": grids,
            "scalars": scalar_series,
            "has_gradients": has_gradients,
            "anomaly_counts": [len(s.get("anomalies") or []) for s in summaries],
            "skipped_steps": skipped_steps,
        }
