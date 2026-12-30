from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

import numpy as np

from latentlab.metrics import (
    compare_runs,
    detect_group_column,
    directional_analysis,
    factor_decomposition_by_depth,
    knn_neighbors,
    neighborhood_preservation,
    probe_by_depth,
    readout_robustness_by_depth,
    sigreg_characteristic_stats,
    summarize_gradient_penetration,
    unbiased_linear_cka,
)
from latentlab.projection import project_layers_aligned
from latentlab.report import ReportRunInput, build_report
from latentlab.store import RunStore

WEB_DIR = Path(__file__).resolve().parent / "web"

STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/charts.js": ("charts.js", "text/javascript; charset=utf-8"),
    "/flow.js": ("flow.js", "text/javascript; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
    "/attention.js": ("attention.js", "text/javascript; charset=utf-8"),
    "/planning.js": ("planning.js", "text/javascript; charset=utf-8"),
    "/vendor/three.module.js": ("vendor/three.module.js", "text/javascript; charset=utf-8"),
    "/vendor/OrbitControls.js": ("vendor/OrbitControls.js", "text/javascript; charset=utf-8"),
}


def _strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return int(value)


@dataclass
class RunEntry:
    id: str
    label: str
    store: RunStore


def _coerce_store(item: str | Path | RunStore) -> RunStore:
    return item if isinstance(item, RunStore) else RunStore(item)


class ObservatoryBackend:
    """Thread-safe API backend over one or multiple RunStores (supports live tailing & N-way compare)."""

    def __init__(
        self,
        store: RunStore | None = None,
        *,
        compare_store: RunStore | None = None,
        runs: Sequence[RunEntry] | None = None,
        title: str | None = None,
        label_a: str | None = None,
        label_b: str | None = None,
        max_cache_entries: int = 32,
        group_col: str | None = None,
        state_col: str | Sequence[str] | None = None,
        planning_dir: str | Path | Sequence[str | Path | tuple[str | None, str | Path]] | None = None,
    ) -> None:
        from latentlab.planning import MultiPlanningStore, PlanningStore, open_planning_store

        self.planning_store: PlanningStore | MultiPlanningStore | None = None
        if planning_dir is not None:
            self.planning_store = open_planning_store(planning_dir)
        else:
            env_plan = os.environ.get("FVP_PLANNING_DIR")
            if env_plan:
                specs = [s.strip() for s in env_plan.split(os.pathsep) if s.strip()]
                valid_specs = []
                for s in specs:
                    p = Path(s.split("=", 1)[-1] if "=" in s and not Path(s).expanduser().exists() else s).expanduser()
                    if (p / "index.json").exists():
                        valid_specs.append(s)
                if valid_specs:
                    self.planning_store = open_planning_store(valid_specs)
            else:
                avp_root = Path("/run/media/chr/phd/math_ideas/adaptive_value_planner")
                discovered: list[tuple[str | None, Path]] = []
                if (avp_root / "planning_runs" / "index.json").exists():
                    discovered.append(("LeWM + SADL", avp_root / "planning_runs"))
                if avp_root.exists():
                    for work_dir in sorted(avp_root.glob("work_*")):
                        pr = work_dir / "planning_runs"
                        if (pr / "index.json").exists():
                            discovered.append((None, pr))
                if discovered:
                    self.planning_store = open_planning_store(discovered)

        if runs is not None:
            entries = list(runs)
        elif store is not None:
            meta_a = store.read_meta()
            entries = [
                RunEntry(
                    id="run_0",
                    label=label_a or meta_a.get("name", store.root.name),
                    store=store,
                )
            ]
            if compare_store is not None:
                meta_b = compare_store.read_meta()
                entries.append(
                    RunEntry(
                        id="run_1",
                        label=label_b or meta_b.get("name", compare_store.root.name),
                        store=compare_store,
                    )
                )
        elif self.planning_store is not None:
            entries = []
        else:
            raise ValueError("Either store, runs, or planning_dir must be provided")
        if not entries and self.planning_store is None:
            raise ValueError("At least one run or planning_dir is required")

        self.runs: list[RunEntry] = entries
        self._runs_by_id: dict[str, RunEntry] = {e.id: e for e in self.runs}
        self.store: RunStore | None = self.runs[0].store if self.runs else None
        self.compare_store: RunStore | None = self.runs[1].store if len(self.runs) >= 2 else None
        self.title = title
        # Episode column (auto-detected when None) and ground-truth state column(s) used by the
        # held-out Procrustes retrieval in pair comparisons and reports.
        self.group_col = group_col
        self.state_col = state_col
        self.label_a = self.runs[0].label if self.runs else "Planning"
        self.label_b = self.runs[1].label if len(self.runs) >= 2 else None

        self._lock = threading.RLock()
        self._proj_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._probe_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._cmp_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._attention_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._max_cache = int(max_cache_entries)

    def _get_entry(self, run_id: str | None = None) -> RunEntry:
        if not run_id:
            return self.runs[0]
        if run_id not in self._runs_by_id:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        return self._runs_by_id[run_id]

    def _cache_put(self, cache: OrderedDict, key: tuple[Any, ...], value: Any) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._max_cache:
            cache.popitem(last=False)

    def _entry_meta_dict(self, entry: RunEntry) -> dict[str, Any]:
        meta = entry.store.read_meta()
        return {
            "id": entry.id,
            "name": meta.get("name", entry.store.root.name),
            "label": entry.label,
            "root": str(entry.store.root),
            "model": meta.get("model", {}),
            "num_samples": int(meta.get("num_samples", 0)),
            "steps": [int(s) for s in meta.get("steps", [])],
            "updated_at": meta.get("updated_at"),
        }

    def run_info(self, run_id: str | None = None) -> dict[str, Any]:
        if not self.runs:
            return {
                "version": 2,
                "run_id": None,
                "name": "planning-only",
                "label": "Planning",
                "title": self.title or "Planning Observatory",
                "root": str(self.planning_store.root) if self.planning_store else "",
                "model": {},
                "num_samples": 0,
                "has_images": False,
                "has_texts": False,
                "metadata_columns": [],
                "metadata": {},
                "texts": [],
                "steps": [],
                "updated_at": None,
                "has_compare": False,
                "compare": None,
                "runs": [],
                "has_planning": self.planning_store is not None,
            }
        entry = self._get_entry(run_id)
        meta = entry.store.read_meta()
        all_runs = [self._entry_meta_dict(e) for e in self.runs]
        compare_info = all_runs[1] if len(all_runs) >= 2 else None
        return {
            "version": meta.get("version", 2),
            "run_id": entry.id,
            "name": meta.get("name", entry.store.root.name),
            "label": entry.label,
            "title": self.title,
            "root": str(entry.store.root),
            "model": meta.get("model", {}),
            "num_samples": int(meta.get("num_samples", 0)),
            "has_images": bool(meta.get("has_images", False)),
            "has_texts": bool(meta.get("has_texts", False)),
            "metadata_columns": list(meta.get("metadata_columns", [])),
            "metadata": meta.get("metadata", {}),
            "texts": meta.get("texts", []),
            "steps": [int(s) for s in meta.get("steps", [])],
            "updated_at": meta.get("updated_at"),
            "has_compare": len(all_runs) >= 2,
            "compare": compare_info,
            "runs": all_runs,
            "has_planning": self.planning_store is not None,
        }

    def _require_planning(self):
        if self.planning_store is None:
            raise FileNotFoundError("No planning_runs bundle loaded (pass --planning-dir)")
        return self.planning_store

    def planning_catalog(self) -> dict[str, Any]:
        return self._require_planning().catalog()

    def planning_pca(self, task: str) -> dict[str, Any]:
        return self._require_planning().load_pca(task)

    def planning_episode(self, task: str, bench: str, ep_idx: int, planner: str | None = None) -> dict[str, Any]:
        store = self._require_planning()
        pl = planner or store.default_planner(task)
        return store.load_episode(task, bench, ep_idx, pl)

    def planning_frame_bytes(self, task: str, filename: str) -> bytes:
        return self._require_planning().frame_bytes(task, filename)

    def planning_export_gif(self, body: dict[str, Any]) -> tuple[bytes, str]:
        return self._require_planning().export_gif(body)

    def evolution(self, run_id: str | None = None) -> dict[str, Any]:
        return self._get_entry(run_id).store.training_evolution()

    def step_summary(self, step: int, run_id: str | None = None) -> dict[str, Any]:
        return self._get_entry(run_id).store.read_step_summary(int(step))

    def attention(self, body: dict[str, Any]) -> dict[str, Any]:
        """Per-head CLS attention map at one sample/layer, normalized over patch keys."""
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step = _strict_int(body["step"], "step")
        layer = str(body.get("layer", ""))
        row = _strict_int(body["row"], "row")
        if not layer:
            raise ValueError("layer is required")
        summary = entry.store.read_step_summary(step)
        n_samples = int(summary.get("num_samples") or 0)
        if row < 0 or row >= n_samples:
            raise ValueError(f"row {row} out of range [0, {n_samples})")
        att_info = (summary.get("attention_layers") or {}).get(layer)
        if not att_info:
            raise KeyError(f"No stored attention for layer {layer!r} at step {step}")
        layout = dict(att_info.get("layout") or {})
        grid = layout.get("grid")
        if layout.get("kind") != "grid" or not grid or len(grid) != 2:
            raise ValueError(f"Layer {layer!r} has no grid attention layout")
        gh, gw = int(grid[0]), int(grid[1])
        prefix = int(layout.get("num_prefix") or 0)
        meta = entry.store.read_meta()
        cache_key = (
            entry.id, step, layer, summary.get("timestamp"), meta.get("updated_at"),
        )
        with self._lock:
            cached = self._attention_cache.get(cache_key)
            if cached is not None:
                self._attention_cache.move_to_end(cache_key)
        if cached is None:
            query0 = entry.store.load_attention_query0(step, layer)
            if query0 is None:
                raise KeyError(f"No attention map stored for layer {layer!r} at step {step}")
            query0 = np.asarray(query0, dtype=np.float32)
            if query0.ndim != 3 or query0.shape[0] != n_samples:
                raise ValueError(f"Malformed stored attention for layer {layer!r}")
            expected_tokens = prefix + gh * gw
            if query0.shape[-1] != expected_tokens:
                raise ValueError(
                    f"Attention token count {query0.shape[-1]} != layout {expected_tokens}"
                )
            mask_enrichment = None
            masks = entry.store.load_masks()
            if masks:
                from latentlab.spatial import cls_attention_on_masks

                mask_enrichment = cls_attention_on_masks(
                    query0, masks, layout, groups=self._groups_for(entry), n_boot=100,
                )
            cached = {
                "query0": query0,
                "layout": layout,
                "head_stats": dict(att_info.get("head_stats") or {}),
                "mask_enrichment": mask_enrichment,
            }
            with self._lock:
                self._cache_put(self._attention_cache, cache_key, cached)

        query_row = cached["query0"][row]  # [H, T]
        heads, tokens = int(query_row.shape[0]), int(query_row.shape[1])
        patch = query_row[:, prefix : prefix + gh * gw]
        denom = np.clip(patch.sum(axis=1, keepdims=True), 1e-12, None)
        maps = (patch / denom).astype(float).tolist()
        prefix_mass = (
            query_row[:, :prefix].sum(axis=1).astype(float).tolist()
            if prefix > 0 else [0.0] * heads
        )
        return {
            "run_id": entry.id,
            "step": step,
            "layer": layer,
            "row": row,
            "num_samples": n_samples,
            "heads": heads,
            "layout": cached["layout"],
            "tokens": tokens,
            "maps": maps,
            "prefix_mass": prefix_mass,
            "head_stats": cached["head_stats"],
            "mask_enrichment": cached["mask_enrichment"],
        }

    def compare_layers(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step = _strict_int(body["step"], "step")
        layer_a = str(body.get("a", ""))
        layer_b = str(body.get("b", ""))
        if not layer_a or not layer_b:
            raise ValueError("Both 'a' and 'b' layer names are required")
        k = _strict_int(body.get("k", 10), "k")
        metric = str(body.get("metric", "cosine"))
        if metric not in {"cosine", "euclidean"}:
            raise ValueError(f"Unsupported metric: {metric!r}")

        acts = entry.store.load_activations(step, [layer_a, layer_b])
        xa, xb = acts[layer_a], acts[layer_b]
        cka = unbiased_linear_cka(xa, xb)
        if layer_a == layer_b:
            dire = {
                "r2_layer_to_ref": 1.0,
                "r2_ref_to_layer": 1.0,
                "hidden_variance_fraction": 0.0,
                "asymmetry": 0.0,
                "per_sample_hidden_error": [0.0] * int(xa.shape[0]),
            }
            nb = {
                "k": min(k, max(0, int(xa.shape[0]) - 2)),
                "metric": metric,
                "knn_overlap": 1.0 if xa.shape[0] >= 3 else None,
                "trustworthiness": 1.0 if xa.shape[0] >= 3 else None,
                "continuity": 1.0 if xa.shape[0] >= 3 else None,
                "per_sample_distortion": [0.0] * int(xa.shape[0]),
            }
        else:
            dire = directional_analysis(xa, xb)
            nb = neighborhood_preservation(xa, xb, k=k, metric=metric)

        return {
            "run_id": entry.id,
            "step": step,
            "a": layer_a,
            "b": layer_b,
            "n": int(xa.shape[0]),
            "dim_a": int(xa.shape[1]),
            "dim_b": int(xb.shape[1]),
            "unbiased_cka": cka,
            "directional": {
                "r2_a_to_b": dire["r2_layer_to_ref"],
                "r2_b_to_a": dire["r2_ref_to_layer"],
                "hidden_in_a_from_b": dire["hidden_variance_fraction"],
                "asymmetry": dire["asymmetry"],
            },
            "neighborhood": {
                "k": nb["k"],
                "metric": nb["metric"],
                "knn_overlap": nb["knn_overlap"],
                "trustworthiness": nb["trustworthiness"],
                "continuity": nb["continuity"],
            },
            "per_sample_hidden_error": dire["per_sample_hidden_error"],
            "per_sample_distortion": nb["per_sample_distortion"],
        }

    def probe(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step = _strict_int(body["step"], "step")
        target_col = str(body.get("target", ""))
        task = str(body.get("task", "auto"))
        if task not in {"auto", "classification", "regression"}:
            raise ValueError(f"Unsupported task: {task!r}")
        meta = entry.store.read_meta()
        metadata = meta.get("metadata") or {}
        if target_col not in metadata:
            raise ValueError(f"Unknown metadata column: {target_col!r}")

        cache_key = (entry.id, step, target_col, task, meta.get("updated_at"), self.group_col)
        with self._lock:
            if cache_key in self._probe_cache:
                self._probe_cache.move_to_end(cache_key)
                return self._probe_cache[cache_key]

        summary = entry.store.read_step_summary(step)
        layers = list(summary["layers"])
        acts = entry.store.load_activations(step, layers)
        result = probe_by_depth(layers, acts, metadata[target_col], task=task, groups=self._groups_for(entry))
        result["run_id"] = entry.id
        result["step"] = step
        result["target"] = target_col
        with self._lock:
            self._cache_put(self._probe_cache, cache_key, result)
        return result

    def projection(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step = _strict_int(body["step"], "step")
        method = str(body.get("method", "pca"))
        if method not in {"pca", "tsne", "umap"}:
            raise ValueError(f"Unknown projection method: {method!r}")
        dims = _strict_int(body.get("dims", 2), "dims")
        if dims not in (2, 3):
            raise ValueError("dims must be 2 or 3")
        standardize = bool(body.get("standardize", False))
        align = bool(body.get("align", True))
        seed = _strict_int(body.get("seed", 0), "seed")

        summary = entry.store.read_step_summary(step)
        cache_key = (entry.id, step, summary.get("timestamp"), method, dims, standardize, align, seed)
        with self._lock:
            if cache_key in self._proj_cache:
                self._proj_cache.move_to_end(cache_key)
                return self._proj_cache[cache_key]

        layers = list(summary["layers"])
        acts = entry.store.load_activations(step, layers)
        projected = project_layers_aligned(
            layers,
            acts,
            method=method,
            dims=dims,
            standardize=standardize,
            align=align,
            seed=seed,
        )
        payload = {
            "run_id": entry.id,
            "step": step,
            "method": method,
            "dims": dims,
            "standardize": standardize,
            "align": align,
            "layers": layers,
            "ref_layer": summary["ref_layer"],
            "n": int(summary["num_samples"]),
            "projections": projected,
        }
        with self._lock:
            self._cache_put(self._proj_cache, cache_key, payload)
        return payload

    def neighbors(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step = _strict_int(body["step"], "step")
        layer = str(body.get("layer", ""))
        row = _strict_int(body["row"], "row")
        k = _strict_int(body.get("k", 8), "k")
        metric = str(body.get("metric", "cosine"))

        summary = entry.store.read_step_summary(step)
        ref_layer = str(body.get("ref_layer") or summary["ref_layer"])
        if layer not in summary["layers"]:
            raise ValueError(f"Unknown layer: {layer!r}")
        if ref_layer not in summary["layers"]:
            raise ValueError(f"Unknown ref_layer: {ref_layer!r}")

        to_load = list(dict.fromkeys([layer, ref_layer]))
        acts = entry.store.load_activations(step, to_load)
        nb_layer = knn_neighbors(acts[layer], row, k=k, metric=metric)
        nb_ref = knn_neighbors(acts[ref_layer], row, k=k, metric=metric)
        set_l = {item["index"] for item in nb_layer}
        set_r = {item["index"] for item in nb_ref}

        for item in nb_layer:
            item["status"] = "shared" if item["index"] in set_r else "lost_in_ref"
        for item in nb_ref:
            item["status"] = "shared" if item["index"] in set_l else "new_in_ref"

        tmap = entry.store.load_token_map(step, layer)
        token_norms = (
            [float(v) for v in tmap[row]]
            if tmap is not None and 0 <= row < tmap.shape[0]
            else None
        )
        hs = (summary.get("hook_stats") or {}).get(layer) or {}

        return {
            "run_id": entry.id,
            "step": step,
            "row": row,
            "layer": layer,
            "ref_layer": ref_layer,
            "layer_neighbors": nb_layer,
            "ref_neighbors": nb_ref,
            "shared_count": len(set_l & set_r),
            "token_norms": token_norms,
            "spatial_grid": hs.get("spatial_grid"),
        }

    def _groups_for(self, entry: RunEntry) -> list[Any] | None:
        """Episode ids of a run's samples (for grouped CV / cluster bootstrap), or None."""
        meta = entry.store.read_meta()
        metadata = meta.get("metadata") or {}
        n = int(meta.get("num_samples") or 0)
        g_col = detect_group_column(metadata, self.group_col)
        vals = metadata.get(g_col) if g_col else None
        return list(vals) if vals is not None and len(vals) == n else None

    def _alignment_inputs(self, entry: RunEntry, n: int) -> tuple[list[Any] | None, Any, str | None]:
        """Episode ids and state vectors from run metadata (for leakage-free Procrustes splits)."""
        metadata = entry.store.read_meta().get("metadata") or {}
        g_col = detect_group_column(metadata, self.group_col)
        groups = list(metadata[g_col]) if g_col and len(metadata.get(g_col) or []) == n else None
        states = None
        cols = [self.state_col] if isinstance(self.state_col, str) else list(self.state_col or [])
        blocks = []
        for col in cols:
            vals = metadata.get(col)
            if vals is None or len(vals) != n:
                continue
            try:
                arr = np.asarray(vals, dtype=np.float64).reshape(n, -1)
            except (TypeError, ValueError):
                continue
            std = arr.std(axis=0)
            keep = std > 1e-12
            if np.any(keep):
                blocks.append((arr[:, keep] - arr[:, keep].mean(axis=0)) / std[keep])
        if blocks:
            states = np.concatenate(blocks, axis=1)
        return groups, states, (g_col if groups is not None else None)

    def _compare_pair_entries(
        self, entry_a: RunEntry, step_a: int, entry_b: RunEntry, step_b: int, *, k: int = 10
    ) -> dict[str, Any]:
        sum_a = entry_a.store.read_step_summary(step_a)
        sum_b = entry_b.store.read_step_summary(step_b)
        cache_key = (
            "pair",
            entry_a.id,
            step_a,
            sum_a.get("timestamp"),
            entry_b.id,
            step_b,
            sum_b.get("timestamp"),
            k,
            self.group_col,
            str(self.state_col),
        )
        with self._lock:
            if cache_key in self._cmp_cache:
                self._cmp_cache.move_to_end(cache_key)
                return self._cmp_cache[cache_key]

        acts_a = entry_a.store.load_activations(step_a, sum_a["layers"])
        acts_b = entry_b.store.load_activations(step_b, sum_b["layers"])
        groups, states, g_col = self._alignment_inputs(entry_a, int(sum_a["num_samples"]))
        res = compare_runs(
            sum_a["layers"],
            acts_a,
            sum_b["layers"],
            acts_b,
            geom_a=sum_a.get("geometry"),
            geom_b=sum_b.get("geometry"),
            dir_a=sum_a.get("directional_vs_ref"),
            dir_b=sum_b.get("directional_vs_ref"),
            k=k,
            groups=groups,
            states=states,
        )
        res["alignment_group_col"] = g_col
        meta_a = entry_a.store.read_meta()
        meta_b = entry_b.store.read_meta()
        payload = {
            "title": self.title or f"{entry_a.label} vs {entry_b.label}",
            "run_a": {
                "id": entry_a.id,
                "name": meta_a.get("name", entry_a.store.root.name),
                "label": entry_a.label,
                "model": meta_a.get("model", {}),
                "step": step_a,
            },
            "run_b": {
                "id": entry_b.id,
                "name": meta_b.get("name", entry_b.store.root.name),
                "label": entry_b.label,
                "model": meta_b.get("model", {}),
                "step": step_b,
            },
            "num_samples": int(sum_a["num_samples"]),
            **res,
        }
        with self._lock:
            self._cache_put(self._cmp_cache, cache_key, payload)
        return payload

    def compare_runs_api(self, body: dict[str, Any]) -> dict[str, Any]:
        if len(self.runs) < 2:
            raise ValueError("At least two runs are required for comparison")
        entry_a = self._get_entry(body.get("run_a") or self.runs[0].id)
        entry_b = self._get_entry(body.get("run_b") or self.runs[1].id)
        steps_a = entry_a.store.list_steps()
        steps_b = entry_b.store.list_steps()
        if not steps_a or not steps_b:
            raise ValueError("Both runs must have at least one logged step")
        step_a = _strict_int(body["step_a"], "step_a") if body.get("step_a") is not None else steps_a[-1]
        step_b = _strict_int(body["step_b"], "step_b") if body.get("step_b") is not None else steps_b[-1]
        k = _strict_int(body.get("k", 10), "k")
        return self._compare_pair_entries(entry_a, step_a, entry_b, step_b, k=k)

    def compare_probe_api(self, body: dict[str, Any]) -> dict[str, Any]:
        if len(self.runs) < 2:
            raise ValueError("At least two runs are required for comparison")
        entry_a = self._get_entry(body.get("run_a") or self.runs[0].id)
        entry_b = self._get_entry(body.get("run_b") or self.runs[1].id)
        target = str(body.get("target", ""))
        meta_a = entry_a.store.read_meta()
        metadata = meta_a.get("metadata") or {}
        if target not in metadata:
            raise ValueError(f"Unknown metadata column: {target!r}")
        steps_a = entry_a.store.list_steps()
        steps_b = entry_b.store.list_steps()
        step_a = _strict_int(body["step_a"], "step_a") if body.get("step_a") is not None else steps_a[-1]
        step_b = _strict_int(body["step_b"], "step_b") if body.get("step_b") is not None else steps_b[-1]
        sum_a = entry_a.store.read_step_summary(step_a)
        sum_b = entry_b.store.read_step_summary(step_b)
        acts_a = entry_a.store.load_activations(step_a, sum_a["layers"])
        acts_b = entry_b.store.load_activations(step_b, sum_b["layers"])
        return {
            "target": target,
            "step_a": step_a,
            "step_b": step_b,
            "a": probe_by_depth(sum_a["layers"], acts_a, metadata[target], groups=self._groups_for(entry_a)),
            "b": probe_by_depth(sum_b["layers"], acts_b, metadata[target], groups=self._groups_for(entry_a)),
        }

    def compare_multi_api(self, body: dict[str, Any]) -> dict[str, Any]:
        """Compare ALL N runs simultaneously (leaderboard, multi-run curves, plus head-to-head pair)."""
        if len(self.runs) < 2:
            raise ValueError("Multi-run comparison requires at least two runs")
        steps_req = body.get("steps") or {}
        k = _strict_int(body.get("k", 10), "k")

        resolved_steps: dict[str, int] = {}
        run_summaries: list[dict[str, Any]] = []
        for entry in self.runs:
            avail = entry.store.list_steps()
            if not avail:
                raise ValueError(f"Run {entry.label!r} has no logged steps")
            req = steps_req.get(entry.id)
            step = _strict_int(req, f"steps[{entry.id}]") if req is not None else avail[-1]
            resolved_steps[entry.id] = step

            meta = entry.store.read_meta()
            s = entry.store.read_step_summary(step)
            layers = list(s["layers"])
            ref = s["ref_layer"]
            geom = s.get("geometry") or {}
            dire = s.get("directional_vs_ref") or {}
            grads = s.get("gradients") or {}
            g_pen = summarize_gradient_penetration(layers, grads, ref_layer=ref)
            fin_g = geom.get(ref) or {}
            fin_hs = (s.get("hook_stats") or {}).get(ref) or {}
            pre_bn_med = fin_hs.get("pre_bn_std_median")
            if pre_bn_med is None:
                for cand in reversed(layers):
                    v = ((s.get("hook_stats") or {}).get(cand) or {}).get("pre_bn_std_median")
                    if v is not None:
                        pre_bn_med = v
                        break
            internal_layers = [l for l in layers if l != ref]
            int_ranks = [
                geom[l]["effective_rank_ratio"]
                for l in internal_layers
                if geom.get(l, {}).get("effective_rank_ratio") is not None
            ]
            max_hidden = max(
                (
                    dire[l]["hidden_variance_fraction"]
                    for l in internal_layers
                    if dire.get(l, {}).get("hidden_variance_fraction") is not None
                ),
                default=0.0,
            )
            run_summaries.append(
                {
                    "id": entry.id,
                    "label": entry.label,
                    "name": meta.get("name", entry.store.root.name),
                    "model": meta.get("model", {}),
                    "step": step,
                    "steps": avail,
                    "num_samples": int(s["num_samples"]),
                    "layers": layers,
                    "ref_layer": ref,
                    "scalars": s.get("scalars") or {},
                    "geometry": geom,
                    "directional_vs_ref": dire,
                    "gradients": grads,
                    "grad_meta": s.get("grad_meta") or {},
                    "graph": s.get("graph"),
                    "final_summary": {
                        "effective_rank": fin_g.get("effective_rank"),
                        "effective_rank_ratio": fin_g.get("effective_rank_ratio"),
                        "intrinsic_dim_twonn": fin_g.get("intrinsic_dim_twonn"),
                        "folding_ratio": fin_g.get("folding_ratio"),
                        "internal_avg_rank_ratio": float(np.mean(int_ranks)) if int_ranks else None,
                        "anisotropy_raw": fin_g.get("anisotropy_raw"),
                        "centered_energy_fraction": fin_g.get("centered_energy_fraction"),
                        "pre_bn_std_median": pre_bn_med,
                        "gaussian_ref": fin_g.get("gaussian_ref"),
                        "offdiag_corr_rms": fin_g.get("offdiag_corr_rms"),
                        "mean_abs_excess_kurtosis": fin_g.get("mean_abs_excess_kurtosis"),
                        "sigreg_rn": fin_g.get("sigreg_rn"),
                        "var_uniformity_cv": fin_g.get("var_uniformity_cv"),
                        "alpha_req": fin_g.get("alpha_req"),
                        "max_hidden_variance": float(max_hidden),
                        "min_grad_cosine": g_pen["min_grad_cosine"],
                        "mean_grad_cosine": g_pen["mean_grad_cosine"],
                        "final_reg_task_ratio": g_pen["final_reg_task_ratio"],
                        "reg_penetration": g_pen["reg_penetration"],
                    },
                }
            )

        pair_a_id = str(body.get("pair_a") or self.runs[0].id)
        pair_b_id = str(body.get("pair_b") or self.runs[1].id)
        entry_a = self._get_entry(pair_a_id)
        entry_b = self._get_entry(pair_b_id)
        pair = self._compare_pair_entries(
            entry_a,
            resolved_steps[entry_a.id],
            entry_b,
            resolved_steps[entry_b.id],
            k=k,
        )

        default_title = " vs ".join(e.label for e in self.runs[:4])
        if len(self.runs) > 4:
            default_title += f" (+{len(self.runs) - 4})"

        return {
            "title": self.title or default_title,
            "num_samples": run_summaries[0]["num_samples"],
            "has_gradients": any(bool(r.get("gradients")) for r in run_summaries),
            "runs": run_summaries,
            "pair": pair,
        }

    def compare_multi_probe_api(self, body: dict[str, Any]) -> dict[str, Any]:
        if len(self.runs) < 2:
            raise ValueError("Multi-run probe requires at least two runs")
        target = str(body.get("target", ""))
        steps_req = body.get("steps") or {}
        primary_meta = self.runs[0].store.read_meta()
        metadata = primary_meta.get("metadata") or {}
        if target not in metadata:
            raise ValueError(f"Unknown metadata column: {target!r}")
        target_values = metadata[target]

        results: dict[str, Any] = {}
        for entry in self.runs:
            avail = entry.store.list_steps()
            req = steps_req.get(entry.id)
            step = _strict_int(req, f"steps[{entry.id}]") if req is not None else avail[-1]
            s = entry.store.read_step_summary(step)
            acts = entry.store.load_activations(step, s["layers"])
            results[entry.id] = probe_by_depth(s["layers"], acts, target_values, groups=self._groups_for(self.runs[0]))

        return {"target": target, "results": results}

    def robustness_api(self, body: dict[str, Any]) -> dict[str, Any]:
        """Chen (2026) Theorem 3 / Fig. 2B: Readout accuracy/R^2 vs additive noise sigma."""
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step = _strict_int(body["step"], "step")
        target = str(body.get("target", ""))
        meta = entry.store.read_meta()
        metadata = meta.get("metadata") or {}
        if target not in metadata:
            raise ValueError(f"Unknown metadata column: {target!r}")
        cache_key = ("robust", entry.id, step, target, meta.get("updated_at"), self.group_col)
        with self._lock:
            if cache_key in self._probe_cache:
                self._probe_cache.move_to_end(cache_key)
                return self._probe_cache[cache_key]

        summary = entry.store.read_step_summary(step)
        layers = list(summary["layers"])
        acts = entry.store.load_activations(step, layers)
        res = readout_robustness_by_depth(layers, acts, metadata[target], groups=self._groups_for(entry))
        res["run_id"] = entry.id
        res["step"] = step
        res["target"] = target
        with self._lock:
            self._cache_put(self._probe_cache, cache_key, res)
        return res

    def factors_api(self, body: dict[str, Any]) -> dict[str, Any]:
        """Chen (2026) Lemma 1 / Theorems 1, 9, 10: Background (A) vs Task (B) variance & h-fraction."""
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step = _strict_int(body["step"], "step")
        col_a = str(body.get("factor_a", ""))
        col_b_raw = body.get("factor_b")
        col_b = str(col_b_raw) if col_b_raw else None
        meta = entry.store.read_meta()
        metadata = meta.get("metadata") or {}
        if col_a not in metadata:
            raise ValueError(f"Unknown factor_a column: {col_a!r}")
        if col_b is not None and col_b not in metadata:
            raise ValueError(f"Unknown factor_b column: {col_b!r}")

        cache_key = ("factors", entry.id, step, col_a, col_b, meta.get("updated_at"), self.group_col)
        with self._lock:
            if cache_key in self._probe_cache:
                self._probe_cache.move_to_end(cache_key)
                return self._probe_cache[cache_key]

        summary = entry.store.read_step_summary(step)
        layers = list(summary["layers"])
        acts = entry.store.load_activations(step, layers)
        res = factor_decomposition_by_depth(
            layers,
            acts,
            metadata[col_a],
            metadata[col_b] if col_b is not None else None,
            groups=self._groups_for(entry),
        )
        res["run_id"] = entry.id
        res["step"] = step
        res["factor_a"] = col_a
        res["factor_b"] = col_b
        with self._lock:
            self._cache_put(self._probe_cache, cache_key, res)
        return res

    def compare_multi_robustness_api(self, body: dict[str, Any]) -> dict[str, Any]:
        """Compare final-layer readout robustness curve (Score vs sigma) across all N runs."""
        if len(self.runs) < 2:
            raise ValueError("Multi-run robustness requires at least two runs")
        target = str(body.get("target", ""))
        steps_req = body.get("steps") or {}
        primary_meta = self.runs[0].store.read_meta()
        metadata = primary_meta.get("metadata") or {}
        if target not in metadata:
            raise ValueError(f"Unknown metadata column: {target!r}")
        target_values = metadata[target]

        results: dict[str, Any] = {}
        for entry in self.runs:
            avail = entry.store.list_steps()
            req = steps_req.get(entry.id)
            step = _strict_int(req, f"steps[{entry.id}]") if req is not None else avail[-1]
            s = entry.store.read_step_summary(step)
            ref = s["ref_layer"]
            acts = entry.store.load_activations(step, [ref])
            rob = readout_robustness_by_depth([ref], acts, target_values, groups=self._groups_for(self.runs[0]))
            results[entry.id] = {
                "ref_layer": ref,
                **rob["per_layer"][ref],
            }
        return {"target": target, "results": results}

    def compare_multi_factors_api(self, body: dict[str, Any]) -> dict[str, Any]:
        """Compare background hijacking (h_fraction & var_a / unique_b) across all N runs."""
        if len(self.runs) < 2:
            raise ValueError("Multi-run factor decomposition requires at least two runs")
        col_a = str(body.get("factor_a", ""))
        col_b_raw = body.get("factor_b")
        col_b = str(col_b_raw) if col_b_raw else None
        steps_req = body.get("steps") or {}
        primary_meta = self.runs[0].store.read_meta()
        metadata = primary_meta.get("metadata") or {}
        if col_a not in metadata:
            raise ValueError(f"Unknown factor_a column: {col_a!r}")
        if col_b is not None and col_b not in metadata:
            raise ValueError(f"Unknown factor_b column: {col_b!r}")

        results: dict[str, Any] = {}
        for entry in self.runs:
            avail = entry.store.list_steps()
            req = steps_req.get(entry.id)
            step = _strict_int(req, f"steps[{entry.id}]") if req is not None else avail[-1]
            s = entry.store.read_step_summary(step)
            acts = entry.store.load_activations(step, s["layers"])
            results[entry.id] = factor_decomposition_by_depth(
                s["layers"],
                acts,
                metadata[col_a],
                metadata[col_b] if col_b is not None else None,
                groups=self._groups_for(self.runs[0]),
            )
        return {"factor_a": col_a, "factor_b": col_b, "results": results}

    def report_api(self, body: dict[str, Any]) -> dict[str, Any]:
        """Generate structured Markdown + JSON diagnostic report across loaded run(s)."""
        steps_req = body.get("steps") or {}
        probe_target = body.get("target") or body.get("probe_target") or None
        probe_targets = body.get("targets") or body.get("probe_targets") or None
        title = body.get("title") or self.title
        entries = [
            ReportRunInput(
                id=e.id,
                label=e.label,
                store=e.store,
                step=int(steps_req[e.id]) if e.id in steps_req and steps_req[e.id] is not None else None,
            )
            for e in self.runs
        ]
        return build_report(
            entries,
            title=title,
            probe_target=probe_target,
            probe_targets=probe_targets,
            align=bool(body.get("align", True)),
            group_col=body.get("group_col") or self.group_col,
            state_col=body.get("state_col") or self.state_col,
            align_ref=body.get("align_ref") or None,
            spatial=bool(body.get("spatial", True)),
            grid_cells=int(body.get("grid_cells", 4)),
        )

    def thumb_bytes(self, sample_idx: int, run_id: str | None = None) -> bytes | None:
        path = self._get_entry(run_id).store.thumb_path(sample_idx)
        return path.read_bytes() if path is not None else None


def make_handler(backend: ObservatoryBackend):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            run_id = qs.get("run_id", [None])[0]
            try:
                if path in STATIC_FILES:
                    rel, ctype = STATIC_FILES[path]
                    asset = WEB_DIR / rel
                    if not asset.exists():
                        self._send_json(404, {"error": f"Missing static asset: {rel}"})
                        return
                    self._send_bytes(200, ctype, asset.read_bytes())
                    return
                if path == "/api/run":
                    self._send_json(200, backend.run_info(run_id))
                    return
                if path == "/api/evolution":
                    self._send_json(200, backend.evolution(run_id))
                    return
                if path.startswith("/api/step/"):
                    step_str = path[len("/api/step/") :]
                    self._send_json(200, backend.step_summary(int(step_str), run_id))
                    return
                if path == "/api/report":
                    self._send_json(200, backend.report_api({}))
                    return
                if path == "/api/planning/catalog":
                    self._send_json(200, backend.planning_catalog())
                    return
                if path == "/api/planning/pca":
                    task = qs.get("task", [""])[0]
                    self._send_json(200, backend.planning_pca(task))
                    return
                if path == "/api/planning/episode":
                    task = qs.get("task", [""])[0]
                    bench = qs.get("bench", [""])[0]
                    ep = int(qs.get("ep", ["0"])[0])
                    planner = qs.get("planner", [""])[0] or None
                    self._send_json(200, backend.planning_episode(task, bench, ep, planner))
                    return
                if path.startswith("/api/planning/frame/"):
                    parts = path[len("/api/planning/frame/") :].split("/", 1)
                    if len(parts) != 2:
                        self._send_json(400, {"error": "Expected /api/planning/frame/<task>/<file>"})
                        return
                    data = backend.planning_frame_bytes(parts[0], parts[1])
                    self._send_bytes(200, "image/jpeg", data)
                    return
                if path.startswith("/api/thumb/"):
                    idx = int(path[len("/api/thumb/") :])
                    data = backend.thumb_bytes(idx, run_id)
                    if data is None:
                        self._send_json(404, {"error": f"No thumbnail for sample {idx}"})
                        return
                    self._send_bytes(200, "image/jpeg", data)
                    return
                self._send_json(404, {"error": f"Not found: {path}"})
            except (KeyError, FileNotFoundError) as err:
                self._send_json(404, {"error": str(err)})
            except (ValueError, json.JSONDecodeError) as err:
                self._send_json(400, {"error": str(err)})
            except Exception as err:
                self._send_json(500, {"error": str(err)})

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            try:
                body = self._read_json()
                if path == "/api/compare":
                    self._send_json(200, backend.compare_layers(body))
                    return
                if path == "/api/probe":
                    self._send_json(200, backend.probe(body))
                    return
                if path == "/api/projection":
                    self._send_json(200, backend.projection(body))
                    return
                if path == "/api/neighbors":
                    self._send_json(200, backend.neighbors(body))
                    return
                if path == "/api/compare_runs":
                    self._send_json(200, backend.compare_runs_api(body))
                    return
                if path == "/api/compare_probe":
                    self._send_json(200, backend.compare_probe_api(body))
                    return
                if path == "/api/compare_multi":
                    self._send_json(200, backend.compare_multi_api(body))
                    return
                if path == "/api/compare_multi_probe":
                    self._send_json(200, backend.compare_multi_probe_api(body))
                    return
                if path == "/api/robustness":
                    self._send_json(200, backend.robustness_api(body))
                    return
                if path == "/api/factors":
                    self._send_json(200, backend.factors_api(body))
                    return
                if path == "/api/compare_multi_robustness":
                    self._send_json(200, backend.compare_multi_robustness_api(body))
                    return
                if path == "/api/compare_multi_factors":
                    self._send_json(200, backend.compare_multi_factors_api(body))
                    return
                if path == "/api/attention":
                    self._send_json(200, backend.attention(body))
                    return
                if path == "/api/planning/export_gif":
                    gif_bytes, fname = backend.planning_export_gif(body)
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/gif")
                        self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                        self.send_header("Content-Length", str(len(gif_bytes)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(gif_bytes)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    return
                if path == "/api/report":
                    self._send_json(200, backend.report_api(body))
                    return
                self._send_json(404, {"error": f"Not found: {path}"})
            except (KeyError, FileNotFoundError) as err:
                self._send_json(404, {"error": str(err)})
            except (ValueError, json.JSONDecodeError) as err:
                self._send_json(400, {"error": str(err)})
            except Exception as err:
                self._send_json(500, {"error": str(err)})

    return Handler


def _build_run_entries(
    run_dir: str | Path | RunStore | None = None,
    *,
    compare_dir: str | Path | RunStore | Sequence[str | Path | RunStore] | None = None,
    runs: Mapping[str, str | Path | RunStore] | Sequence[tuple[str, str | Path | RunStore]] | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
) -> list[RunEntry]:
    if runs is not None:
        items = list(runs.items()) if isinstance(runs, Mapping) else list(runs)
        entries: list[RunEntry] = []
        for idx, (label, target) in enumerate(items):
            store = _coerce_store(target)
            entries.append(RunEntry(id=f"run_{idx}", label=str(label), store=store))
        return entries

    if run_dir is None:
        raise ValueError("Provide run_dir or runs")
    primary = _coerce_store(run_dir)
    meta_a = primary.read_meta()
    entries = [
        RunEntry(id="run_0", label=label_a or meta_a.get("name", primary.root.name), store=primary)
    ]
    if compare_dir is not None:
        extras = (
            list(compare_dir)
            if isinstance(compare_dir, (list, tuple))
            else [compare_dir]
        )
        for i, item in enumerate(extras, start=1):
            st = _coerce_store(item)
            m = st.read_meta()
            lbl = label_b if (i == 1 and label_b) else m.get("name", st.root.name)
            entries.append(RunEntry(id=f"run_{i}", label=lbl, store=st))
    return entries


def create_server(
    run_dir: str | Path | RunStore | None = None,
    *,
    compare_dir: str | Path | RunStore | Sequence[str | Path | RunStore] | None = None,
    runs: Mapping[str, str | Path | RunStore] | Sequence[tuple[str, str | Path | RunStore]] | None = None,
    title: str | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    group_col: str | None = None,
    state_col: str | Sequence[str] | None = None,
    planning_dir: str | Path | Sequence[str | Path | tuple[str | None, str | Path]] | None = None,
) -> tuple[ThreadingHTTPServer, ObservatoryBackend]:
    if run_dir is None and runs is None:
        entries: list[RunEntry] = []
    else:
        entries = _build_run_entries(
            run_dir,
            compare_dir=compare_dir,
            runs=runs,
            label_a=label_a,
            label_b=label_b,
        )
    backend = ObservatoryBackend(
        runs=entries if entries else None,
        title=title,
        group_col=group_col,
        state_col=state_col,
        planning_dir=planning_dir,
    )
    server = ThreadingHTTPServer((host, int(port)), make_handler(backend))
    return server, backend


def serve(
    run_dir: str | Path | RunStore | None = None,
    *,
    compare_dir: str | Path | RunStore | Sequence[str | Path | RunStore] | None = None,
    runs: Mapping[str, str | Path | RunStore] | Sequence[tuple[str, str | Path | RunStore]] | None = None,
    title: str | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    group_col: str | None = None,
    state_col: str | Sequence[str] | None = None,
    planning_dir: str | Path | Sequence[str | Path | tuple[str | None, str | Path]] | None = None,
) -> None:
    """Start the local latentlab observatory HTTP server (single run, N-way comparison, or planning)."""
    server, backend = create_server(
        run_dir,
        compare_dir=compare_dir,
        runs=runs,
        title=title,
        label_a=label_a,
        label_b=label_b,
        host=host,
        port=port,
        group_col=group_col,
        state_col=state_col,
        planning_dir=planning_dir,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    names = " vs ".join(e.label for e in backend.runs) if backend.runs else "Planning Observatory"
    print(f"latentlab observatory serving [{names}] at {url}", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
