from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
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
    layer_geometry,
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

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 16 * 1024 * 1024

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


class PayloadTooLargeError(ValueError):
    """Raised when a request body exceeds MAX_BODY_BYTES (HTTP 413)."""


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
    if isinstance(item, RunStore):
        return item
    p = Path(item).expanduser().resolve()
    if p.is_file() and (p.suffix == ".zip" or p.name.endswith(".llab.zip")):
        from latentlab.experiment import unpack_bundle

        p = unpack_bundle(p)
    return RunStore(p)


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
        else:
            entries = []

        self.planning_store: PlanningStore | MultiPlanningStore | None = None
        if planning_dir is not None:
            self.planning_store = open_planning_store(planning_dir)
        else:
            # 1) First check embedded <run>/planning/index.json inside loaded Experiments
            embedded_plans: list[tuple[str | None, Path]] = []
            for e in entries:
                ep_idx = e.store.planning_dir / "index.json"
                if ep_idx.exists():
                    embedded_plans.append((e.label if len(entries) > 1 else None, e.store.planning_dir))
            if embedded_plans:
                self.planning_store = (
                    open_planning_store(embedded_plans[0][1])
                    if len(embedded_plans) == 1 and embedded_plans[0][0] is None
                    else open_planning_store(embedded_plans)
                )
            else:
                env_plan = os.environ.get("LATENTLAB_PLANNING_DIR") or os.environ.get("FVP_PLANNING_DIR")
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

        if not entries and self.planning_store is None:
            raise ValueError("Either store, runs, or planning_dir must be provided")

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
        self._evolution_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._max_cache = int(max_cache_entries)

    def _get_entry(self, run_id: str | None = None) -> RunEntry:
        if not self.runs:
            raise KeyError("No RunStore loaded")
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
            "roles": dict(meta.get("roles") or {}),
            "num_samples": int(meta.get("num_samples", 0)),
            "steps": [int(s) for s in meta.get("steps", [])],
            "dynamics_steps": entry.store.list_dynamics_steps(),
            "has_dynamics": bool(entry.store.list_dynamics_steps()),
            "has_planning": (entry.store.planning_dir / "index.json").exists(),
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
                "roles": {},
                "dynamics_steps": [],
                "has_dynamics": False,
                "has_planning": self.planning_store is not None,
            }
        entry = self._get_entry(run_id)
        meta = entry.store.read_meta()
        all_runs = [self._entry_meta_dict(e) for e in self.runs]
        compare_info = all_runs[1] if len(all_runs) >= 2 else None
        dyn_steps = entry.store.list_dynamics_steps()
        return {
            "version": meta.get("version", 2),
            "run_id": entry.id,
            "name": meta.get("name", entry.store.root.name),
            "label": entry.label,
            "title": self.title,
            "root": str(entry.store.root),
            "model": meta.get("model", {}),
            "roles": dict(meta.get("roles") or {}),
            "num_samples": int(meta.get("num_samples", 0)),
            "has_images": bool(meta.get("has_images", False)),
            "has_texts": bool(meta.get("has_texts", False)),
            "metadata_columns": list(meta.get("metadata_columns", [])),
            "metadata": meta.get("metadata", {}),
            "texts": meta.get("texts", []),
            "steps": [int(s) for s in meta.get("steps", [])],
            "dynamics_steps": dyn_steps,
            "has_dynamics": bool(dyn_steps) or any(r["has_dynamics"] for r in all_runs),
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

    def planning_retrieve_steps(self, body: dict[str, Any]) -> dict[str, Any]:
        """Retrieve nearest real observed frame for each 2D/3D PCA step point."""
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        task = body.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        pts_raw = body.get("pts")
        if not isinstance(pts_raw, list):
            raise ValueError("pts must be a list of 2D or 3D coordinates")
        pts: list[list[float]] = []
        for i, p in enumerate(pts_raw):
            if not isinstance(p, (list, tuple)) or len(p) not in (2, 3):
                raise ValueError(f"pts[{i}] must be a 2D or 3D coordinate")
            try:
                vals = [float(v) for v in p]
            except (TypeError, ValueError):
                raise ValueError(f"pts[{i}] must contain numeric coordinates") from None
            if not all(bool(np.isfinite(v)) for v in vals):
                raise ValueError(f"pts[{i}] must contain finite coordinates")
            if len(vals) == 2:
                vals.append(0.0)
            pts.append(vals)
        store = self._require_planning()
        steps = store.retrieve_trajectory_steps(task, pts) if pts else []
        return {"task": task, "steps": steps}

    def planning_bg_binary(self, task: str) -> tuple[bytes, tuple[int, int]]:
        """Return compact little-endian float32 bytes for a task's 3D PCA background cloud."""
        pca = self.planning_pca(task)
        bg = np.asarray(pca.get("bg_3d") or [], dtype="<f4")
        if bg.ndim != 2 or bg.shape[1] != 3:
            bg = np.zeros((0, 3), dtype="<f4")
        bg = np.ascontiguousarray(bg, dtype="<f4")
        return bg.tobytes(), (int(bg.shape[0]), 3)

    def dynamics_summary(
        self, run_id: str | None = None, step: int | None = None
    ) -> dict[str, Any]:
        entry = self._get_entry(run_id)
        summary = entry.store.read_dynamics_summary(step)
        return {
            "run_id": entry.id,
            "label": entry.label,
            "available_steps": entry.store.list_dynamics_steps(),
            **summary,
        }

    def dynamics_projection(self, body: dict[str, Any]) -> dict[str, Any]:
        """Shared-PCA 2D/3D projection of anchor/true/predicted horizons + high-D pair metrics."""
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
        entry = self._get_entry(body.get("run_id"))
        step_raw = body.get("step")
        step = _strict_int(step_raw, "step") if step_raw is not None else None
        dims = _strict_int(body.get("dims", 2), "dims")
        if dims not in (2, 3):
            raise ValueError("dims must be 2 or 3")
        max_points = _strict_int(body.get("max_points", 400), "max_points")
        max_points = int(min(1000, max(16, max_points)))
        left_key = str(body.get("left_key") or "real:1")
        right_key = str(body.get("right_key") or "pred:1")

        norm = entry.store.load_rollout_arrays(step)
        z_anchor = np.asarray(norm["z_anchor"], dtype=np.float64)
        z_true_h = np.asarray(norm["z_true_h"], dtype=np.float64)
        z_pred_h = np.asarray(norm["z_pred_h"], dtype=np.float64)
        ep_ids = np.asarray(norm["episode_ids"])
        H = int(norm["horizon"])
        D = int(norm["dim"])
        M = int(z_anchor.shape[0])

        if M > max_points:
            idx = np.linspace(0, M - 1, max_points, dtype=int)
        else:
            idx = np.arange(M, dtype=int)
        n = int(idx.shape[0])

        mu = z_anchor.mean(axis=0)
        Z = z_anchor[idx] - mu
        k = min(dims, D)
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        V = np.asarray(Vt[:k], dtype=np.float64)
        if k < dims:
            V = np.vstack([V, np.zeros((dims - k, D), dtype=np.float64)])

        def _proj(mat: np.ndarray) -> np.ndarray:
            return (np.asarray(mat, dtype=np.float64) - mu) @ V.T

        def _l2(mat: np.ndarray) -> list[float]:
            vals = np.linalg.norm(np.asarray(mat, dtype=np.float64), axis=1)
            return [float(v) if np.isfinite(v) else None for v in vals]

        def _drift(a: np.ndarray, b: np.ndarray) -> list[float | None]:
            vals = np.linalg.norm(
                np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64), axis=1
            ) / rms
            return [float(v) if np.isfinite(v) else None for v in vals]

        rms = float(np.sqrt(np.mean(np.sum((z_anchor - mu) ** 2, axis=1))))
        if not np.isfinite(rms) or rms <= 1e-12:
            rms = 1.0

        anchor_sub = z_anchor[idx]
        raw_by_key: dict[str, np.ndarray] = {"real:0": anchor_sub}
        states: dict[str, Any] = {
            "real:0": {
                "label": "Real z_t (h=0)",
                "coords": _proj(anchor_sub).tolist(),
                "norms": _l2(anchor_sub),
                "drift_norm": [0.0] * n,
            }
        }
        for h in range(1, H + 1):
            true_raw = z_true_h[idx, h - 1]
            finite_true = np.isfinite(true_raw).all(axis=1)
            true_fallback = np.where(finite_true[:, None], true_raw, anchor_sub)
            raw_by_key[f"real:{h}"] = true_fallback
            states[f"real:{h}"] = {
                "label": f"Real z_t+{h} (h={h})",
                "coords": _proj(true_fallback).tolist(),
                "norms": _l2(true_fallback),
                "drift_norm": [0.0] * n,
                "valid": [bool(v) for v in finite_true],
            }
            pred_raw = z_pred_h[idx, h - 1]
            raw_by_key[f"pred:{h}"] = pred_raw
            states[f"pred:{h}"] = {
                "label": f"Pred z_t+{h} (h={h})",
                "coords": _proj(pred_raw).tolist(),
                "norms": _l2(pred_raw),
                "drift_norm": _drift(true_fallback, pred_raw),
            }

        available_keys = ["real:0"]
        for h in range(1, H + 1):
            available_keys.append(f"real:{h}")
            available_keys.append(f"pred:{h}")
        if left_key not in states:
            left_key = "real:1" if "real:1" in states else left_key
        if right_key not in states:
            right_key = "pred:1" if "pred:1" in states else right_key

        L_all = np.asarray(raw_by_key[left_key], dtype=np.float64)
        R_all = np.asarray(raw_by_key[right_key], dtype=np.float64)
        finite = np.isfinite(L_all).all(axis=1) & np.isfinite(R_all).all(axis=1)
        Lf = L_all[finite]
        Rf = R_all[finite]
        n_f = int(Lf.shape[0])

        pair_metrics: dict[str, Any] = {
            "n_finite": n_f,
            "unbiased_cka": None,
            "directional": None,
            "knn_overlap": None,
            "trustworthiness": None,
            "continuity": None,
            "drift_norm": 0.0,
            "p90_drift_norm": 0.0,
            "cosine_centered": 0.0,
            "rank_left": None,
            "rank_right": None,
            "variance_ratio": None,
        }
        if n_f > 0:
            disp_f = np.linalg.norm(Rf - Lf, axis=1) / rms
            pair_metrics["drift_norm"] = float(np.mean(disp_f))
            pair_metrics["p90_drift_norm"] = float(np.percentile(disp_f, 90))
            Lc, Rc = Lf - mu, Rf - mu
            ln = np.linalg.norm(Lc, axis=1)
            rn = np.linalg.norm(Rc, axis=1)
            denom = ln * rn
            cos = np.zeros(n_f, dtype=np.float64)
            ok = denom > 1e-12
            cos[ok] = np.sum(Lc[ok] * Rc[ok], axis=1) / denom[ok]
            pair_metrics["cosine_centered"] = float(np.mean(cos))
            if n_f >= 4:
                pair_metrics["unbiased_cka"] = unbiased_linear_cka(Lf, Rf)
            if n_f >= 3:
                dire = directional_analysis(Lf, Rf)
                per_sample = dire.pop("per_sample_hidden_error", None)
                if per_sample is not None:
                    finite_ps = [float(v) for v in per_sample if v is not None and np.isfinite(v)]
                    dire["mean_per_sample_hidden_error"] = (
                        float(np.mean(finite_ps)) if finite_ps else None
                    )
                pair_metrics["directional"] = dire
            if n_f >= 3:
                nb = neighborhood_preservation(Lf, Rf, k=min(10, max(2, n - 2)))
                nb.pop("per_sample_distortion", None)
                pair_metrics["knn_overlap"] = nb.get("knn_overlap")
                pair_metrics["trustworthiness"] = nb.get("trustworthiness")
                pair_metrics["continuity"] = nb.get("continuity")
            pair_metrics["rank_left"] = layer_geometry(Lf).get("effective_rank")
            pair_metrics["rank_right"] = layer_geometry(Rf).get("effective_rank")
            if n_f >= 2:
                tr_r = float(np.sum((Rf - Rf.mean(axis=0)) ** 2) / (n_f - 1))
                tr_l = float(np.sum((Lf - Lf.mean(axis=0)) ** 2) / (n_f - 1))
                pair_metrics["variance_ratio"] = tr_r / max(tr_l, 1e-12)

        disp_all = np.linalg.norm(R_all - L_all, axis=1) / rms
        per_sample_displacement: list[float | None] = [
            round(float(v), 4) if np.isfinite(v) else None for v in disp_all
        ]
        ep_sub = ep_ids[idx]
        order = np.argsort(-np.where(np.isfinite(disp_all), disp_all, -np.inf))
        top_movers: list[dict[str, Any]] = []
        for i in order:
            if not np.isfinite(disp_all[i]):
                continue
            row_i = int(i)
            ep_val = ep_sub[row_i]
            top_movers.append(
                {
                    "row": row_i,
                    "displacement": round(float(disp_all[row_i]), 4),
                    "episode": int(ep_val) if isinstance(ep_val, (int, np.integer)) else str(ep_val),
                }
            )
            if len(top_movers) >= 8:
                break

        pair_metrics["per_sample_displacement"] = per_sample_displacement
        pair_metrics["top_movers"] = top_movers

        return {
            "run_id": entry.id,
            "label": entry.label,
            "step": int(norm["step"]),
            "horizon": H,
            "dim": D,
            "dims": dims,
            "n": n,
            "episode_ids": ep_sub.tolist(),
            "left_key": left_key,
            "right_key": right_key,
            "available_keys": available_keys,
            "states": states,
            "pair_metrics": pair_metrics,
        }

    def planner_attribution(
        self,
        run_id: str | None = None,
        task: str | None = None,
        max_episodes: int = 80,
    ) -> dict[str, Any]:
        """Compute 4-axis planner failure attribution across mounted planning episodes."""
        from latentlab.metrics.attribution import attribute_planner_failures

        store = self._require_planning()
        cat = store.catalog()
        episodes: list[dict[str, Any]] = []
        for t in cat.get("tasks", []):
            tid = str(t.get("id", ""))
            if task and tid != task:
                continue
            for bench in t.get("benchmarks", []):
                bid = str(bench.get("id", ""))
                for ep_meta in bench.get("episodes", []):
                    if len(episodes) >= max_episodes:
                        break
                    ep_idx = int(ep_meta.get("ep_idx", ep_meta.get("episode_id", 0)))
                    planners = ep_meta.get("planners") or [p["id"] for p in t.get("planners", [])]
                    for pl in planners:
                        if len(episodes) >= max_episodes:
                            break
                        try:
                            ep_doc = store.load_episode(tid, bid, ep_idx, str(pl))
                            ep_doc.setdefault("task", tid)
                            ep_doc.setdefault("benchmark", bid)
                            ep_doc.setdefault("episode_id", ep_idx)
                            ep_doc.setdefault("planner", str(pl))
                            episodes.append(ep_doc)
                        except FileNotFoundError:
                            continue

        enc_summary = None
        dyn_summary = None
        if self.runs:
            entry = self._get_entry(run_id)
            steps = entry.store.list_steps()
            if steps:
                try:
                    enc_summary = entry.store.read_step_summary(steps[-1])
                except Exception:
                    enc_summary = None
            if entry.store.list_dynamics_steps():
                try:
                    dyn_summary = entry.store.read_dynamics_summary()
                except Exception:
                    dyn_summary = None

        return attribute_planner_failures(
            episodes,
            dynamics_summary=dyn_summary,
            encoder_summary=enc_summary,
        )

    def unified_summary(self) -> dict[str, Any]:
        """Unified landing payload combining Encoder, Dynamics, and Planner Attribution KPIs."""
        rows: list[dict[str, Any]] = []
        all_anomalies: list[dict[str, Any]] = []
        for entry in self.runs:
            meta = entry.store.read_meta()
            steps = entry.store.list_steps()
            enc_kpis: dict[str, Any] = {}
            roles = dict(meta.get("roles") or {})
            if steps:
                try:
                    s = entry.store.read_step_summary(steps[-1])
                    ref = s.get("ref_layer")
                    g_ref = (s.get("geometry") or {}).get(ref, {}) if ref else {}
                    dire = s.get("directional_vs_ref") or {}
                    max_hid = max(
                        (float(v.get("hidden_variance_fraction", 0.0)) for v in dire.values() if isinstance(v, Mapping)),
                        default=0.0,
                    )
                    enc_kpis = {
                        "step": steps[-1],
                        "num_layers": len(s.get("layers", [])),
                        "ref_layer": ref,
                        "effective_rank": g_ref.get("effective_rank"),
                        "effective_rank_ratio": g_ref.get("effective_rank_ratio"),
                        "anisotropy": g_ref.get("anisotropy_raw") if g_ref.get("anisotropy_raw") is not None else g_ref.get("anisotropy_centered"),
                        "anisotropy_centered": g_ref.get("anisotropy_centered"),
                        "offdiag_corr_rms": g_ref.get("offdiag_corr_rms"),
                        "max_hidden_var": round(max_hid, 4),
                        "anomaly_count": len(s.get("anomalies", [])),
                    }
                    for a in s.get("anomalies", [])[:4]:
                        all_anomalies.append({"run": entry.label, "source": "encoder", **a})
                except Exception:
                    pass

            dyn_kpis: dict[str, Any] = {}
            if entry.store.list_dynamics_steps():
                try:
                    ds = entry.store.read_dynamics_summary()
                    dyn_kpis = dict(ds.get("kpis") or {})
                    dyn_kpis["horizon"] = ds.get("horizon")
                    for a in ds.get("anomalies", [])[:4]:
                        all_anomalies.append({"run": entry.label, "source": "dynamics", **a})
                except Exception:
                    pass

            rows.append(
                {
                    "id": entry.id,
                    "label": entry.label,
                    "roles": roles,
                    "encoder": enc_kpis,
                    "dynamics": dyn_kpis,
                }
            )

        attribution = None
        if self.planning_store is not None:
            try:
                attribution = self.planner_attribution()
            except Exception:
                attribution = None

        return {
            "title": self.title or (self.runs[0].label if self.runs else "LatentLab World-Model Observatory"),
            "has_runs": bool(self.runs),
            "has_dynamics": any(bool(r["dynamics"]) for r in rows),
            "has_planning": self.planning_store is not None,
            "runs": rows,
            "attribution": attribution,
            "anomalies": all_anomalies[:16],
        }

    def export_latex_table(self) -> dict[str, str]:
        """Generate a publication-ready LaTeX booktabs table + Markdown summary of loaded runs."""
        summ = self.unified_summary()
        runs = summ.get("runs") or []

        def _f(v: Any, digits: int = 2) -> str:
            if v is None:
                return "--"
            try:
                return f"{float(v):.{digits}f}"
            except (TypeError, ValueError):
                return str(v)

        has_dyn = summ.get("has_dynamics", False)
        cols = ["Run", "Eff. Rank", "Rank Ratio", "Anisotropy", "Max Hidden"]
        if has_dyn:
            cols += ["Drift@1", "Drift@H", "Beats Pers."]

        tex_lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            f"\\begin{{tabular}}{{l{'r' * (len(cols) - 1)}}}",
            "\\toprule",
            " & ".join(cols) + " \\\\",
            "\\midrule",
        ]
        md_lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |",
        ]
        for r in runs:
            e = r.get("encoder") or {}
            d = r.get("dynamics") or {}
            vals = [
                str(r["label"]).replace("_", "\\_"),
                _f(e.get("effective_rank"), 1),
                _f(e.get("effective_rank_ratio"), 2),
                _f(e.get("anisotropy"), 2),
                _f(e.get("max_hidden_var"), 2),
            ]
            md_vals = [
                str(r["label"]),
                _f(e.get("effective_rank"), 1),
                _f(e.get("effective_rank_ratio"), 2),
                _f(e.get("anisotropy"), 2),
                _f(e.get("max_hidden_var"), 2),
            ]
            if has_dyn:
                vals += [
                    _f(d.get("drift_h1"), 2),
                    _f(d.get("drift_h_end"), 2),
                    str(d.get("beats_persistence_until_h", "--")),
                ]
                md_vals += [
                    _f(d.get("drift_h1"), 2),
                    _f(d.get("drift_h_end"), 2),
                    str(d.get("beats_persistence_until_h", "--")),
                ]
            tex_lines.append(" & ".join(vals) + " \\\\")
            md_lines.append("| " + " | ".join(md_vals) + " |")

        tex_lines += [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{LatentLab diagnostic comparison ({summ['title']}).}}",
            "\\label{tab:latentlab_summary}",
            "\\end{table}",
        ]
        return {"latex": "\n".join(tex_lines), "markdown": "\n".join(md_lines)}

    def evolution(self, run_id: str | None = None) -> dict[str, Any]:
        entry = self._get_entry(run_id)
        meta = entry.store.read_meta()
        try:
            st = entry.store.run_path.stat()
            mtime_ns: int | None = st.st_mtime_ns
            size: int | None = st.st_size
        except OSError:
            mtime_ns, size = None, None
        try:
            steps_key = tuple(int(s) for s in meta.get("steps", []))
        except (TypeError, ValueError):
            steps_key = ()
        cache_key = (
            entry.id,
            mtime_ns,
            size,
            meta.get("updated_at"),
            steps_key,
        )
        with self._lock:
            cached = self._evolution_cache.get(cache_key)
            if cached is not None:
                self._evolution_cache.move_to_end(cache_key)
                return cached
        result = entry.store.training_evolution()
        with self._lock:
            self._cache_put(self._evolution_cache, cache_key, result)
        return result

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
        if not self.runs:
            raise KeyError("No RunStore loaded")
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
            if length < 0:
                raise ValueError("Content-Length must be non-negative")
            if length > MAX_BODY_BYTES:
                raise PayloadTooLargeError(
                    f"Request body too large: {length} bytes exceeds {MAX_BODY_BYTES}"
                )
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")
            return data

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
                if any(
                    path.startswith(prefix)
                    for prefix in ("/styles/", "/core/", "/charts/", "/views/", "/vendor/")
                ):
                    rel = path.lstrip("/")
                    asset = (WEB_DIR / rel).resolve()
                    web_root = WEB_DIR.resolve()
                    if not str(asset).startswith(str(web_root)) or not asset.is_file():
                        self._send_json(404, {"error": f"Missing static asset: {rel}"})
                        return
                    ext = asset.suffix.lower()
                    ctype = (
                        "text/css; charset=utf-8"
                        if ext == ".css"
                        else "text/javascript; charset=utf-8"
                        if ext == ".js"
                        else "image/svg+xml"
                        if ext == ".svg"
                        else "application/octet-stream"
                    )
                    self._send_bytes(200, ctype, asset.read_bytes())
                    return
                if path == "/api/run":
                    self._send_json(200, backend.run_info(run_id))
                    return
                if path == "/api/summary":
                    self._send_json(200, backend.unified_summary())
                    return
                if path == "/api/dynamics":
                    step_q = qs.get("step", [None])[0]
                    step_i = int(step_q) if step_q is not None and step_q != "" else None
                    self._send_json(200, backend.dynamics_summary(run_id=run_id, step=step_i))
                    return
                if path == "/api/attribution":
                    task_q = qs.get("task", [None])[0] or None
                    self._send_json(200, backend.planner_attribution(run_id=run_id, task=task_q))
                    return
                if path == "/api/export/latex":
                    self._send_json(200, backend.export_latex_table())
                    return
                if path.startswith("/api/bin/planning/bg/"):
                    task = path[len("/api/bin/planning/bg/") :]
                    raw_bytes, shape = backend.planning_bg_binary(task)
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("X-LatentLab-Shape", f"{shape[0]},{shape[1]}")
                        self.send_header("Content-Length", str(len(raw_bytes)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(raw_bytes)
                    except (BrokenPipeError, ConnectionResetError):
                        return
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
                logger.exception("Unhandled error on %s %s", self.command, path)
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
                if path == "/api/dynamics/projection":
                    self._send_json(200, backend.dynamics_projection(body))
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
                if path == "/api/planning/retrieve_steps":
                    self._send_json(200, backend.planning_retrieve_steps(body))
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
            except PayloadTooLargeError as err:
                self._send_json(413, {"error": str(err)})
            except (ValueError, json.JSONDecodeError) as err:
                self._send_json(400, {"error": str(err)})
            except Exception as err:
                logger.exception("Unhandled error on %s %s", self.command, path)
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
