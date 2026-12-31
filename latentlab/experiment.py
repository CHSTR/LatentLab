"""Unified World-Model Experiment SDK (Layer 0 agnostic logger + Layer 1 WorldModelAdapter + bundle packing)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Iterator, Mapping, Sequence
import zipfile

import numpy as np
from PIL import Image

from latentlab.metrics.attribution import attribute_planner_failures, nearest_real_frame_index
from latentlab.schema.planning import PlanDecision, PlanEpisode, PlanStep
from latentlab.store import RunStore, _atomic_save_jpeg, _atomic_write_json, _normalize_image_uint8, _to_json_value


def _safe_seg(s: str, default: str = "default") -> str:
    clean = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s or "").strip())
    return clean.strip("._") or default


def _fit_pca3(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Return (mean [D], components [3, D], explained_var_ratio [3])."""
    X = np.asarray(Z, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("Need 2D array to fit PCA")
    N, D = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    if N < 2:
        comps = np.zeros((3, D), dtype=np.float64)
        for i in range(min(3, D)):
            comps[i, i] = 1.0
        return mu, comps, [1.0, 0.0, 0.0]
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    var = (s ** 2) / max(N - 1, 1)
    tot = float(var.sum()) or 1.0
    k = min(3, vt.shape[0])
    comps = np.zeros((3, D), dtype=np.float64)
    comps[:k, :] = vt[:k, :]
    evr = [float(var[i] / tot) if i < k else 0.0 for i in range(3)]
    return mu, comps, evr


def _project_pca3(Z: np.ndarray, mu: np.ndarray, comps: np.ndarray) -> np.ndarray:
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim == 1:
        return (arr - mu) @ comps.T
    return (arr - mu[None, :]) @ comps.T


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        return np.asarray(x.numpy())
    return np.asarray(x)


class EpisodeRecorder:
    """Context-managed recorder for a single planner-agnostic World-Model episode."""

    def __init__(
        self,
        experiment: "Experiment",
        *,
        task: str,
        episode_id: int,
        planner: str,
        planner_label: str | None = None,
        benchmark: str = "default",
        success: bool | None = None,
        total_return: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._exp = experiment
        self.task = _safe_seg(task, "default")
        self.task_label = str(task)
        self.episode_id = int(episode_id)
        self.planner = _safe_seg(planner, "planner")
        self.planner_label = str(planner_label or planner)
        self.benchmark = _safe_seg(benchmark, "default")
        self.success = success
        self.total_return = total_return
        self.metadata = dict(metadata or {})
        self.steps: list[PlanStep] = []

    def log_step(
        self,
        t: int,
        z_real: Any,
        *,
        z_goal: Any = None,
        z_imag: Any = None,
        action: Any = None,
        value: float | None = None,
        reward: float | None = None,
        goal_dist: float | None = None,
        obs_image: Any = None,
        imagined_image: Any = None,
        replan: PlanDecision | None = None,
        state: Mapping[str, Any] | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        self.steps.append(
            PlanStep(
                t=int(t),
                z_real=_to_numpy(z_real).astype(np.float32).ravel(),
                z_goal=_to_numpy(z_goal).astype(np.float32).ravel() if z_goal is not None else None,
                z_imag=_to_numpy(z_imag).astype(np.float32).ravel() if z_imag is not None else None,
                action=_to_numpy(action).astype(np.float32).ravel() if action is not None else None,
                value=float(value) if value is not None else None,
                reward=float(reward) if reward is not None else None,
                goal_dist=float(goal_dist) if goal_dist is not None else None,
                obs_image=obs_image,
                imagined_image=imagined_image,
                replan=replan,
                state=dict(state or {}),
                extras=dict(extras or {}),
            )
        )

    def set_outcome(
        self,
        *,
        success: bool | None = None,
        total_return: float | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        if success is not None:
            self.success = bool(success)
        if total_return is not None:
            self.total_return = float(total_return)
        if extras:
            self.metadata.update(extras)

    def finalize(self) -> Path:
        return self._exp._write_plan_episode(self)


class Experiment:
    """Unified World-Model experiment store (Encoder multi-taps + Dynamics rollouts + Generic Planner)."""

    def __init__(
        self,
        root: str | Path,
        *,
        name: str | None = None,
        model_info: dict[str, Any] | None = None,
    ) -> None:
        self.store = RunStore(root, name=name, model_info=model_info)
        self.root = self.store.root

    def log_representations(
        self,
        step: int,
        taps: Mapping[str, Any],
        *,
        roles: Mapping[str, str] | None = None,
        layer_order: Sequence[str] | None = None,
        metadata: Mapping[str, Sequence[Any]] | None = None,
        images: Any = None,
        texts: Sequence[str] | None = None,
        scalars: Mapping[str, float] | None = None,
        ref_layer: str | None = None,
        tokens: Mapping[str, Any] | None = None,
        attention: Mapping[str, Any] | None = None,
        compute: str = "deferred",
    ) -> dict[str, Any]:
        """Layer-0 framework-agnostic logger for multi-tap encoder/predictor representations."""
        arrays = {str(k): _to_numpy(v).astype(np.float32) for k, v in taps.items()}
        # Auto-pool 3D [N, T, D] or 4D [N, C, H, W] arrays if caller passes raw tensors
        pooled: dict[str, np.ndarray] = {}
        raw_tokens: dict[str, np.ndarray] = dict(tokens or {})
        for name, arr in arrays.items():
            if arr.ndim == 2:
                pooled[name] = arr
            elif arr.ndim == 3:
                pooled[name] = arr.mean(axis=1)
                raw_tokens.setdefault(name, arr)
            elif arr.ndim == 4:
                pooled[name] = arr.mean(axis=(2, 3))
            else:
                pooled[name] = arr.reshape(arr.shape[0], -1)

        order = list(layer_order) if layer_order is not None else list(pooled.keys())
        n_samples = int(pooled[order[0]].shape[0])
        if metadata is not None or images is not None or texts is not None:
            self.store.set_samples(n_samples, metadata=metadata, images=images, texts=texts)

        return self.store.log_step(
            step,
            pooled,
            layer_order=order,
            scalars=scalars,
            ref_layer=ref_layer,
            roles=roles,
            compute=compute,
            tokens=raw_tokens or None,
            attention={k: _to_numpy(v) for k, v in attention.items()} if attention else None,
        )

    def log_rollouts(
        self,
        step: int,
        z_real: Any,
        z_pred: Any,
        *,
        actions: Any = None,
        z_counterfactual: Any = None,
        states: Mapping[str, Any] | None = None,
        episode_ids: Any = None,
        task: str = "default",
        compute: str = "deferred",
    ) -> dict[str, Any]:
        """Log open-loop world-model rollouts for Dynamics diagnostics."""
        clean_states = {str(k): _to_numpy(v) for k, v in states.items()} if states else None
        return self.store.log_rollouts(
            step=step,
            z_real=_to_numpy(z_real),
            z_pred=_to_numpy(z_pred),
            actions=_to_numpy(actions) if actions is not None else None,
            z_counterfactual=_to_numpy(z_counterfactual) if z_counterfactual is not None else None,
            states=clean_states,
            episode_ids=_to_numpy(episode_ids) if episode_ids is not None else None,
            task=task,
            compute=compute,
        )

    @contextmanager
    def episode(
        self,
        *,
        task: str = "default",
        episode_id: int = 0,
        planner: str = "planner",
        planner_label: str | None = None,
        benchmark: str = "default",
        success: bool | None = None,
        total_return: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[EpisodeRecorder]:
        """Context manager to record a planner-agnostic World-Model episode."""
        rec = EpisodeRecorder(
            self,
            task=task,
            episode_id=episode_id,
            planner=planner,
            planner_label=planner_label,
            benchmark=benchmark,
            success=success,
            total_return=total_return,
            metadata=metadata,
        )
        yield rec
        rec.finalize()

    def _write_plan_episode(self, rec: EpisodeRecorder) -> Path:
        if not rec.steps:
            raise ValueError("Cannot finalize an empty planning episode")

        plan_root = self.store.planning_dir
        task_dir = plan_root / rec.task
        ep_dir = task_dir / "episodes"
        frames_dir = task_dir / "frames"
        ep_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)

        # Collect real latents & fit/reuse shared task PCA
        z_reals = np.stack([s.z_real for s in rec.steps], axis=0)
        dim = int(z_reals.shape[1])

        pca_path = task_dir / "pca.json"
        if pca_path.exists():
            pca_doc = json.loads(pca_path.read_text(encoding="utf-8"))
            mu = np.asarray(pca_doc["mean"], dtype=np.float64)
            comps = np.asarray(pca_doc["components"], dtype=np.float64)
            if mu.shape[0] != dim:
                mu, comps, evr = _fit_pca3(z_reals)
                pca_doc = None
        else:
            pca_doc = None

        if pca_doc is None:
            # Pool all candidate latents + real latents for informative initial 3D PCA
            pool_vecs = [z_reals]
            for s in rec.steps:
                if s.z_imag is not None and s.z_imag.shape[0] == dim:
                    pool_vecs.append(s.z_imag[None, :])
                if s.z_goal is not None and s.z_goal.shape[0] == dim:
                    pool_vecs.append(s.z_goal[None, :])
                if s.replan is not None:
                    cz, _, _ = s.replan.normalized_candidates()
                    if cz.shape[-1] == dim:
                        pool_vecs.append(cz.reshape(-1, dim))
            all_z = np.concatenate(pool_vecs, axis=0)
            mu, comps, evr = _fit_pca3(all_z)
            bg_3d = _project_pca3(all_z[: min(len(all_z), 1500)], mu, comps)
            pca_doc = {
                "schema": "world_model_v3",
                "version": 3,
                "task": rec.task,
                "dim": dim,
                "mean": np.round(mu, 6).tolist(),
                "components": np.round(comps, 6).tolist(),
                "explained_variance_ratio": [round(float(v), 5) for v in evr],
                "bg_3d": np.round(bg_3d, 4).tolist(),
            }
            _atomic_write_json(pca_path, pca_doc)
        else:
            # Append a subsample of new points to bg_3d up to 2000 pts
            existing_bg = pca_doc.get("bg_3d") or []
            if len(existing_bg) < 2000:
                new_pts = np.round(_project_pca3(z_reals, mu, comps), 4).tolist()
                pca_doc["bg_3d"] = (existing_bg + new_pts)[:2000]
                _atomic_write_json(pca_path, pca_doc)

        # Save optional observation / imagined frames & build real-frame bank for decoder-free retrieval
        obs_frame_names: list[str | None] = []
        has_any_imag = False
        prefix = f"{rec.benchmark}_ep{rec.episode_id}_{rec.planner}"
        for idx, s in enumerate(rec.steps):
            obs_fn: str | None = None
            if s.obs_image is not None:
                if isinstance(s.obs_image, str):
                    obs_fn = s.obs_image
                else:
                    obs_fn = f"{prefix}_t{s.t:04d}_real.jpg"
                    _atomic_save_jpeg(
                        Image.fromarray(_normalize_image_uint8(_to_numpy(s.obs_image))),
                        frames_dir / obs_fn,
                        quality=88,
                    )
            obs_frame_names.append(obs_fn)

        # Build frame records compatible with BOTH v3 schema and existing PlanningStore UI
        z_goal_ep = next((s.z_goal for s in rec.steps if s.z_goal is not None), None)
        goal_3d = np.round(_project_pca3(z_goal_ep, mu, comps), 4).tolist() if z_goal_ep is not None else None

        real_bank_indices = [i for i, fn in enumerate(obs_frame_names) if fn is not None]
        z_bank = z_reals[real_bank_indices] if real_bank_indices else None

        frames_out: list[dict[str, Any]] = []
        drifts: list[float] = []
        n_replans = 0
        for idx, s in enumerate(rec.steps):
            imag_fn: str | None = None
            nearest_real_fn: str | None = None
            nearest_real_sim: float | None = None
            if s.imagined_image is not None:
                has_any_imag = True
                if isinstance(s.imagined_image, str):
                    imag_fn = s.imagined_image
                else:
                    imag_fn = f"{prefix}_t{s.t:04d}_imag.jpg"
                    _atomic_save_jpeg(
                        Image.fromarray(_normalize_image_uint8(_to_numpy(s.imagined_image))),
                        frames_dir / imag_fn,
                        quality=88,
                    )
            elif s.z_imag is not None and z_bank is not None and z_bank.shape[0] > 0:
                nn = nearest_real_frame_index(s.z_imag, z_bank, center=True, k=1)
                if nn["indices"][0]:
                    bank_pos = nn["indices"][0][0]
                    nearest_real_fn = obs_frame_names[real_bank_indices[bank_pos]]
                    nearest_real_sim = round(float(nn["similarities"][0][0]), 4)

            z_real_3d = np.round(_project_pca3(s.z_real, mu, comps), 4).tolist()
            z_imag_3d = (
                np.round(_project_pca3(s.z_imag, mu, comps), 4).tolist()
                if s.z_imag is not None
                else None
            )
            drift = float(np.linalg.norm(s.z_imag - s.z_real)) if s.z_imag is not None else None
            if drift is not None:
                drifts.append(drift)

            cands_out: list[dict[str, Any]] = []
            replan_doc: dict[str, Any] | None = None
            is_replan = s.replan is not None
            mode_label = ""
            switched = False
            num_cands = 0
            if s.replan is not None:
                n_replans += 1
                cz, sc, chosen = s.replan.normalized_candidates()
                num_cands = int(cz.shape[0])
                mode_label = str(s.replan.mode_label or rec.planner)
                switched = bool(s.replan.switched)
                for k_i in range(cz.shape[0]):
                    pts_3d = np.round(_project_pca3(cz[k_i], mu, comps), 4).tolist()
                    cand_img_fn: str | None = None
                    if s.replan.candidates_images is not None and k_i < len(s.replan.candidates_images):
                        raw_ci = s.replan.candidates_images[k_i]
                        if isinstance(raw_ci, str):
                            cand_img_fn = raw_ci
                        elif raw_ci is not None:
                            cand_img_fn = f"{prefix}_t{s.t:04d}_c{k_i:02d}.jpg"
                            _atomic_save_jpeg(
                                Image.fromarray(_normalize_image_uint8(_to_numpy(raw_ci))),
                                frames_dir / cand_img_fn,
                                quality=85,
                            )
                    elif z_bank is not None and z_bank.shape[0] > 0:
                        nn_c = nearest_real_frame_index(cz[k_i, -1], z_bank, center=True, k=1)
                        if nn_c["indices"][0]:
                            cand_img_fn = obs_frame_names[real_bank_indices[nn_c["indices"][0][0]]]
                    cands_out.append(
                        {
                            "idx": k_i,
                            "pts_3d": pts_3d,
                            "z_end": np.round(cz[k_i, -1], 5).tolist(),
                            "score": round(float(sc[k_i]), 5),
                            "value": round(float(sc[k_i]), 5),
                            "chosen": k_i == chosen,
                            "is_mode0": s.replan.mode0_idx is not None and k_i == int(s.replan.mode0_idx),
                            "img": cand_img_fn,
                        }
                    )
                replan_doc = {
                    "chosen_idx": chosen,
                    "scores": [round(float(x), 5) for x in sc],
                    "mode_label": mode_label,
                    "mode0_idx": s.replan.mode0_idx,
                    "switched": switched,
                    "extras": {str(k): _to_json_value(v) for k, v in s.replan.extras.items()},
                }

            frames_out.append(
                {
                    "t": s.t,
                    "real_img": obs_frame_names[idx],
                    "imag_img": imag_fn,
                    "nearest_real_img": nearest_real_fn,
                    "nearest_real_sim": nearest_real_sim,
                    "z_real": np.round(s.z_real, 5).tolist(),
                    "z_imag": np.round(s.z_imag, 5).tolist() if s.z_imag is not None else None,
                    "z_3d": z_real_3d,
                    "z_imag_3d": z_imag_3d,
                    "goal_3d": goal_3d,
                    "value": round(float(s.value), 5) if s.value is not None else None,
                    "reward": round(float(s.reward), 5) if s.reward is not None else None,
                    "goal_dist": round(float(s.goal_dist), 5) if s.goal_dist is not None else None,
                    "drift": round(float(drift), 5) if drift is not None else None,
                    "action": np.round(s.action, 5).tolist() if s.action is not None else None,
                    "is_replan": is_replan,
                    "mode_label": mode_label,
                    "switched": switched,
                    "num_cands": num_cands,
                    "cands": cands_out,
                    "replan": replan_doc,
                    "state": {str(k): _to_json_value(v) for k, v in s.state.items()},
                    "extras": {str(k): _to_json_value(v) for k, v in s.extras.items()},
                }
            )

        total_ret = rec.total_return
        if total_ret is None:
            rews = [s.reward for s in rec.steps if s.reward is not None]
            if rews:
                total_ret = float(sum(rews))

        ep_doc = {
            "schema": "world_model_v3",
            "version": 3,
            "task": rec.task,
            "benchmark": rec.benchmark,
            "episode_id": rec.episode_id,
            "planner": rec.planner,
            "planner_label": rec.planner_label,
            "success": rec.success,
            "total_return": round(float(total_ret), 5) if total_ret is not None else None,
            "has_decoder_images": has_any_imag,
            "z_goal": np.round(z_goal_ep, 5).tolist() if z_goal_ep is not None else None,
            "goal_3d": goal_3d,
            "summary": {
                "task": rec.task,
                "planner": rec.planner,
                "planner_label": rec.planner_label,
                "success": rec.success,
                "total_return": round(float(total_ret), 5) if total_ret is not None else None,
                "num_steps": len(rec.steps),
                "num_replans": n_replans,
                "mean_drift": round(float(np.mean(drifts)), 5) if drifts else None,
                **{str(k): _to_json_value(v) for k, v in rec.metadata.items()},
            },
            "frames": frames_out,
        }

        ep_path = ep_dir / f"{rec.benchmark}_ep{rec.episode_id}_{rec.planner}.json"
        _atomic_write_json(ep_path, ep_doc)
        self._update_planning_index(rec, ep_doc)
        self.store._update_meta(lambda m: m.__setitem__("has_planning", True))
        return ep_path

    def _update_planning_index(self, rec: EpisodeRecorder, ep_doc: Mapping[str, Any]) -> None:
        index_path = self.store.planning_dir / "index.json"
        with self.store._lock():
            if index_path.exists():
                cat = json.loads(index_path.read_text(encoding="utf-8"))
            else:
                cat = {"schema": "world_model_v3", "version": 3, "tasks": []}

            tasks = list(cat.get("tasks", []))
            t_entry = next((t for t in tasks if t.get("id") == rec.task), None)
            if t_entry is None:
                t_entry = {
                    "id": rec.task,
                    "label": rec.task_label,
                    "planners": [],
                    "benchmarks": [],
                }
                tasks.append(t_entry)

            if not any(p.get("id") == rec.planner for p in t_entry["planners"]):
                t_entry["planners"].append({"id": rec.planner, "label": rec.planner_label})

            b_entry = next((b for b in t_entry["benchmarks"] if b.get("id") == rec.benchmark), None)
            if b_entry is None:
                b_entry = {"id": rec.benchmark, "label": rec.benchmark, "episodes": []}
                t_entry["benchmarks"].append(b_entry)

            ep_meta = {
                "ep_idx": rec.episode_id,
                "episode_id": rec.episode_id,
                "planners": sorted(
                    set(
                        (
                            next(
                                (
                                    e.get("planners", [])
                                    for e in b_entry["episodes"]
                                    if int(e.get("ep_idx", e.get("episode_id", -1))) == rec.episode_id
                                ),
                                [],
                            )
                        )
                        + [rec.planner]
                    )
                ),
                "success": ep_doc.get("success"),
                "num_steps": len(ep_doc.get("frames", [])),
            }
            replaced = False
            for i, e in enumerate(b_entry["episodes"]):
                if int(e.get("ep_idx", e.get("episode_id", -1))) == rec.episode_id:
                    b_entry["episodes"][i] = ep_meta
                    replaced = True
                    break
            if not replaced:
                b_entry["episodes"].append(ep_meta)
                b_entry["episodes"].sort(key=lambda e: int(e.get("ep_idx", 0)))

            cat["tasks"] = tasks
            _atomic_write_json(index_path, cat)

    def analyze(self, *, force: bool = False) -> dict[str, Any]:
        """Materialize all deferred encoder & dynamics summaries and planner attribution."""
        steps = self.store.analyze_all(force=force)
        attribution = self.compute_attribution()
        return {"analyzed_steps": steps, "attribution": attribution}

    def compute_attribution(self, *, step: int | None = None) -> dict[str, Any] | None:
        """Compute 4-axis planner failure attribution over all planning episodes in this experiment."""
        if not (self.store.planning_dir / "index.json").exists():
            return None
        ep_files = sorted(self.store.planning_dir.glob("*/episodes/*.json"))
        if not ep_files:
            return None
        episodes = [json.loads(p.read_text(encoding="utf-8")) for p in ep_files]
        enc_summary = None
        if self.store.list_steps():
            st = step if step is not None else self.store.list_steps()[-1]
            try:
                enc_summary = self.store.read_step_summary(st)
            except Exception:
                enc_summary = None
        dyn_summary = None
        if self.store.list_dynamics_steps():
            try:
                dyn_summary = self.store.read_dynamics_summary(step)
            except Exception:
                dyn_summary = None
        res = attribute_planner_failures(
            episodes,
            dynamics_summary=dyn_summary,
            encoder_summary=enc_summary,
        )
        _atomic_write_json(self.store.planning_dir / "attribution.json", res)
        return res


def open_experiment(
    root: str | Path,
    *,
    name: str | None = None,
    model_info: dict[str, Any] | None = None,
) -> Experiment:
    """Open or create a unified World-Model Experiment bundle."""
    return Experiment(root, name=name, model_info=model_info)


class WorldModelAdapter:
    """Minimal 2-to-4 method protocol connecting any World Model to LatentLab."""

    def encode(self, obs: Any) -> Any:
        raise NotImplementedError("Subclasses must implement encode(obs) -> z [B, D]")

    def predict(self, z: Any, actions: Any) -> Any:
        """Rollout z forward under action sequence [B, H, A] -> z_pred [B, H, D]."""
        return None

    def value(self, z: Any, z_goal: Any) -> Any:
        """Optional value/critic score V(z, z_goal) -> [B]."""
        return None

    def decode(self, z: Any) -> Any:
        """Optional pixel decoder D(z) -> images [B, H, W, 3] or None for decoder-free models."""
        return None


def evaluate_world_model(
    wm: WorldModelAdapter,
    episodes: Sequence[Mapping[str, Any]],
    *,
    output: str | Path,
    name: str | None = None,
    probe: Any | None = None,
    step: int = 0,
    horizon: int = 10,
    counterfactual_k: int = 4,
    task: str = "default",
    compute: str = "eager",
    seed: int = 0,
) -> Experiment:
    """End-to-end World-Model evaluation helper (Encoder multi-taps + Dynamics rollouts + counterfactuals).

    Each item in ``episodes`` is a dict with:
      - ``obs``: [T, ...] observations
      - ``actions``: [T, A] optional actions
      - ``states``: optional dict[str, [T, ...]] ground-truth states
      - ``images``: optional [T, H, W, 3] RGB thumbnails
    """
    exp = open_experiment(output, name=name)
    rng = np.random.default_rng(seed)

    all_obs_list = []
    all_images_list = []
    all_ep_ids = []
    all_t = []
    all_states_flat: dict[str, list[np.ndarray]] = {}

    z_real_eps = []
    actions_eps = []
    states_eps: dict[str, list[np.ndarray]] = {}

    for ep_idx, ep in enumerate(episodes):
        obs = ep["obs"]
        z_ep = _to_numpy(wm.encode(obs)).astype(np.float32)
        if z_ep.ndim > 2:
            z_ep = z_ep.reshape(z_ep.shape[0], -1)
        T = z_ep.shape[0]
        z_real_eps.append(z_ep)
        all_obs_list.append(obs)
        all_ep_ids.extend([ep_idx] * T)
        all_t.extend(range(T))
        if ep.get("images") is not None:
            all_images_list.append(_to_numpy(ep["images"]))
        if ep.get("actions") is not None:
            actions_eps.append(_to_numpy(ep["actions"]).astype(np.float32))
        if ep.get("states"):
            for k, v in ep["states"].items():
                arr = _to_numpy(v).astype(np.float32)
                all_states_flat.setdefault(k, []).append(arr)
                states_eps.setdefault(k, []).append(arr)

    # 1) Encoder multi-tap capture (if probe given) or direct latent logging
    meta_flat: dict[str, Any] = {"episode": all_ep_ids, "t": all_t}
    for k, chunks in all_states_flat.items():
        cat = np.concatenate(chunks, axis=0)
        meta_flat[k] = cat.tolist()
    imgs_cat = np.concatenate(all_images_list, axis=0) if all_images_list else None

    if probe is not None:
        # Concatenate observations cleanly (torch or numpy)
        first = all_obs_list[0]
        if hasattr(first, "detach"):
            import torch

            obs_cat = torch.cat(list(all_obs_list), dim=0)
        else:
            obs_cat = np.concatenate([_to_numpy(o) for o in all_obs_list], axis=0)
        probe.log_step(
            exp.store,
            step=step,
            batch_or_loader=obs_cat,
            metadata=meta_flat,
            images=imgs_cat,
            compute=compute,
        )
    else:
        z_cat = np.concatenate(z_real_eps, axis=0)
        exp.log_representations(
            step=step,
            taps={"latent": z_cat},
            roles={"latent": "latent"},
            metadata=meta_flat,
            images=imgs_cat,
            compute=compute,
        )

    # 2) Open-loop rollouts + counterfactual action sensitivity (if predict() is implemented)
    if actions_eps and len(actions_eps) == len(z_real_eps):
        min_T = min(z.shape[0] for z in z_real_eps)
        H = min(int(horizon), max(1, min_T - 1))
        E = len(z_real_eps)
        D = z_real_eps[0].shape[1]
        z_real_arr = np.stack([z[:min_T] for z in z_real_eps], axis=0)  # [E, T, D]
        act_arr = np.stack([a[:min_T] for a in actions_eps], axis=0)    # [E, T, A]

        # Build aligned windows for valid start steps t in 0..(min_T - H - 1)
        win_z = []
        win_act = []
        win_ep = []
        win_states: dict[str, list[np.ndarray]] = {k: [] for k in states_eps}
        for e in range(E):
            for t in range(0, min_T - H):
                win_z.append(z_real_arr[e, t : t + H + 1])
                win_act.append(act_arr[e, t : t + H])
                win_ep.append(e)
                for k, s_list in states_eps.items():
                    win_states[k].append(s_list[e][t : t + H + 1])
        if win_z:
            wz = np.stack(win_z, axis=0)     # [N, H+1, D]
            wa = np.stack(win_act, axis=0)   # [N, H, A]
            pred_out = wm.predict(wz[:, 0, :], wa)
            if pred_out is not None:
                z_pred = _to_numpy(pred_out).astype(np.float32)
                z_cf = None
                if counterfactual_k > 0 and wz.shape[0] >= 2:
                    cf_list = []
                    for _ in range(int(counterfactual_k)):
                        perm = rng.permutation(wa.shape[0])
                        cf_out = wm.predict(wz[:, 0, :], wa[perm])
                        if cf_out is not None:
                            cf_list.append(_to_numpy(cf_out).astype(np.float32))
                    if cf_list:
                        z_cf = np.stack(cf_list, axis=1)  # [N, K_cf, H, D]
                st_dict = {k: np.stack(v, axis=0) for k, v in win_states.items() if v}
                exp.log_rollouts(
                    step=step,
                    z_real=wz,
                    z_pred=z_pred,
                    actions=wa,
                    z_counterfactual=z_cf,
                    states=st_dict or None,
                    episode_ids=np.asarray(win_ep, dtype=np.int64),
                    task=task,
                    compute=compute,
                )
    return exp


# -------------------- Single-file portable bundle packing (Option A companion) --------------------


def pack_bundle(root: str | Path, output: str | Path) -> Path:
    """Pack a LatentLab RunStore/Experiment or planning_runs directory into a single .llab.zip."""
    src = Path(root).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src}")
    out = Path(output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(src.rglob("*")):
                if p.is_file() and p.name != ".run.lock" and not p.name.endswith(".tmp"):
                    zf.write(p, arcname=p.relative_to(src).as_posix())
        tmp.replace(out)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out


def unpack_bundle(archive: str | Path, dest: str | Path | None = None) -> Path:
    """Safely unpack a .llab.zip archive (blocking zip-slip paths) and return extracted directory."""
    arc = Path(archive).expanduser().resolve()
    if not arc.is_file():
        raise FileNotFoundError(f"Archive not found: {arc}")
    target = Path(dest).expanduser().resolve() if dest is not None else Path(
        tempfile.mkdtemp(prefix="latentlab_bundle_")
    )
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(arc, "r") as zf:
        for member in zf.infolist():
            member_path = (target / member.filename).resolve()
            if not str(member_path).startswith(str(target)):
                raise ValueError(f"Unsafe path in archive: {member.filename!r}")
        zf.extractall(target)
    return target
