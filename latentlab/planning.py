"""Planning Observatory backend: serves precomputed multi-planner bundles
(v2 Guarded Flow+V / Flow solo / INTACT / CEM, and legacy v1 Adaptive Sys1/2)
and exports customizable animated GIFs (single or A-vs-B comparison, ghost overlay, 2D/3D PCA).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Sequence

import numpy as np
from PIL import Image


_SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _check_segment(value: str, name: str) -> str:
    s = str(value or "").strip()
    if not s or ".." in s or "/" in s or "\\" in s or not _SAFE_ID.match(s):
        raise ValueError(f"Invalid {name}: {value!r}")
    return s


def _is_v2_bundle(pca: dict[str, Any], ep: dict[str, Any]) -> bool:
    if ep.get("schema") == "guarded_flow_v" or pca.get("schema") == "guarded_flow_v":
        return True
    if int(ep.get("version", 1)) >= 2 or int(pca.get("version", 1)) >= 2:
        return True
    return "guard_margin" in ep.get("summary", {}) and "tau" not in ep.get("summary", {})


def _infer_matrix_shape(vec_len: int, pca: dict[str, Any]) -> tuple[int, int]:
    shape = pca.get("latent_shape")
    if isinstance(shape, (list, tuple)) and len(shape) == 2:
        r, c = int(shape[0]), int(shape[1])
        if r > 0 and c > 0 and r * c == vec_len:
            return r, c
    if vec_len == 192:
        return 12, 16
    r = int(np.floor(np.sqrt(vec_len)))
    while r > 1 and vec_len % r != 0:
        r -= 1
    return r, vec_len // max(r, 1)


def _frame_badge(
    ep_d: dict[str, Any],
    f_cur: dict[str, Any],
    accent_col: str,
    show_ghost: bool,
    is_v2: bool,
) -> tuple[str, str]:
    pk = str(ep_d.get("summary", {}).get("planner", ""))
    is_highlight = bool(f_cur.get("switched")) if is_v2 else bool(f_cur.get("system2"))

    if f_cur.get("is_replan"):
        if pk == "cem":
            return "CEM 300×30", "#64748b"
        if pk in ("intact", "intact_posthoc"):
            return "INTACT Direct", "#8b5cf6"
        if pk == "intact_guarded_a":
            return "INTACT Guarded A", "#a855f7"
        if pk in ("pi_solo", "flow_only"):
            return "Flow solo (K=1)", "#0ea5e9"
        if is_v2:
            if f_cur.get("switched"):
                dj = float(f_cur.get("delta_j", 0.0))
                return f"VALUE SWITCH (ΔJ={dj:.2f})", "#f43f5e"
            return f"GUARDED MODO (K={f_cur.get('num_cands', 16)})", accent_col
        # Legacy v1 Adaptive Sys1/Sys2
        if is_highlight:
            return f"SYS 2 (K={f_cur.get('num_cands', 64)})", "#f43f5e"
        return f"SYS 1 (K={f_cur.get('num_cands', 16)})", accent_col

    tag = "REAL vs FANTASMA" if show_ghost else "OPEN-LOOP"
    border = "#f97316" if is_highlight else "#34d399"
    return tag, border


def make_ghost_overlay(
    img_real: np.ndarray,
    img_imag: np.ndarray,
    alpha: float = 0.52,
    mode: str = "tint",
) -> np.ndarray:
    """Blend imagined frame over real frame.

    Modes:
      - 'tint': vivid amber-orange ghost highlighting pixels where imagination diverges from reality
      - 'blend': clean translucent linear alpha blend
      - 'diff': heat highlight of |imagined - real| on darkened real background
    """
    r = img_real.astype(np.float32) / 255.0
    g = img_imag.astype(np.float32) / 255.0
    a = float(np.clip(alpha, 0.0, 1.0))
    if mode == "blend":
        out = (1.0 - a) * r + a * g
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)
    diff = np.abs(g - r).mean(axis=-1, keepdims=True)
    if mode == "diff":
        heat = np.clip(diff * 4.5, 0.0, 1.0)
        tint = np.concatenate([heat, heat * 0.45, np.zeros_like(heat)], axis=-1)
        out = r * (1.0 - 0.55 * a) + tint * (0.2 + 0.9 * a)
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)
    # Default: 'tint'
    diff_mask = np.clip((diff - 0.04) / 0.18, 0.0, 1.0)
    tint = np.array([1.0, 0.42, 0.05], dtype=np.float32).reshape(1, 1, 3)
    ghost_tinted = 0.45 * g + 0.55 * (g * 0.35 + tint * 0.65)
    w = np.clip(0.10 * a + a * diff_mask, 0.0, 0.78)
    out = (1.0 - w) * r + w * ghost_tinted
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


class PlanningStore:
    """Thread-safe read-only loader over a planning_runs/ directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.index_path = self.root / "index.json"
        if not self.index_path.exists():
            raise FileNotFoundError(f"No planning index.json found in {self.root}")
        self._obs_lock = threading.RLock()
        self._obs_bank_cache: dict[str, dict[str, Any]] = {}

    def catalog(self) -> dict[str, Any]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def default_planner(self, task: str) -> str:
        cat = self.catalog()
        for t in cat.get("tasks", []):
            if t.get("id") == task and t.get("planners"):
                return str(t["planners"][0]["id"])
        for t in cat.get("tasks", []):
            if t.get("planners"):
                return str(t["planners"][0]["id"])
        return "guarded_flow_v"

    def load_pca(self, task: str) -> dict[str, Any]:
        t = _check_segment(task, "task")
        p = self.root / t / "pca.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing pca.json for task {t!r}")
        return json.loads(p.read_text(encoding="utf-8"))

    def load_episode(self, task: str, bench: str, ep_idx: int, planner: str) -> dict[str, Any]:
        t = _check_segment(task, "task")
        b = _check_segment(bench, "bench")
        pl = _check_segment(planner, "planner")
        ep_i = int(ep_idx)
        p = self.root / t / "episodes" / f"{b}_ep{ep_i}_{pl}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing episode bundle: {p.name}")
        return json.loads(p.read_text(encoding="utf-8"))

    def frame_path(self, task: str, filename: str) -> Path:
        t = _check_segment(task, "task")
        fn = _check_segment(filename, "filename")
        p = (self.root / t / "frames" / fn).resolve()
        expected_dir = (self.root / t / "frames").resolve()
        if p.parent != expected_dir or not p.exists():
            raise FileNotFoundError(f"Frame not found: {t}/{fn}")
        return p

    def frame_bytes(self, task: str, filename: str) -> bytes:
        return self.frame_path(task, filename).read_bytes()

    def _load_img(self, task: str, filename: str) -> np.ndarray:
        return np.asarray(Image.open(self.frame_path(task, filename)).convert("RGB"))

    def _observation_bank(self, task: str) -> dict[str, Any]:
        """Lazily build (and cache) the real-frame observation bank for one task."""
        with self._obs_lock:
            cached = self._obs_bank_cache.get(task)
            if cached is not None:
                return cached
            t = _check_segment(task, "task")
            ep_dir = self.root / t / "episodes"
            frames_dir = (self.root / t / "frames").resolve()
            seen: set[str] = set()
            coords_list: list[list[float]] = []
            meta_list: list[dict[str, Any]] = []
            paths = sorted(ep_dir.glob("*.json")) if ep_dir.exists() else []
            for ep_path in paths:
                try:
                    ep = json.loads(ep_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(ep, dict):
                    continue
                try:
                    ep_idx = int(ep.get("ep_idx", ep.get("episode_id", 0)))
                except (TypeError, ValueError):
                    ep_idx = 0
                bench = str(ep.get("bench", ep.get("benchmark", "")) or "")
                planner = str(ep.get("planner", "") or "")
                for f in ep.get("frames") or []:
                    if not isinstance(f, dict):
                        continue
                    coord = f.get("z_real_pca")
                    if coord is None:
                        coord = f.get("z_3d")
                    img = f.get("img_real")
                    if img is None:
                        img = f.get("real_img")
                    if coord is None or not img:
                        continue
                    try:
                        arr = np.asarray(coord, dtype=np.float32).ravel()
                    except (TypeError, ValueError):
                        continue
                    if arr.shape[0] != 3 or not np.all(np.isfinite(arr)):
                        continue
                    img_name = str(img)
                    if img_name in seen:
                        continue
                    try:
                        img_path = (frames_dir / _check_segment(img_name, "filename")).resolve()
                    except ValueError:
                        continue
                    if img_path.parent != frames_dir or not img_path.exists():
                        continue
                    seen.add(img_name)
                    coords_list.append([float(arr[0]), float(arr[1]), float(arr[2])])
                    meta_list.append(
                        {
                            "img": img_name,
                            "ep_idx": ep_idx,
                            "bench": bench,
                            "planner": planner,
                            "t": int(f.get("t", 0) or 0),
                        }
                    )
            if coords_list:
                coords = np.asarray(coords_list, dtype=np.float32)
                if coords.shape[0] >= 2:
                    centered = coords - coords.mean(axis=0, keepdims=True)
                    scale = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
                else:
                    scale = 0.0
            else:
                coords = np.zeros((0, 3), dtype=np.float32)
                scale = 1.0
            bank = {"coords": coords, "scale": scale, "meta": meta_list}
            self._obs_bank_cache[task] = bank
            return bank

    def retrieve_trajectory_steps(
        self, task: str, pts_3d: Sequence[Sequence[float]]
    ) -> list[dict[str, Any]]:
        """Nearest real observed frame for each 3D PCA step point of a trajectory."""
        bank = self._observation_bank(task)
        coords = bank["coords"]
        meta = bank["meta"]
        if coords.shape[0] == 0:
            return []
        pts: list[np.ndarray] = []
        for p in list(pts_3d)[:64]:
            try:
                arr = np.asarray(p, dtype=np.float32).ravel()
            except (TypeError, ValueError):
                continue
            if arr.shape[0] == 2:
                arr = np.concatenate([arr, np.zeros(1, dtype=np.float32)])
            if arr.shape[0] != 3 or not np.all(np.isfinite(arr)):
                continue
            pts.append(arr)
        if not pts:
            return []
        denom_scale = max(float(bank["scale"]), 1e-6)
        steps: list[dict[str, Any]] = []
        for i, arr in enumerate(pts):
            dists = np.linalg.norm(coords - arr[None, :], axis=1)
            j = int(np.argmin(dists))
            dist = float(dists[j])
            sim = float(1.0 / (1.0 + dist / denom_scale))
            m = meta[j]
            steps.append(
                {
                    "step": i,
                    "img": m["img"],
                    "dist": round(dist, 4),
                    "sim": round(sim, 3),
                    "ep_idx": m["ep_idx"],
                    "t": m["t"],
                    "bench": m["bench"],
                }
            )
        return steps

    def export_gif(self, options: dict[str, Any]) -> tuple[bytes, str]:
        """Render a customized animated GIF for single or A-vs-B planner comparison."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        task = _check_segment(str(options.get("task", "pusht")), "task")
        bench = _check_segment(str(options.get("bench", "")), "bench")
        ep_idx = int(options.get("ep_idx", 0))
        planner_a_raw = options.get("planner_a") or self.default_planner(task)
        planner_a = _check_segment(str(planner_a_raw), "planner_a")
        compare = bool(options.get("compare", False))
        planner_b_raw = options.get("planner_b")
        planner_b = _check_segment(str(planner_b_raw), "planner_b") if (compare and planner_b_raw) else None

        show_ghost = bool(options.get("show_ghost", True))
        ghost_alpha = float(np.clip(float(options.get("ghost_alpha", 0.52)), 0.0, 1.0))
        ghost_mode = str(options.get("ghost_mode", "tint"))
        if ghost_mode not in {"tint", "blend", "diff"}:
            ghost_mode = "tint"
        pca_dims = 3 if int(options.get("pca_dims", 2)) == 3 else 2
        yaw = float(options.get("yaw", -52.0))
        pitch = float(options.get("pitch", 24.0))
        show_fan = bool(options.get("show_fan", True))
        show_latent_map = bool(options.get("show_latent_map", True))
        show_charts = bool(options.get("show_charts", True))
        fps = float(np.clip(float(options.get("fps", 2.0)), 0.5, 10.0))

        pca = self.load_pca(task)
        ep_a = self.load_episode(task, bench, ep_idx, planner_a)
        ep_b = self.load_episode(task, bench, ep_idx, planner_b) if planner_b else None
        if not ep_a.get("frames"):
            raise ValueError(f"Episode {task}/{bench}/ep{ep_idx}/{planner_a} has no frames to export")
        if ep_b is not None and not ep_b.get("frames"):
            raise ValueError(f"Episode {task}/{bench}/ep{ep_idx}/{planner_b} has no frames to export")
        is_v2 = _is_v2_bundle(pca, ep_a)

        tau = float(pca.get("tau", 0.0)) if not is_v2 else None
        risk_lbl = str(pca.get("risk_label", "ê"))
        guard_margin = float(ep_a.get("summary", {}).get("guard_margin", pca.get("guard_margin", 0.0)))
        bg = np.asarray(pca.get("bg_3d", []), dtype=np.float32)
        ev = pca.get("ev_ratio", [0.0, 0.0, 0.0])

        goal_img = self._load_img(task, ep_a["goal_img"])
        goal_pca = np.asarray(ep_a["goal_pca"], dtype=np.float32)

        def frame_at_t(ep_data: dict[str, Any], t_val: int) -> dict[str, Any]:
            chosen = ep_data["frames"][0]
            for f in ep_data["frames"]:
                if f["t"] <= t_val:
                    chosen = f
                else:
                    break
            return chosen

        # Build unified timeline of action timestamps t
        if ep_b is None:
            timeline = [(f, None) for f in ep_a["frames"]]
        else:
            ts = sorted({int(f["t"]) for f in ep_a["frames"]} | {int(f["t"]) for f in ep_b["frames"]})
            timeline = [(frame_at_t(ep_a, t), frame_at_t(ep_b, t)) for t in ts]

        # Compute consistent PCA viewport bounds
        pts_list = [goal_pca[None]]
        for ep_d in [ep_a] + ([ep_b] if ep_b else []):
            pts_list.append(np.asarray([f["z_real_pca"] for f in ep_d["frames"]], dtype=np.float32))
            pts_list.append(np.asarray([f["z_imag_pca"] for f in ep_d["frames"]], dtype=np.float32))
            if show_fan:
                for p in ep_d["plans"].values():
                    for tr in p["fan"][:16]:
                        pts_list.append(np.asarray(tr["pts"], dtype=np.float32))
        all_pts = np.concatenate(pts_list, axis=0)
        lo, hi = all_pts.min(0), all_pts.max(0)
        pad = np.maximum((hi - lo) * 0.14, 0.6)
        xlim, ylim, zlim = (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1]), (lo[2] - pad[2], hi[2] + pad[2])

        # Heatmap scales
        zr_ref = np.asarray([f["z_real_192"] for f in ep_a["frames"]], dtype=np.float32)
        zd_ref = np.asarray(
            [np.abs(np.asarray(f["z_imag_192"]) - np.asarray(f["z_real_192"])) for f in ep_a["frames"]],
            dtype=np.float32,
        )
        z_scale = float(np.percentile(np.abs(zr_ref), 97)) + 1e-4
        d_scale = float(np.percentile(zd_ref, 98)) + 1e-4
        mat_rows, mat_cols = _infer_matrix_shape(int(zr_ref.shape[-1]), pca)

        bg_dark = "#0b111c"
        panel_bg = "#101827"
        fg = "#e6eef9"
        muted = "#8b9bb4"

        def plot_pca_ax(ax, fa, fb):
            ax.set_facecolor(panel_bg)
            if len(bg) > 0:
                if pca_dims == 3:
                    ax.scatter(bg[:, 0], bg[:, 1], bg[:, 2], s=3, c="#334155", alpha=0.28, depthshade=False)
                else:
                    ax.scatter(bg[:, 0], bg[:, 1], s=4, c="#334155", alpha=0.32)

            def draw_ep_pca(ep_d, f_cur, real_col, imag_col, label_prefix):
                seq_r = np.asarray([f["z_real_pca"] for f in ep_d["frames"] if f["t"] <= f_cur["t"]], dtype=np.float32)
                if show_fan:
                    pl_obj = ep_d["plans"].get(f_cur["plan_id"])
                    if pl_obj:
                        for tr in pl_obj["fan"]:
                            arr = np.asarray(tr["pts"], dtype=np.float32)
                            if tr.get("winner"):
                                if pca_dims == 3:
                                    ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], color=imag_col, ls="--", lw=2.2, alpha=0.95)
                                else:
                                    ax.plot(arr[:, 0], arr[:, 1], color=imag_col, ls="--", lw=2.2, alpha=0.95)
                            elif tr.get("is_mode"):
                                # Deterministic Flow mode when overridden by ValueNet
                                if pca_dims == 3:
                                    ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], color="#a855f7", ls=":", lw=1.8, alpha=0.88)
                                else:
                                    ax.plot(arr[:, 0], arr[:, 1], color="#a855f7", ls=":", lw=1.8, alpha=0.88)
                            else:
                                a_f = 0.25 if f_cur["is_replan"] else 0.08
                                if pca_dims == 3:
                                    ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], color="#64748b", lw=0.7, alpha=a_f)
                                else:
                                    ax.plot(arr[:, 0], arr[:, 1], color="#64748b", lw=0.7, alpha=a_f)
                zr_now = np.asarray(f_cur["z_real_pca"], dtype=np.float32)
                zi_now = np.asarray(f_cur["z_imag_pca"], dtype=np.float32)
                if pca_dims == 3:
                    ax.plot(seq_r[:, 0], seq_r[:, 1], seq_r[:, 2], color=real_col, lw=2.2, label=f"{label_prefix} real")
                    ax.scatter([zr_now[0]], [zr_now[1]], [zr_now[2]], color=real_col, s=55, edgecolors="white", lw=0.8)
                    if f_cur["beat_type"] == "contrast":
                        ax.scatter([zi_now[0]], [zi_now[1]], [zi_now[2]], color=imag_col, marker="X", s=65)
                        ax.plot([zr_now[0], zi_now[0]], [zr_now[1], zi_now[1]], [zr_now[2], zi_now[2]], color="#f43f5e", lw=2.2)
                else:
                    ax.plot(seq_r[:, 0], seq_r[:, 1], color=real_col, lw=2.2, label=f"{label_prefix} real")
                    ax.scatter([zr_now[0]], [zr_now[1]], color=real_col, s=60, edgecolors="white", lw=0.8, zorder=7)
                    if f_cur["beat_type"] == "contrast":
                        ax.scatter([zi_now[0]], [zi_now[1]], color=imag_col, marker="X", s=70, zorder=8)
                        ax.plot([zr_now[0], zi_now[0]], [zr_now[1], zi_now[1]], color="#f43f5e", lw=2.2, zorder=6)

            draw_ep_pca(ep_a, fa, "#60a5fa", "#f97316", ep_a["summary"]["planner"])
            if ep_b is not None and fb is not None:
                draw_ep_pca(ep_b, fb, "#34d399", "#e879f9", ep_b["summary"]["planner"])

            if pca_dims == 3:
                ax.scatter([goal_pca[0]], [goal_pca[1]], [goal_pca[2]], color="#facc15", marker="*", s=160, edgecolors="black", lw=0.7, label="Meta z_g")
                ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
                ax.set_xlabel(f"PC1 ({ev[0]*100:.0f}%)", color=muted, fontsize=7)
                ax.set_ylabel(f"PC2 ({ev[1]*100:.0f}%)", color=muted, fontsize=7)
                ax.set_zlabel(f"PC3 ({ev[2]*100:.0f}%)", color=muted, fontsize=7)
                ax.view_init(elev=pitch, azim=yaw)
                for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                    pane.set_facecolor(panel_bg)
                    pane.set_edgecolor("#1e293b")
            else:
                ax.scatter([goal_pca[0]], [goal_pca[1]], color="#facc15", marker="*", s=190, edgecolors="black", lw=0.8, zorder=9, label="Meta z_g")
                ax.set_xlim(*xlim); ax.set_ylim(*ylim)
                ax.set_xlabel(f"PC1 ({ev[0]*100:.0f}%)", color=muted, fontsize=7.5)
                ax.set_ylabel(f"PC2 ({ev[1]*100:.0f}%)", color=muted, fontsize=7.5)
                ax.grid(True, color="#1e293b", lw=0.7)
            ax.tick_params(colors=muted, labelsize=6.5)
            ax.set_title(f"PCA {pca_dims}D compartido", color=fg, fontsize=9, fontweight="bold")
            leg = ax.legend(loc="best", fontsize=6.5, facecolor=bg_dark, edgecolor="#334155")
            for txt in leg.get_texts():
                txt.set_color(fg)

        def draw_env_ax(ax, ep_d, f_cur, accent_col):
            ir = self._load_img(task, f_cur["img_real"])
            if show_ghost and f_cur["beat_type"] == "contrast":
                ii = self._load_img(task, f_cur["img_imag"])
                shown = make_ghost_overlay(ir, ii, alpha=ghost_alpha, mode=ghost_mode)
            else:
                shown = ir
            ax.imshow(shown)
            tag, border = _frame_badge(ep_d, f_cur, accent_col, show_ghost, is_v2)
            for sp in ax.spines.values():
                sp.set_edgecolor(border)
                sp.set_linewidth(4.5 if f_cur["is_replan"] else 2.5)
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(
                0.03, 0.96, tag, transform=ax.transAxes, fontsize=7.8, fontweight="bold",
                color="white", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=border, edgecolor="none", alpha=0.92),
            )
            if f_cur["ok_now"]:
                ax.text(
                    0.50, 0.50, "META OK", transform=ax.transAxes, fontsize=10, fontweight="bold",
                    color="white", va="center", ha="center",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#10b981", edgecolor="white", lw=1.5),
                )
            unit = ep_d["summary"]["dist_unit"]
            ax.set_title(
                f"{ep_d['summary']['label']} | t={f_cur['t']} | d={f_cur['dist']:.1f}{unit} | calls={f_cur['cum_wm_calls']:,}",
                color=fg, fontsize=8.4, fontweight="bold",
            )
            ins = ax.inset_axes([0.72, 0.69, 0.25, 0.25])
            ins.imshow(goal_img); ins.set_xticks([]); ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_edgecolor("#facc15"); sp.set_linewidth(1.8)

        frames_out: list[Image.Image] = []
        dpi = 92
        for fa, fb in timeline:
            if ep_b is not None:
                figsize = (13.2, 6.9 if show_charts else 4.3)
            else:
                figsize = (12.8 if show_latent_map else 9.2, 6.9 if show_charts else 4.3)
            fig = Figure(figsize=figsize, dpi=dpi, facecolor=bg_dark)
            canvas = FigureCanvasAgg(fig)
            try:
                if ep_b is not None:
                    nrows = 2 if show_charts else 1
                    gs = fig.add_gridspec(nrows, 3, height_ratios=[1.25, 0.85] if show_charts else [1.0], wspace=0.18, hspace=0.30, left=0.03, right=0.98, top=0.90, bottom=0.08)
                    draw_env_ax(fig.add_subplot(gs[0, 0]), ep_a, fa, "#3b82f6")
                    draw_env_ax(fig.add_subplot(gs[0, 1]), ep_b, fb, "#10b981")
                    ax_p = fig.add_subplot(gs[0, 2], projection="3d" if pca_dims == 3 else None)
                    plot_pca_ax(ax_p, fa, fb)
                    if show_charts:
                        ax_v = fig.add_subplot(gs[1, 0])
                        ax_v.set_facecolor(panel_bg)
                        ta = [f["t"] for f in ep_a["frames"] if f["t"] <= fa["t"]]
                        va = [f["v_real"] for f in ep_a["frames"] if f["t"] <= fa["t"]]
                        tb = [f["t"] for f in ep_b["frames"] if f["t"] <= fb["t"]]
                        vb = [f["v_real"] for f in ep_b["frames"] if f["t"] <= fb["t"]]
                        ax_v.plot(ta, va, color="#60a5fa", lw=2.0, label=ep_a["summary"]["planner"])
                        ax_v.plot(tb, vb, color="#34d399", lw=2.0, label=ep_b["summary"]["planner"])
                        ax_v.set_title("Value V(z_real, z_g)", color=fg, fontsize=8.5, fontweight="bold")
                        ax_v.tick_params(colors=muted, labelsize=7); ax_v.grid(True, color="#1e293b", lw=0.6)
                        leg = ax_v.legend(loc="best", fontsize=6.5, facecolor=bg_dark, edgecolor="#334155")
                        for txt in leg.get_texts(): txt.set_color(fg)

                        ax_r = fig.add_subplot(gs[1, 1])
                        ax_r.set_facecolor(panel_bg)
                        da = [f["drift_l2"] for f in ep_a["frames"] if f["t"] <= fa["t"]]
                        db = [f["drift_l2"] for f in ep_b["frames"] if f["t"] <= fb["t"]]
                        ax_r.plot(ta, da, color="#60a5fa", lw=1.9, label=f"{ep_a['summary']['planner']} brecha")
                        ax_r.plot(tb, db, color="#34d399", lw=1.9, label=f"{ep_b['summary']['planner']} brecha")
                        if tau is not None and tau > 0:
                            ax_r.axhline(tau, color="#f43f5e", ls="--", lw=1.1, label=f"τ={tau:.2f}")
                        ax_r.set_title("Brecha latente ||ẑ - z_real||", color=fg, fontsize=8.5, fontweight="bold")
                        ax_r.tick_params(colors=muted, labelsize=7); ax_r.grid(True, color="#1e293b", lw=0.6)
                        leg = ax_r.legend(loc="best", fontsize=6.5, facecolor=bg_dark, edgecolor="#334155")
                        for txt in leg.get_texts(): txt.set_color(fg)

                        ax_c = fig.add_subplot(gs[1, 2])
                        ax_c.set_facecolor(panel_bg)
                        labels = [ep_a["summary"]["planner"], ep_b["summary"]["planner"]]
                        vals = [max(fa["cum_wm_calls"], 1), max(fb["cum_wm_calls"], 1)]
                        bars = ax_c.bar(labels, vals, color=["#60a5fa", "#34d399"], edgecolor="#e2e8f0", lw=0.6)
                        ax_c.set_yscale("log")
                        for bar, v in zip(bars, [fa["cum_wm_calls"], fb["cum_wm_calls"]]):
                            ax_c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.12, f"{v:,}", ha="center", color=fg, fontsize=7.5, fontweight="bold")
                        ax_c.set_title("Llamadas WM acumuladas (log)", color=fg, fontsize=8.5, fontweight="bold")
                        ax_c.tick_params(colors=muted, labelsize=7.5); ax_c.grid(axis="y", color="#1e293b", lw=0.6)
                    fig.suptitle(f"{task.upper()} ({bench}, ep {ep_idx})  —  {ep_a['summary']['label']}  vs  {ep_b['summary']['label']}", color=fg, fontsize=11, fontweight="bold", y=0.965)
                else:
                    cols = 2 + (1 if show_latent_map else 0)
                    rows = 2 if show_charts else 1
                    gs = fig.add_gridspec(rows, cols, height_ratios=[1.25, 0.85] if show_charts else [1.0], wspace=0.20, hspace=0.32, left=0.04, right=0.97, top=0.90, bottom=0.08)
                    draw_env_ax(fig.add_subplot(gs[0, 0]), ep_a, fa, "#3b82f6")
                    ax_p = fig.add_subplot(gs[0, 1], projection="3d" if pca_dims == 3 else None)
                    plot_pca_ax(ax_p, fa, None)
                    if show_latent_map:
                        gs_l = gs[0, 2].subgridspec(3, 1, hspace=0.48)
                        zr = np.asarray(fa["z_real_192"], dtype=np.float32).reshape(mat_rows, mat_cols)
                        zi = np.asarray(fa["z_imag_192"], dtype=np.float32).reshape(mat_rows, mat_cols)
                        for idx_m, (mat, cmap, vm0, vm1, ttl) in enumerate([
                            (zr, "RdBu_r", -z_scale, z_scale, f"z_real ({mat_rows}×{mat_cols})"),
                            (zi, "RdBu_r", -z_scale, z_scale, f"ẑ_imag (cos={fa['latent_cos']:.2f})"),
                            (np.abs(zi - zr), "inferno", 0.0, d_scale, f"|ẑ - z| (L2={fa['drift_l2']:.2f})"),
                        ]):
                            ax_m = fig.add_subplot(gs_l[idx_m, 0])
                            ax_m.imshow(mat, cmap=cmap, vmin=vm0, vmax=vm1, aspect="auto")
                            ax_m.set_xticks([]); ax_m.set_yticks([])
                            ax_m.set_title(ttl, color=fg, fontsize=7.6, fontweight="bold")
                    if show_charts:
                        ta = [f["t"] for f in ep_a["frames"] if f["t"] <= fa["t"]]
                        ax_v = fig.add_subplot(gs[1, 0])
                        ax_v.set_facecolor(panel_bg)
                        ax_v.plot(ta, [f["v_real"] for f in ep_a["frames"] if f["t"] <= fa["t"]], color="#60a5fa", lw=2.0, label="V(z_real)")
                        ax_v.plot(ta, [f["v_imag"] for f in ep_a["frames"] if f["t"] <= fa["t"]], color="#f97316", ls="--", lw=1.8, label="V(ẑ_imag)")
                        ax_v.set_title("Value V(z, z_g)", color=fg, fontsize=8.5, fontweight="bold")
                        ax_v.tick_params(colors=muted, labelsize=7); ax_v.grid(True, color="#1e293b", lw=0.6)
                        leg = ax_v.legend(loc="best", fontsize=6.5, facecolor=bg_dark, edgecolor="#334155")
                        for txt in leg.get_texts(): txt.set_color(fg)

                        ax_r = fig.add_subplot(gs[1, 1:])
                        ax_r.set_facecolor(panel_bg)
                        if is_v2:
                            ax_r.plot(ta, [f["drift_l2"] for f in ep_a["frames"] if f["t"] <= fa["t"]], color="#e2e8f0", lw=1.8, label="Brecha real ||ẑ - z||")
                            if guard_margin > 0:
                                replan_pts = [f for f in ep_a["frames"] if f["t"] <= fa["t"] and f["is_replan"]]
                                if replan_pts:
                                    ax_r.plot(
                                        [f["t"] for f in replan_pts],
                                        [float(f.get("delta_j", 0.0)) for f in replan_pts],
                                        color="#f43f5e", lw=2.0, marker="o", ms=3.5, label="Ganancia Value ΔJ",
                                    )
                                ax_r.axhline(guard_margin, color="#fb7185", ls=":", lw=1.2, label=f"δ={guard_margin:.2f} (guard)")
                                ax_r.set_title("Ganancia Guarded ΔJ vs δ y Brecha latente ||ẑ - z||", color=fg, fontsize=8.5, fontweight="bold")
                            else:
                                ax_r.set_title("Brecha latente ||ẑ - z_real||", color=fg, fontsize=8.5, fontweight="bold")
                        else:
                            ax_r.plot(ta, [f.get("r_pred", 0.0) for f in ep_a["frames"] if f["t"] <= fa["t"]], color="#f43f5e", lw=2.0, label=f"Riesgo ({risk_lbl})")
                            ax_r.plot(ta, [f["drift_l2"] for f in ep_a["frames"] if f["t"] <= fa["t"]], color="#e2e8f0", ls="--", lw=1.7, label="Brecha real ||ẑ - z||")
                            if tau is not None:
                                ax_r.axhline(tau, color="#fb7185", ls=":", lw=1.2, label=f"τ={tau:.2f}")
                            ax_r.set_title("Riesgo predicho vs Brecha real (Sistema 1 → 2)", color=fg, fontsize=8.5, fontweight="bold")
                        ax_r.tick_params(colors=muted, labelsize=7); ax_r.grid(True, color="#1e293b", lw=0.6)
                        leg = ax_r.legend(loc="best", fontsize=6.8, facecolor=bg_dark, edgecolor="#334155")
                        for txt in leg.get_texts(): txt.set_color(fg)
                    fig.suptitle(f"{task.upper()} ({bench}, ep {ep_idx})  —  {ep_a['summary']['label']}  |  t={fa['t']}", color=fg, fontsize=11, fontweight="bold", y=0.965)

                canvas.draw()
                rgba = np.asarray(canvas.buffer_rgba())[..., :3].copy()
                frames_out.append(Image.fromarray(rgba))
            finally:
                fig.clear()

        # Hold last frame briefly
        frames_out.extend([frames_out[-1]] * 3)
        buf = io.BytesIO()
        dur_ms = int(round(1000.0 / fps))
        frames_out[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=frames_out[1:],
            duration=dur_ms,
            loop=0,
            optimize=True,
        )
        name_parts = [task, bench, f"ep{ep_idx}", planner_a]
        if planner_b:
            name_parts.append(f"vs_{planner_b}")
        name_parts.append(f"pca{pca_dims}d")
        if show_ghost:
            name_parts.append(f"ghost_{ghost_mode}")
        filename = "_".join(name_parts) + ".gif"
        return buf.getvalue(), filename


def _slugify(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text.strip().lower()).strip("_")
    return s or "bundle"


def _humanize_variant(name: str) -> str:
    cleaned = re.sub(r"^work[_\-\s]+", "", name.strip(), flags=re.IGNORECASE)
    if not cleaned:
        return name.strip()
    tokens = []
    for tok in re.split(r"[_\-\s]+", cleaned):
        low = tok.lower()
        if low == "svreg":
            tokens.append("SVReg")
        elif low == "sigreg":
            tokens.append("SIGReg")
        elif low == "lewm":
            tokens.append("LeWM")
        elif low == "sadl":
            tokens.append("SADL")
        elif low == "slow":
            tokens.append("Slow")
        elif low == "slowsvreg":
            tokens.append("SlowSVReg")
        else:
            tokens.append(tok.capitalize())
    joined = " ".join(tokens)
    joined = joined.replace("Slow SVReg", "SlowSVReg")
    return joined


def _infer_bundle_label(path: Path) -> str | None:
    p = path.expanduser().resolve()
    parent = p.parent.name if p.name == "planning_runs" else p.name
    if parent.lower().startswith("work_"):
        return f"LeWM + SADL + {_humanize_variant(parent)}"
    return None


def _apply_label_suffix(orig_label: str, bundle_label: str | None) -> str:
    if not bundle_label:
        return orig_label
    base = re.sub(r"\s*\([^)]*\)\s*$", "", orig_label).strip() or orig_label
    return f"{base} ({bundle_label})"


def parse_planning_spec(spec: str | Path | tuple[str | None, str | Path]) -> tuple[str | None, Path]:
    """Parse `'Label=path'`, plain `path`, or `(label, path)` into `(label, Path)`."""
    if isinstance(spec, tuple):
        lbl, p = spec
        return (str(lbl).strip() if lbl else None), Path(p).expanduser().resolve()
    if isinstance(spec, Path):
        return None, spec.expanduser().resolve()
    raw = str(spec).strip()
    if "=" in raw and not Path(raw).expanduser().exists():
        lbl, p = raw.split("=", 1)
        return lbl.strip() or None, Path(p.strip()).expanduser().resolve()
    return None, Path(raw).expanduser().resolve()


class MultiPlanningStore:
    """Virtual unified store mounting multiple PlanningStore roots under one catalog.

    Each mounted bundle's tasks appear in the Environment ('Entorno') dropdown grouped
    by base task (e.g. PushT (LeWM + SADL), PushT (LeWM + SADL + SlowSVReg), ...),
    with zero file duplication.
    """

    def __init__(self, entries: Sequence[tuple[str | None, str | Path]]) -> None:
        if not entries:
            raise ValueError("MultiPlanningStore requires at least one planning_runs directory")
        self._mounts: list[tuple[str | None, str, PlanningStore]] = []
        used_slugs: set[str] = set()
        for idx, (label, root) in enumerate(entries):
            p = Path(root).expanduser().resolve()
            store = PlanningStore(p)
            eff_label = label if label is not None else _infer_bundle_label(p)
            raw_slug = _slugify(eff_label or (p.parent.name if p.name == "planning_runs" else p.name))
            slug = raw_slug
            suffix = 2
            while slug in used_slugs:
                slug = f"{raw_slug}_{suffix}"
                suffix += 1
            used_slugs.add(slug)
            self._mounts.append((eff_label, "" if idx == 0 else slug, store))
        self.root = self._mounts[0][2].root
        self._lock = threading.RLock()
        self._cache_sig: tuple[tuple[str, int, int], ...] | None = None
        self._cache: tuple[dict[str, Any], dict[str, tuple[PlanningStore, str, str]]] | None = None

    def _build_index(self) -> tuple[dict[str, Any], dict[str, tuple[PlanningStore, str, str]]]:
        task_map: dict[str, tuple[PlanningStore, str, str]] = {}
        grouped_order: list[str] = []
        by_base: dict[str, list[dict[str, Any]]] = {}
        version = 1
        schema: str | None = None

        for eff_label, prefix, store in self._mounts:
            cat = store.catalog()
            version = max(version, int(cat.get("version", 1)))
            if cat.get("schema") == "guarded_flow_v":
                schema = "guarded_flow_v"
            for t in cat.get("tasks", []):
                raw_id = str(t["id"])
                vid = raw_id if (not prefix and raw_id not in task_map) else f"{prefix or 'b'}__{raw_id}"
                while vid in task_map:
                    vid = f"{vid}_2"
                disp_label = _apply_label_suffix(str(t.get("label", raw_id)), eff_label)
                t_copy = dict(t)
                t_copy["id"] = vid
                t_copy["label"] = disp_label
                t_copy["base_task"] = raw_id
                task_map[vid] = (store, raw_id, disp_label)
                if raw_id not in by_base:
                    grouped_order.append(raw_id)
                    by_base[raw_id] = []
                by_base[raw_id].append(t_copy)

        merged_tasks = [t for base in grouped_order for t in by_base[base]]
        catalog: dict[str, Any] = {"version": version, "tasks": merged_tasks}
        if schema:
            catalog["schema"] = schema
        return catalog, task_map

    def _index_signature(self) -> tuple[tuple[str, int, int], ...] | None:
        sig: list[tuple[str, int, int]] = []
        for _eff_label, _prefix, store in self._mounts:
            try:
                st = os.stat(store.index_path)
            except OSError:
                return None
            sig.append((str(store.index_path), st.st_mtime_ns, st.st_size))
        return tuple(sig)

    def _get_index(self) -> tuple[dict[str, Any], dict[str, tuple[PlanningStore, str, str]]]:
        with self._lock:
            sig = self._index_signature()
            if sig is not None and self._cache is not None and self._cache_sig == sig:
                return self._cache
            cat, task_map = self._build_index()
            if sig is not None:
                self._cache_sig = sig
                self._cache = (cat, task_map)
            return cat, task_map

    def _resolve(self, task: str) -> tuple[PlanningStore, str, str]:
        _, task_map = self._get_index()
        if task not in task_map:
            raise FileNotFoundError(f"Unknown planning task: {task!r}")
        return task_map[task]

    def catalog(self) -> dict[str, Any]:
        cat, _ = self._get_index()
        return cat

    def default_planner(self, task: str) -> str:
        store, raw_id, _ = self._resolve(task)
        return store.default_planner(raw_id)

    def load_pca(self, task: str) -> dict[str, Any]:
        store, raw_id, _ = self._resolve(task)
        data = store.load_pca(raw_id)
        data["task"] = task
        return data

    def load_episode(self, task: str, bench: str, ep_idx: int, planner: str) -> dict[str, Any]:
        store, raw_id, _ = self._resolve(task)
        data = store.load_episode(raw_id, bench, ep_idx, planner)
        data["task"] = task
        return data

    def frame_bytes(self, task: str, filename: str) -> bytes:
        store, raw_id, _ = self._resolve(task)
        return store.frame_bytes(raw_id, filename)

    def retrieve_trajectory_steps(
        self, task: str, pts_3d: Sequence[Sequence[float]]
    ) -> list[dict[str, Any]]:
        store, raw_id, _ = self._resolve(task)
        return store.retrieve_trajectory_steps(raw_id, pts_3d)

    def export_gif(self, options: dict[str, Any]) -> tuple[bytes, str]:
        vtask = str(options.get("task", ""))
        store, raw_id, _ = self._resolve(vtask)
        gif_bytes, fname = store.export_gif({**options, "task": raw_id})
        if vtask != raw_id and fname.startswith(f"{raw_id}_"):
            fname = f"{vtask}_{fname[len(raw_id) + 1 :]}"
        return gif_bytes, fname


def open_planning_store(
    planning_dir: str | Path | Sequence[str | Path | tuple[str | None, str | Path]],
) -> PlanningStore | MultiPlanningStore:
    """Open one or more planning_runs bundles as a unified store."""
    if isinstance(planning_dir, (str, Path)):
        lbl, path = parse_planning_spec(planning_dir)
        if lbl is None:
            return PlanningStore(path)
        return MultiPlanningStore([(lbl, path)])
    parsed = [parse_planning_spec(item) for item in planning_dir]
    if not parsed:
        raise ValueError("No planning_dir paths provided")
    if len(parsed) == 1 and parsed[0][0] is None:
        return PlanningStore(parsed[0][1])
    return MultiPlanningStore(parsed)
