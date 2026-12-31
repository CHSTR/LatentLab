"""Export any LatentLab Experiment / RunStore / planning bundle into a self-contained static site.

Ready to drop straight into GitHub Pages, Hugging Face Spaces (Static), S3, or share as a folder.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from latentlab.planning import MultiPlanningStore, PlanningStore, open_planning_store
from latentlab.server import ObservatoryBackend, WEB_DIR, _build_run_entries
from latentlab.store import RunStore, _atomic_write_json


def _copy_web_assets(dst: Path) -> None:
    """Copy all frontend assets (HTML, CSS, ES modules, vendor) into destination folder."""
    for src in WEB_DIR.rglob("*"):
        if src.is_dir() or src.name.startswith("."):
            continue
        rel = src.relative_to(WEB_DIR)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)


def export_static_site(
    output_dir: str | Path,
    *,
    run_dir: str | Path | RunStore | None = None,
    runs: Sequence[tuple[str | None, str | Path | RunStore]] | None = None,
    planning_dir: str | Path | Sequence[str | Path | tuple[str | None, str | Path]] | None = None,
    title: str | None = None,
    max_episodes_per_bench: int | None = None,
) -> Path:
    """Generate a static HTML/JS/JSON site that renders LatentLab with zero backend server."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    _copy_web_assets(out)

    data_dir = out / "static_data"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    run_entries = _build_run_entries(
        run_dir,
        runs=runs,
    ) if (run_dir is not None or runs) else []

    backend = ObservatoryBackend(
        runs=run_entries or None,
        title=title,
        planning_dir=planning_dir,
    )

    manifest: dict[str, Any] = {
        "static_mode": True,
        "title": title or (backend.title if backend.title else "LatentLab Observatory"),
        "has_runs": bool(backend.runs),
        "has_planning": backend.planning_store is not None,
    }

    # 1) Export unified summary & per-run encoder / dynamics / evolution / PCA projections
    _atomic_write_json(data_dir / "run.json", backend.run_info())
    _atomic_write_json(data_dir / "summary.json", backend.unified_summary())

    if backend.runs:
        runs_out = data_dir / "runs"
        runs_out.mkdir(parents=True, exist_ok=True)
        for entry in backend.runs:
            rdir = runs_out / entry.id
            rdir.mkdir(parents=True, exist_ok=True)
            entry.store.analyze_all(force=False)
            steps = entry.store.list_steps()
            _atomic_write_json(rdir / "evolution.json", backend.evolution(entry.id))
            for s in steps:
                _atomic_write_json(rdir / f"step_{s}.json", backend.step_summary(s, entry.id))
            if steps:
                last_step = steps[-1]
                try:
                    proj2 = backend.projection(last_step, method="pca", dims=2, align=True, run_id=entry.id)
                    _atomic_write_json(rdir / f"proj_{last_step}_pca_2.json", proj2)
                except Exception:
                    pass
                try:
                    proj3 = backend.projection(last_step, method="pca", dims=3, align=True, run_id=entry.id)
                    _atomic_write_json(rdir / f"proj_{last_step}_pca_3.json", proj3)
                except Exception:
                    pass
            if entry.store.list_dynamics_steps():
                try:
                    _atomic_write_json(rdir / "dynamics.json", backend.dynamics_summary(run_id=entry.id))
                except Exception:
                    pass
            # Copy thumbnails if present
            if entry.store.thumbs_dir.exists():
                t_out = rdir / "thumbs"
                t_out.mkdir(parents=True, exist_ok=True)
                for img in sorted(entry.store.thumbs_dir.glob("*.jpg")):
                    shutil.copy2(img, t_out / img.name)

    # 2) Export attribution & planning bundles
    if backend.planning_store is not None:
        p_out = data_dir / "planning"
        p_out.mkdir(parents=True, exist_ok=True)
        cat = backend.planning_catalog()
        _atomic_write_json(p_out / "catalog.json", cat)
        try:
            _atomic_write_json(data_dir / "attribution.json", backend.planner_attribution())
        except Exception:
            pass

        for task_entry in cat.get("tasks", []):
            tid = str(task_entry["id"])
            t_dir = p_out / tid
            ep_dir = t_dir / "episodes"
            fr_dir = t_dir / "frames"
            ep_dir.mkdir(parents=True, exist_ok=True)
            fr_dir.mkdir(parents=True, exist_ok=True)

            pca = backend.planning_pca(tid)
            _atomic_write_json(t_dir / "pca.json", pca)

            needed_frames: set[str] = set()
            for bench in task_entry.get("benchmarks", []):
                bid = str(bench["id"])
                eps = list(bench.get("episodes", []))
                if max_episodes_per_bench is not None:
                    eps = eps[: int(max_episodes_per_bench)]
                for ep_meta in eps:
                    ep_idx = int(ep_meta.get("ep_idx", ep_meta.get("episode_id", 0)))
                    planners = ep_meta.get("planners") or [
                        p["id"] for p in task_entry.get("planners", [])
                    ]
                    for pl in planners:
                        try:
                            ep_doc = backend.planning_episode(tid, bid, ep_idx, str(pl))
                        except FileNotFoundError:
                            continue
                        _atomic_write_json(ep_dir / f"{bid}_ep{ep_idx}_{pl}.json", ep_doc)
                        for f in ep_doc.get("frames", []):
                            for key in ("real_img", "imag_img", "nearest_real_img"):
                                if f.get(key):
                                    needed_frames.add(str(f[key]))
                            for c in f.get("cands", []):
                                if c.get("img"):
                                    needed_frames.add(str(c["img"]))

            for fn in sorted(needed_frames):
                try:
                    raw = backend.planning_frame_bytes(tid, fn)
                    (fr_dir / fn).write_bytes(raw)
                except FileNotFoundError:
                    continue

    _atomic_write_json(data_dir / "manifest.json", manifest)

    # Inject static mode bootstrap flag cleanly into exported index.html
    idx_path = out / "index.html"
    if idx_path.exists():
        html = idx_path.read_text(encoding="utf-8")
        marker = "</head>"
        snippet = '<script>window.__LATENTLAB_STATIC__ = true;</script>\n</head>'
        if "window.__LATENTLAB_STATIC__" not in html and marker in html:
            html = html.replace(marker, snippet, 1)
            idx_path.write_text(html, encoding="utf-8")

    # Add .nojekyll for effortless GitHub Pages publishing
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return out
