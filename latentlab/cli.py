from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
import uuid


def _parse_labeled_run(spec: str) -> tuple[str | None, Path]:
    """Parse either 'Label=path/to/run' or plain 'path/to/run'."""
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        if label.strip() and raw_path.strip():
            return label.strip(), Path(raw_path.strip()).expanduser()
    return None, Path(spec).expanduser()


def _add_alignment_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--group-col",
        dest="group_col",
        default=None,
        help="Metadata column with episode ids for leakage-free alignment splits "
        "(auto-detected: episode, episode_id, traj_id, ...).",
    )
    p.add_argument(
        "--state-col",
        dest="state_col",
        nargs="+",
        default=None,
        help="Metadata column(s) with ground-truth state used to score retrieval errors.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latentlab",
        description="Universal representation observatory for inspecting and comparing encoders.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser(
        "serve",
        help="Start the local observatory web UI for one or multiple RunStore directories.",
    )
    p_serve.add_argument(
        "--run",
        type=Path,
        default=None,
        help="Primary RunStore directory (or use --runs for N-way comparison).",
    )
    p_serve.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="One or more comparison RunStores (supports 'Label=path' or plain path).",
    )
    p_serve.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Two or more RunStores to compare side-by-side (e.g. 'Baseline=./r0' 'SIGReg=./r1' 'SVReg=./r2').",
    )
    p_serve.add_argument("--title", default=None, help="Comparison / session title.")
    p_serve.add_argument("--label-a", dest="label_a", default=None, help="Display label for --run.")
    p_serve.add_argument("--label-b", dest="label_b", default=None, help="Display label for first --compare run.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--open", action="store_true", help="Open the browser automatically.")
    p_serve.add_argument(
        "--planning-dir",
        dest="planning_dir",
        nargs="+",
        default=None,
        help="One or more planning_runs directories (supports 'Label=path' or plain path) for the Planning Observatory tab.",
    )
    _add_alignment_args(p_serve)

    p_demo = sub.add_parser(
        "demo",
        help="Train compact PyTorch demo encoder(s) and log representation snapshots.",
    )
    p_demo.add_argument(
        "--output",
        type=Path,
        default=Path("./latentlab_demo_run"),
        help="Directory to write demo RunStore(s).",
    )
    p_demo.add_argument("--samples", type=int, default=180)
    p_demo.add_argument("--steps", type=int, default=80)
    p_demo.add_argument("--log-every", type=int, default=20)
    p_demo.add_argument(
        "--compare-regularizer",
        action="store_true",
        help="Train a 4-way regularizer benchmark (Baseline vs SIGReg vs SVReg vs VICReg).",
    )
    p_demo.add_argument(
        "--paper-trap",
        action="store_true",
        help="Reproduce Chen (2026) arXiv:2612.26987: slow background A vs task B (LeJEPA+SIGReg vs SVReg vs Fixed-Target Thm 6).",
    )
    p_demo.add_argument(
        "--grad-war",
        action="store_true",
        help="Branched JEPA demo contrasting Balanced, Cosmetic Regularizer, and Active Gradient War regimes.",
    )
    p_demo.add_argument(
        "--world-model",
        action="store_true",
        help="Full 2-model World-Model benchmark (multi-tap Encoder + Dynamics rollouts + Generic Planner + Failure Attribution).",
    )
    p_demo.add_argument("--serve", action="store_true", help="Launch the web UI after creating the demo.")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8765)

    p_report = sub.add_parser(
        "report",
        help="Generate an evidence-based diagnostic report (Markdown or JSON) for 1 or N RunStores.",
    )
    p_report.add_argument("--run", type=Path, default=None, help="Single RunStore directory.")
    p_report.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Multiple RunStores ('Label=path' or plain path).",
    )
    p_report.add_argument("--title", default=None, help="Report title.")
    p_report.add_argument("--probe-target", dest="probe_target", default=None, help="Metadata column for linear probe.")
    p_report.add_argument(
        "--probe-targets",
        dest="probe_targets",
        nargs="+",
        default=None,
        help="Several metadata columns to probe (e.g. agent_xy block_pose).",
    )
    _add_alignment_args(p_report)
    p_report.add_argument(
        "--align-ref",
        dest="align_ref",
        default=None,
        help="Label of the reference run for the Procrustes alignment section (default: first control, else best run).",
    )
    p_report.add_argument(
        "--no-align",
        dest="align",
        action="store_false",
        help="Skip the cross-run Procrustes alignment section.",
    )
    p_report.add_argument(
        "--no-spatial",
        dest="spatial",
        action="store_false",
        help="Skip the pixel positive control, spatial token probes and attention-per-block section.",
    )
    p_report.add_argument(
        "--grid-cells",
        dest="grid_cells",
        type=int,
        default=4,
        help="Spatial probe grid: patch tokens averaged into N x N cells (default 4).",
    )
    p_report.add_argument("--format", choices=("md", "json"), default="md")
    p_report.add_argument("--output", type=Path, default=None, help="Write report to file (stdout if omitted).")

    p_analyze = sub.add_parser(
        "analyze",
        help="Compute and cache deferred encoder, dynamics, and planner attribution summaries.",
    )
    p_analyze.add_argument("--run", type=Path, default=None, help="RunStore / Experiment directory.")
    p_analyze.add_argument("--runs", nargs="+", default=None, help="Multiple runs ('Label=path' or path).")
    p_analyze.add_argument("--force", action="store_true", help="Recompute existing cached summaries.")

    p_pack = sub.add_parser(
        "pack",
        help="Pack a RunStore / Experiment directory into a single portable .llab.zip archive.",
    )
    p_pack.add_argument("--run", type=Path, required=True, help="Source RunStore / Experiment directory.")
    p_pack.add_argument("--output", type=Path, required=True, help="Destination .llab.zip path.")

    p_export = sub.add_parser(
        "export-site",
        help="Export a self-contained static web observatory (ready for GitHub Pages / HF Spaces).",
    )
    p_export.add_argument("--run", type=Path, default=None, help="Single RunStore / Experiment directory.")
    p_export.add_argument("--runs", nargs="+", default=None, help="Multiple runs ('Label=path' or path).")
    p_export.add_argument(
        "--planning-dir",
        dest="planning_dir",
        nargs="+",
        default=None,
        help="Optional planning_runs directory or labeled directories.",
    )
    p_export.add_argument("--title", default=None, help="Site title.")
    p_export.add_argument("--max-episodes", type=int, default=None, help="Cap episodes exported per benchmark.")
    p_export.add_argument("--output", type=Path, required=True, help="Destination static site directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        from latentlab.server import serve
        from latentlab.store import RunStore

        if args.runs:
            named_runs: list[tuple[str, RunStore]] = []
            for spec in args.runs:
                lbl, path = _parse_labeled_run(spec)
                if not (path / "run.json").exists():
                    print(f"error: no run.json found in {path}", file=sys.stderr)
                    return 1
                st = RunStore(path)
                meta = st.read_meta()
                named_runs.append((lbl or meta.get("name", path.name), st))
            serve(
                runs=named_runs,
                title=args.title,
                host=args.host,
                port=args.port,
                open_browser=args.open,
                group_col=args.group_col,
                state_col=args.state_col,
                planning_dir=args.planning_dir,
            )
            return 0

        if args.run is None:
            if args.planning_dir is not None:
                serve(
                    title=args.title,
                    host=args.host,
                    port=args.port,
                    open_browser=args.open,
                    planning_dir=args.planning_dir,
                )
                return 0
            try:
                serve(
                    title=args.title,
                    host=args.host,
                    port=args.port,
                    open_browser=args.open,
                )
                return 0
            except ValueError:
                print("error: provide --run <dir>, --runs <label=dir ...>, or --planning-dir <dir ...>", file=sys.stderr)
                return 1
        run_path = Path(args.run).expanduser()
        if run_path.is_file() and run_path.suffix == ".zip":
            from latentlab.experiment import unpack_bundle

            run_path = unpack_bundle(run_path)
        if not (run_path / "run.json").exists():
            print(f"error: no run.json found in {run_path}", file=sys.stderr)
            return 1

        if args.compare:
            st0 = RunStore(run_path)
            m0 = st0.read_meta()
            named_runs = [(args.label_a or m0.get("name", run_path.name), st0)]
            for idx, spec in enumerate(args.compare):
                lbl, path = _parse_labeled_run(spec)
                if not (path / "run.json").exists():
                    print(f"error: no run.json found in {path}", file=sys.stderr)
                    return 1
                st = RunStore(path)
                m = st.read_meta()
                if lbl is None and idx == 0 and args.label_b:
                    lbl = args.label_b
                named_runs.append((lbl or m.get("name", path.name), st))
            serve(
                runs=named_runs,
                title=args.title,
                host=args.host,
                port=args.port,
                open_browser=args.open,
                group_col=args.group_col,
                state_col=args.state_col,
                planning_dir=args.planning_dir,
            )
            return 0

        serve(
            run_path,
            title=args.title,
            label_a=args.label_a,
            host=args.host,
            port=args.port,
            open_browser=args.open,
            group_col=args.group_col,
            state_col=args.state_col,
            planning_dir=args.planning_dir,
        )
        return 0

    if args.command == "demo":
        if args.world_model:
            from latentlab.demo import run_world_model_demo
            from latentlab.server import serve

            stores = run_world_model_demo(args.output)
            for label, st in stores.items():
                print(f"  {label:18s} -> {st.root}")
            if args.serve:
                serve(
                    runs=stores,
                    title="World-Model Observatory: WM-Baseline vs WM-SVReg",
                    host=args.host,
                    port=args.port,
                )
            return 0

        if args.grad_war:
            from latentlab.demo import run_gradient_war_demo
            from latentlab.server import serve

            stores = run_gradient_war_demo(
                args.output,
                num_samples=args.samples,
                steps=args.steps,
                log_every=args.log_every,
            )
            for label, st in stores.items():
                print(f"  {label:24s} -> {st.root}")
            if args.serve:
                serve(
                    runs=stores,
                    title="Gradient War Observatory: Balanced vs Cosmetic vs Active Conflict",
                    host=args.host,
                    port=args.port,
                )
            return 0

        if args.paper_trap:
            from latentlab.demo import run_paper_trap_demo
            from latentlab.server import serve

            stores = run_paper_trap_demo(
                args.output,
                num_samples=args.samples,
                steps=args.steps,
                log_every=args.log_every,
            )
            for label, st in stores.items():
                print(f"  {label:22s} -> {st.root}")
            if args.serve:
                serve(
                    runs=stores,
                    title="Chen (2026) Background Trap: LeJEPA+SIGReg vs SVReg vs Fixed-Target",
                    host=args.host,
                    port=args.port,
                )
            return 0

        if args.compare_regularizer:
            from latentlab.demo import run_regularizer_benchmark
            from latentlab.server import serve

            stores = run_regularizer_benchmark(
                args.output,
                num_samples=args.samples,
                steps=args.steps,
                log_every=args.log_every,
            )
            for label, st in stores.items():
                print(f"  {label:14s} -> {st.root}")
            if args.serve:
                serve(
                    runs=stores,
                    title="Regularizer Benchmark: Baseline vs SIGReg vs SVReg vs VICReg",
                    host=args.host,
                    port=args.port,
                )
            return 0

        from latentlab.demo import run_demo
        from latentlab.server import serve

        store = run_demo(
            args.output,
            num_samples=args.samples,
            steps=args.steps,
            log_every=args.log_every,
        )
        print(f"Demo run written to {store.root} (steps: {store.list_steps()})")
        if args.serve:
            serve(store, host=args.host, port=args.port)
        return 0

    if args.command == "report":
        import json
        from latentlab.report import ReportRunInput, build_report
        from latentlab.store import RunStore

        entries: list[ReportRunInput] = []
        if args.runs:
            for idx, spec in enumerate(args.runs):
                lbl, path = _parse_labeled_run(spec)
                if not (path / "run.json").exists():
                    print(f"error: no run.json found in {path}", file=sys.stderr)
                    return 1
                st = RunStore(path)
                meta = st.read_meta()
                entries.append(ReportRunInput(id=f"run_{idx}", label=lbl or meta.get("name", path.name), store=st))
        elif args.run is not None:
            if not (args.run / "run.json").exists():
                print(f"error: no run.json found in {args.run}", file=sys.stderr)
                return 1
            st = RunStore(args.run)
            meta = st.read_meta()
            entries.append(ReportRunInput(id="run_0", label=meta.get("name", args.run.name), store=st))
        else:
            print("error: provide --run <dir> or --runs <label=dir ...>", file=sys.stderr)
            return 1

        report = build_report(
            entries,
            title=args.title,
            probe_target=args.probe_target,
            probe_targets=args.probe_targets,
            align=args.align,
            group_col=args.group_col,
            state_col=args.state_col,
            align_ref=args.align_ref,
            spatial=args.spatial,
            grid_cells=args.grid_cells,
        )
        text = json.dumps(report, indent=2) if args.format == "json" else report["markdown"]
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = args.output.with_name(
                args.output.name
                + f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            try:
                tmp_out.write_text(text, encoding="utf-8")
                os.replace(tmp_out, args.output)
            except BaseException:
                try:
                    tmp_out.unlink()
                except OSError:
                    pass
                raise
            print(f"Report written to {args.output}")
        else:
            print(text)
        return 0

    if args.command == "analyze":
        from latentlab.experiment import Experiment

        targets: list[Path] = []
        if args.runs:
            for spec in args.runs:
                _, path = _parse_labeled_run(spec)
                targets.append(path)
        elif args.run is not None:
            targets.append(args.run)
        else:
            print("error: provide --run <dir> or --runs <dir ...>", file=sys.stderr)
            return 1
        for path in targets:
            if not (path / "run.json").exists():
                print(f"error: no run.json found in {path}", file=sys.stderr)
                return 1
            exp = Experiment(path)
            res = exp.analyze(force=args.force)
            print(f"Analyzed {path}: encoder steps={res['analyzed_steps']}, attribution={'yes' if res['attribution'] else 'no'}")
        return 0

    if args.command == "pack":
        from latentlab.experiment import pack_bundle

        out = pack_bundle(args.run, args.output)
        print(f"Packed {args.run} -> {out} ({out.stat().st_size / 1024:.1f} KiB)")
        return 0

    if args.command == "export-site":
        from latentlab.export_site import export_static_site
        from latentlab.store import RunStore

        named_runs = None
        if args.runs:
            named_runs = []
            for spec in args.runs:
                lbl, path = _parse_labeled_run(spec)
                st = RunStore(path)
                meta = st.read_meta()
                named_runs.append((lbl or meta.get("name", path.name), st))
        out = export_static_site(
            args.output,
            run_dir=args.run,
            runs=named_runs,
            planning_dir=args.planning_dir,
            title=args.title,
            max_episodes_per_bench=args.max_episodes,
        )
        print(f"Static observatory exported to {out}")
        return 0

    return 1
