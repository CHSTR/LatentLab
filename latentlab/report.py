"""Evidence-based diagnostic report generator for latentlab (Markdown + JSON).

Outcome-first scientific diagnostic report:
  1. Outcome metrics (normalized prediction MSE, multi-step rollout, planning error,
     and multi-output Linear vs kNN probes with 95% bootstrap CIs) decide the ranking.
  2. Representation geometry (centered effective rank, CEF, TwoNN intrinsic dimension,
     pre-BN std, SIGReg R_N, and same-(N, D) isotropic Gaussian null references)
     plus layer-by-layer gradient flow explain *why* those outcomes occurred.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from latentlab.metrics import (
    bootstrap_layer_geometry,
    gaussian_reference,
    probe_by_depth,
    summarize_gradient_penetration,
)
from latentlab.store import RunStore


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    a = abs(val)
    if a == 0:
        return "0"
    if a >= 100:
        return f"{val:.1f}"
    if a >= 10:
        return f"{val:.2f}"
    return f"{val:.{digits}f}"


def _fmt_ci(val: float | None, ci: Mapping[str, Any] | None, digits: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    if ci:
        lo = ci.get("ci_low") if ci.get("ci_low") is not None else ci.get("lo")
        hi = ci.get("ci_high") if ci.get("ci_high") is not None else ci.get("hi")
        if lo is not None and hi is not None:
            return f"{_fmt(val, digits)} [{_fmt(lo, digits)}, {_fmt(hi, digits)}]"
    return _fmt(val, digits)


def _pick_scalar(scalars: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        v = scalars.get(k)
        if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(float(v)):
            return float(v)
    return None


def _is_true_cone(g: Mapping[str, Any]) -> bool:
    """True cone check based on CEF + centered effective rank (calibrated against DINOv2 positive control)."""
    if not g or g.get("zero_variance"):
        return False
    cef = g.get("centered_energy_fraction")
    er = g.get("effective_rank") or 0.0
    er_ratio = g.get("effective_rank_ratio") or 0.0
    aniso_raw = g.get("anisotropy_raw")
    aniso_c = g.get("anisotropy_centered")
    low_centered_rank = er < 8.0 or (er_ratio < 0.12 and er < 12.0)
    if cef is not None and cef < 0.05 and low_centered_rank:
        return True
    if aniso_raw is not None and aniso_raw >= 0.75:
        return bool(
            (cef is not None and cef < 0.20 and low_centered_rank)
            or (er_ratio < 0.15 and er < 8.0)
            or (aniso_c is not None and aniso_c >= 0.45)
        )
    return False


def _is_vector_or_continuous_target(values: Sequence[Any]) -> bool:
    if not values:
        return False
    first = values[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        return True
    return isinstance(first, (int, float, np.integer, np.floating)) and not isinstance(first, bool)


@dataclass
class ReportRunInput:
    id: str
    label: str
    store: RunStore
    step: int | None = None


def _diagnose_single_run(
    entry: ReportRunInput,
    *,
    probe_target: str | None = None,
    probe_targets: Sequence[str] | None = None,
    compute_bootstrap: bool = True,
) -> dict[str, Any]:
    meta = entry.store.read_meta()
    steps = entry.store.list_steps()
    if not steps:
        raise ValueError(f"Run {entry.label!r} has no logged steps")
    step = entry.step if (entry.step is not None and entry.step in steps) else steps[-1]
    summary = entry.store.read_step_summary(step)

    layers = list(summary["layers"])
    ref = summary["ref_layer"]
    geom = summary.get("geometry") or {}
    dire = summary.get("directional_vs_ref") or {}
    grads = summary.get("gradients") or {}
    hooks = summary.get("hook_stats") or {}
    anomalies = summary.get("anomalies") or []
    scalars = summary.get("scalars") or {}

    # Exclude constant/zero-variance layers from internal summary comparisons
    internal = [l for l in layers if l != ref]
    non_const_internal = [l for l in internal if not (geom.get(l) or {}).get("zero_variance")]
    h_layer = non_const_internal[-1] if non_const_internal else (internal[-1] if internal else ref)

    g_ref = geom.get(ref) or {}
    g_h = geom.get(h_layer) or {}
    g_pen = summarize_gradient_penetration(layers, grads, ref_layer=ref)

    # Pre-BN stats: pick ref layer first, or the latest layer that captured pre-BN stats
    pre_bn_layer: str | None = None
    pre_bn_stats: dict[str, Any] = {}
    for cand in reversed(layers):
        hl = hooks.get(cand) or {}
        if hl.get("pre_bn_std_median") is not None:
            pre_bn_layer = cand
            pre_bn_stats = {
                "layer": cand,
                "submodule": hl.get("pre_bn_submodule"),
                "std_mean": hl.get("pre_bn_std_mean"),
                "std_median": hl.get("pre_bn_std_median"),
                "std_p10": hl.get("pre_bn_std_p10"),
                "std_min": hl.get("pre_bn_std_min"),
                "dead_frac": hl.get("pre_bn_dead_frac"),
                "cef": hl.get("pre_bn_cef"),
                "bn_var_ratio": hl.get("bn_var_ratio"),
            }
            break

    max_hidden_layer = None
    max_hidden_val = 0.0
    for l in non_const_internal:
        hv = (dire.get(l) or {}).get("hidden_variance_fraction")
        if hv is not None and hv > max_hidden_val:
            max_hidden_val = float(hv)
            max_hidden_layer = l

    # Outcome metrics (normalized prediction MSE, rollout MSE, planning error)
    outcomes = {
        "norm_pred_mse": _pick_scalar(
            scalars, ("norm_pred_mse", "pred_mse_norm", "normalized_pred_mse", "pred_mse_normalized")
        ),
        "rollout_mse_h5": _pick_scalar(
            scalars, ("rollout_mse_h5", "rollout_h5_mse", "rollout_mse", "norm_rollout_mse_h5")
        ),
        "plan_error": _pick_scalar(
            scalars, ("plan_error", "plan_mse", "planning_error", "cem_error", "inv_action_mse")
        ),
        "pred_mse_raw": _pick_scalar(scalars, ("pred_loss", "pred_mse", "task_loss")),
        "reg_loss": _pick_scalar(scalars, ("reg_loss", "sigreg_loss", "svreg_loss")),
        "sadl_bridge": _pick_scalar(scalars, ("sadl_bridge", "rvp_loss", "bridge_loss")),
    }

    # Resolve probe targets (supports single target or multiple e.g. agent_xy + block_pose)
    metadata = meta.get("metadata") or {}
    req_targets: list[str] = []
    if probe_targets:
        req_targets.extend([str(t) for t in probe_targets if str(t) in metadata])
    if probe_target and probe_target in metadata and probe_target not in req_targets:
        req_targets.insert(0, probe_target)

    acts: dict[str, np.ndarray] | None = None
    probes: dict[str, dict[str, Any]] = {}
    if req_targets:
        acts = entry.store.load_activations(step, layers)
        for t_col in req_targets:
            p_res = probe_by_depth(layers, acts, metadata[t_col])
            p_res["target"] = t_col
            probes[t_col] = p_res

    primary_probe: dict[str, Any] | None = probes[req_targets[0]] if req_targets else None

    # Bootstrap 95% CIs on final layer Z geometry + exact (N, D) Gaussian null reference
    z_boot_ci: dict[str, Any] = {}
    if compute_bootstrap and not g_ref.get("zero_variance"):
        if acts is None:
            acts = entry.store.load_activations(step, [ref])
        if ref in acts:
            z_boot_ci = bootstrap_layer_geometry(acts[ref], n_boot=60, seed=0)

    gauss_ref = g_ref.get("gaussian_ref")
    if gauss_ref is None and g_ref.get("n") and g_ref.get("dim"):
        gauss_ref = gaussian_reference(int(g_ref["n"]), int(g_ref["dim"]))

    # Build evidence-backed recommendations (each cites exact metric values)
    recs: list[dict[str, Any]] = []

    def add_rec(prio: str, code: str, title: str, evidence: str, action: str) -> None:
        recs.append(
            {
                "priority": prio,
                "code": code,
                "title": title,
                "evidence": evidence,
                "action": action,
            }
        )

    h_aniso = g_h.get("anisotropy_raw")
    z_aniso = g_ref.get("anisotropy_raw")
    h_cef = g_h.get("centered_energy_fraction")
    z_cef = g_ref.get("centered_energy_fraction")
    z_rank = g_ref.get("effective_rank")
    h_rank = g_h.get("effective_rank")
    z_id = g_ref.get("intrinsic_dim_twonn")
    h_id = g_h.get("intrinsic_dim_twonn")
    z_fold = g_ref.get("folding_ratio")
    h_fold = g_h.get("folding_ratio")
    z_rn = g_ref.get("sigreg_rn")
    z_floor = g_ref.get("sigreg_floor")
    min_cos = g_pen.get("min_grad_cosine")
    final_rt = g_pen.get("final_reg_task_ratio")
    pen = g_pen.get("reg_penetration")

    h_is_cone = _is_true_cone(g_h)
    z_is_cone = _is_true_cone(g_ref)

    # 1) Pre-BN variance collapse (BN hiding near-zero pre-activation dispersion)
    pb_med = pre_bn_stats.get("std_median")
    pb_dead = pre_bn_stats.get("dead_frac")
    if (pb_med is not None and pb_med < 0.02) or (pb_dead is not None and pb_dead >= 0.25):
        add_rec(
            "high",
            "pre_bn_collapse",
            f"Colapso pre-BatchNorm en '{pre_bn_layer}'",
            f"std pre-BN mediana={_fmt(pb_med, 4)}, min={_fmt(pre_bn_stats.get('std_min'), 4)}, "
            f"canales muertos (<0.01)={_fmt((pb_dead or 0.0) * 100, 1)}%.",
            "BatchNorm está reescalando ruido numérico y enmascarando el colapso real de la representación. "
            "Aplica el regularizador antes de BN, revisa weight decay / LR, o sustituye BN por LayerNorm/RMSNorm.",
        )

    # 2) Cone alerts based on CEF + centered effective rank (not raw anisotropy alone)
    if h_layer != ref and h_is_cone and not z_is_cone:
        add_rec(
            "high",
            "masked_cone",
            "Cono interno enmascarado por el proyector/normalización (CEF + erank)",
            f"{h_layer}: CEF={_fmt(h_cef, 3)}, erank={_fmt(h_rank, 1)}, aniso={_fmt(h_aniso, 3)}; "
            f"mientras {ref} aparenta CEF={_fmt(z_cef, 3)}, erank={_fmt(z_rank, 1)}.",
            "El proyector/BN oculta la pérdida de energía centrada en H. Añade un puente de capacidad sobre H "
            "(ej. SADL con warmup) o reduce la normalización en el proyector.",
        )
    elif h_is_cone and z_is_cone:
        add_rec(
            "high",
            "global_cone",
            "Colapso de cono global (H y Z confirmados por CEF + erank)",
            f"{h_layer}: CEF={_fmt(h_cef, 3)}, erank={_fmt(h_rank, 1)}; "
            f"{ref}: CEF={_fmt(z_cef, 3)}, erank={_fmt(z_rank, 1)}.",
            "La mayor parte de la norma está en un vector medio común y queda poca varianza centrada. "
            "Añade regularización anti-colapso centrada (covarianza, SVReg o SIGReg con warmup).",
        )

    # 3) Folded information detected by Linear vs kNN probes ("la información está, pero plegada")
    for t_col, p_info in probes.items():
        gap_f = p_info.get("final_folding_gap")
        lin_f = p_info.get("final_score")
        knn_f = p_info.get("final_knn_score")
        if p_info.get("folded_final") or (
            gap_f is not None and knn_f is not None and knn_f >= 0.35 and gap_f >= 0.10
        ):
            add_rec(
                "high",
                f"folded_info_{t_col}",
                f"Información de '{t_col}' presente pero plegada no linealmente",
                f"En '{ref}': kNN={_fmt(knn_f, 3)} supera claramente a Lineal={_fmt(lin_f, 3)} "
                f"(brecha kNN−Lineal=+{_fmt(gap_f, 3)}).",
                "La información física sí sobrevive en el latente, pero la variedad está doblada y un predictor/probe lineal "
                "no la lee bien. Reduce λ_reg o usa warmup para disminuir la curvatura artificial, o valida si un proyector más suave mejora el lineal.",
            )

    # 4) Severe rank collapse (relative to same-(N, D) Gaussian reference when available)
    gauss_rk = (gauss_ref or {}).get("effective_rank")
    if z_rank is not None and not g_ref.get("zero_variance") and z_rank < 2.5:
        g_txt = f" (ref. Gauss({g_ref.get('n')},{g_ref.get('dim')})={_fmt(gauss_rk, 1)})" if gauss_rk else ""
        add_rec(
            "high",
            "rank_collapse",
            "Colapso dimensional severo",
            f"Effective Rank en {ref}={_fmt(z_rank, 2)}{g_txt}, {h_layer}={_fmt(h_rank, 2)}, SIGReg R_N={_fmt(z_rn, 2)}.",
            "La representación perdió casi toda su varianza lineal. Reduce la presión contractiva de la tarea, "
            "escalona λ_reg con warmup, o refuerza la capacidad interna.",
        )

    # 5) Over-regularization & non-linear manifold folding
    if (z_fold is not None and z_rank is not None and z_rank >= 4.0 and z_fold >= 4.0) or (
        final_rt is not None and final_rt >= 3.0
    ):
        ev_parts = []
        if z_fold is not None:
            ev_parts.append(
                f"Folding en {ref}={_fmt(z_fold, 1)}× (Rank {_fmt(z_rank, 1)} vs TwoNN ID {_fmt(z_id, 1)})"
            )
        if final_rt is not None:
            ev_parts.append(f"Reg/Task={_fmt(final_rt, 2)}×")
        add_rec(
            "high",
            "over_regularization_folding",
            "Sobre-regularización / plegamiento no lineal de la variedad",
            ", ".join(ev_parts) + ".",
            "El regularizador domina sobre la tarea y fuerza curvatura artificial. Reduce λ_reg (0.5× o menos) "
            "o introduce warmup lineal de λ_reg.",
        )
    elif h_fold is not None and h_rank is not None and h_rank >= 4.0 and h_fold >= 3.0:
        add_rec(
            "medium",
            "internal_folding",
            f"Variedad plegada en capa interna '{h_layer}'",
            f"Rank {_fmt(h_rank, 1)} vs TwoNN ID {_fmt(h_id, 1)} ({_fmt(h_fold, 1)}×).",
            "El rango lineal interno sobreestima los grados de libertad intrínsecos; contrasta Linear vs kNN en esa capa.",
        )

    # 6) Gradient conflict
    if min_cos is not None and min_cos <= -0.25:
        add_rec(
            "high" if min_cos <= -0.45 else "medium",
            "grad_conflict",
            "Guerra activa de gradientes entre tarea y regularizador",
            f"peor cos(∇Task, ∇Reg)={_fmt(min_cos, 3)}.",
            "Task y Reg se cancelan mutuamente. Baja λ_reg, agrega warmup, proyecta ∇Reg ortogonal a ∇Task, "
            "o usa un puente unidireccional (stop-grad).",
        )

    # 7) Cosmetic regularizer
    if pen is not None and pen < 0.08:
        add_rec(
            "medium",
            "cosmetic_regularizer",
            "Regularizador cosmético (baja penetración al backbone)",
            f"solo {_fmt(pen * 100, 1)}% de ||∇L_reg|| llega al backbone respecto a la cabeza.",
            "El proyector absorbe la penalización sin moldear el encoder. Simplifica el proyector o regulariza directamente sobre H.",
        )

    # 8) Hidden internal signal discarded by Z (non-constant layers only)
    if max_hidden_layer and max_hidden_val >= 0.35:
        add_rec(
            "medium",
            "hidden_variance",
            f"Información interna descartada por '{ref}'",
            f"hasta {_fmt(max_hidden_val * 100, 1)}% de la varianza en '{max_hidden_layer}' no es reconstruible linealmente desde '{ref}'.",
            "Si esa señal ayuda en downstream, evalúa usar features de H o reducir la compresión del proyector.",
        )

    # 9) Probe drop from internal layer to final Z
    for t_col, p_info in probes.items():
        if p_info.get("drop_to_final") is not None and p_info["drop_to_final"] > 0.05:
            add_rec(
                "medium",
                f"probe_drop_{t_col}",
                f"Caída de decodificabilidad de '{t_col}' hacia '{ref}'",
                f"pico en '{p_info['peak_layer']}' ({_fmt(p_info['peak_score'], 3)}) → final '{ref}' ({_fmt(p_info['final_score'], 3)}).",
                "Las capas previas capturan mejor el factor físico que la salida proyectada; revisa el proyector o usa readout intermedio.",
            )

    # 10) Structural anomalies
    for kind, label, action in (
        ("token_sink", "Attention / token sinks", "Revisa escalas de atención o añade register tokens / QK-Norm."),
        ("oversmoothing", "Token over-smoothing", "Aumenta residuales o baja profundidad/temperatura de atención."),
        ("dead_block", "Bloques casi identidad", "Revisa inicialización, learning rate o profundidad innecesaria."),
        ("bn_drift", "Deriva de BatchNorm (train vs eval)", "Aumenta batch size, ajusta bn_momentum o evalúa LayerNorm."),
    ):
        hits = [a for a in anomalies if a.get("kind") == kind]
        if hits:
            add_rec(
                "low",
                kind,
                f"{label} ({len(hits)} capa{'s' if len(hits) != 1 else ''})",
                hits[0].get("title", kind),
                action,
            )

    # Training-step min grad cosine across history
    evo = entry.store.training_evolution()
    evo_min_cos: float | None = None
    evo_min_cos_step: int | None = None
    grad_grid = (evo.get("metrics") or {}).get("grad_cosine") or []
    evo_steps = evo.get("steps") or []
    for s_idx, row in enumerate(grad_grid):
        vals = [float(v) for v in row if v is not None and np.isfinite(v)]
        if vals:
            rmin = min(vals)
            if evo_min_cos is None or rmin < evo_min_cos:
                evo_min_cos = rmin
                evo_min_cos_step = int(evo_steps[s_idx]) if s_idx < len(evo_steps) else None
    if evo_min_cos is not None and evo_min_cos <= -0.35 and (min_cos is None or evo_min_cos < min_cos - 0.15):
        add_rec(
            "medium",
            "early_grad_war",
            "Guerra de gradientes temprana durante el entrenamiento",
            f"en step {evo_min_cos_step} cos(∇Task, ∇Reg) cayó a {_fmt(evo_min_cos, 3)} antes de estabilizarse en {_fmt(min_cos, 3)}.",
            "Añade warmup lineal de λ_reg en los primeros steps para evitar inestabilidad al inicio.",
        )

    # Full per-layer Flow profile (skipping constant layers for hotspot selection)
    flow_profile: list[dict[str, Any]] = []
    for l in layers:
        gl = geom.get(l) or {}
        dl = dire.get(l) or {}
        hl = hooks.get(l) or {}
        gr = grads.get(l) or {}
        flow_profile.append(
            {
                "layer": l,
                "module_type": hl.get("module_type") or "layer",
                "zero_variance": bool(gl.get("zero_variance")),
                "effective_rank": gl.get("effective_rank"),
                "twonn_id": gl.get("intrinsic_dim_twonn"),
                "folding_ratio": gl.get("folding_ratio"),
                "anisotropy": gl.get("anisotropy_raw"),
                "centered_energy_fraction": gl.get("centered_energy_fraction"),
                "pre_bn_std_median": hl.get("pre_bn_std_median"),
                "hidden_variance_fraction": dl.get("hidden_variance_fraction"),
                "residual_update_ratio": hl.get("residual_update_ratio"),
                "grad_cosine": gr.get("grad_cosine"),
                "reg_to_task_ratio": gr.get("reg_to_task_ratio"),
                "cancel_ratio": gr.get("cancel_ratio"),
                "conflict_fraction": gr.get("conflict_fraction"),
                "task_grad_norm": gr.get("task_grad_norm"),
                "reg_grad_norm": gr.get("reg_grad_norm"),
            }
        )

    graph = summary.get("graph") or {}
    g_edges = graph.get("edges") or []
    task_targets = [e["source"] for e in g_edges if e.get("kind") == "loss_task"]
    reg_targets = [e["source"] for e in g_edges if e.get("kind") == "loss_reg"]
    skip_edges = [f"{e['source']}→{e['target']}" for e in g_edges if e.get("kind") == "skip"]
    topology_summary = {
        "num_layers": len(layers),
        "num_edges": len(g_edges),
        "num_skips": len(skip_edges),
        "task_attached_to": task_targets,
        "reg_attached_to": reg_targets,
        "grad_meta": summary.get("grad_meta") or {},
    }

    # Hotspot layer selection (explicitly ignoring zero-variance layers)
    active_flow = [r for r in flow_profile if not r["zero_variance"]]
    hotspot_layer: str | None = None
    hotspot_reason: str | None = None
    worst_cos_row = min(
        (row for row in active_flow if row["grad_cosine"] is not None),
        key=lambda r: r["grad_cosine"],
        default=None,
    )
    if worst_cos_row and worst_cos_row["grad_cosine"] <= -0.25:
        hotspot_layer = worst_cos_row["layer"]
        hotspot_reason = (
            f"mayor guerra de gradientes (`cos={_fmt(worst_cos_row['grad_cosine'], 3)}`, "
            f"`cancel={_fmt((worst_cos_row['cancel_ratio'] or 0) * 100, 0)}%`)"
        )
    else:
        max_drop = 0.0
        drop_pair = None
        for i in range(1, len(active_flow)):
            r_prev = active_flow[i - 1]["effective_rank"]
            r_cur = active_flow[i]["effective_rank"]
            if r_prev is not None and r_cur is not None and r_prev > 1.0:
                drop = r_prev - r_cur
                if drop > max_drop:
                    max_drop = drop
                    drop_pair = (active_flow[i - 1]["layer"], active_flow[i]["layer"], r_prev, r_cur)
        if drop_pair and max_drop >= 3.0:
            hotspot_layer = drop_pair[1]
            hotspot_reason = (
                f"mayor caída de rango en un solo salto (`{drop_pair[0]}` {_fmt(drop_pair[2], 1)} → "
                f"`{drop_pair[1]}` {_fmt(drop_pair[3], 1)})"
            )
        else:
            first_cone = next((r for r in active_flow if _is_true_cone(geom.get(r["layer"]) or {})), None)
            if first_cone:
                hotspot_layer = first_cone["layer"]
                hotspot_reason = (
                    f"primer bloque en cono confirmado (`CEF={_fmt(first_cone['centered_energy_fraction'], 3)}`, "
                    f"`erank={_fmt(first_cone['effective_rank'], 1)}`)"
                )

    # Compact per-target probe summary for JSON + Markdown
    probe_summaries: dict[str, dict[str, Any]] = {}
    for t_col, p_info in probes.items():
        ref_p = (p_info.get("per_layer") or {}).get(ref) or {}
        probe_summaries[t_col] = {
            "task": p_info.get("task"),
            "metric": p_info.get("metric"),
            "linear_final": p_info.get("final_score"),
            "linear_ci": ref_p.get("linear_ci"),
            "knn_final": p_info.get("final_knn_score"),
            "knn_ci": ref_p.get("knn_ci"),
            "linear_peak": p_info.get("peak_score"),
            "peak_layer": p_info.get("peak_layer"),
            "knn_peak": p_info.get("peak_knn_score"),
            "peak_knn_layer": p_info.get("peak_knn_layer"),
            "folding_gap_final": p_info.get("final_folding_gap"),
            "folding_gap_max": p_info.get("max_folding_gap"),
            "folded_final": bool(p_info.get("folded_final")),
            "per_layer": {
                ln: {
                    "linear": pl.get("linear_score"),
                    "knn": pl.get("knn_score"),
                    "gap": pl.get("knn_minus_linear"),
                    "folded": bool(pl.get("folded_information")),
                }
                for ln, pl in (p_info.get("per_layer") or {}).items()
            },
        }

    # Mean linear / kNN probe score across requested targets (useful for outcome ranking)
    lin_vals = [ps["linear_final"] for ps in probe_summaries.values() if ps["linear_final"] is not None]
    knn_vals = [ps["knn_final"] for ps in probe_summaries.values() if ps["knn_final"] is not None]
    mean_probe_linear = float(np.mean(lin_vals)) if lin_vals else None
    mean_probe_knn = float(np.mean(knn_vals)) if knn_vals else None

    label_low = entry.label.lower()
    is_control = "control" in label_low or "dinov" in label_low or "oracle" in label_low
    is_step0 = int(step) == 0

    return {
        "id": entry.id,
        "label": entry.label,
        "name": meta.get("name", entry.store.root.name),
        "model": meta.get("model", {}),
        "step": int(step),
        "steps_logged": steps,
        "is_control": is_control,
        "is_step0": is_step0,
        "num_samples": int(summary["num_samples"]),
        "z_dim": int(g_ref.get("dim") or 0),
        "h_layer": h_layer,
        "ref_layer": ref,
        "scalars": scalars,
        "outcomes": outcomes,
        "probes": probe_summaries,
        "pre_bn": pre_bn_stats,
        "gaussian_ref": gauss_ref,
        "z_bootstrap_ci": z_boot_ci,
        "topology": topology_summary,
        "flow_profile": flow_profile,
        "hotspot_layer": hotspot_layer,
        "hotspot_reason": hotspot_reason,
        "metrics": {
            "norm_pred_mse": outcomes["norm_pred_mse"],
            "rollout_mse_h5": outcomes["rollout_mse_h5"],
            "plan_error": outcomes["plan_error"],
            "mean_probe_linear": mean_probe_linear,
            "mean_probe_knn": mean_probe_knn,
            "h_effective_rank": h_rank,
            "z_effective_rank": z_rank,
            "z_effective_rank_vs_gauss": g_ref.get("effective_rank_vs_gauss"),
            "h_twonn_id": h_id,
            "z_twonn_id": z_id,
            "h_folding_ratio": h_fold,
            "z_folding_ratio": z_fold,
            "h_anisotropy": h_aniso,
            "z_anisotropy": z_aniso,
            "h_centered_energy": h_cef,
            "z_centered_energy": z_cef,
            "pre_bn_std_median": pb_med,
            "pre_bn_dead_frac": pb_dead,
            "z_offdiag_corr_rms": g_ref.get("offdiag_corr_rms"),
            "z_sigreg_rn": z_rn,
            "z_sigreg_floor": z_floor,
            "z_alpha_req": g_ref.get("alpha_req"),
            "max_hidden_variance": max_hidden_val,
            "max_hidden_layer": max_hidden_layer,
            "min_grad_cosine": min_cos,
            "early_min_grad_cosine": evo_min_cos,
            "early_min_grad_step": evo_min_cos_step,
            "final_reg_task_ratio": final_rt,
            "reg_penetration": pen,
            "probe_target": primary_probe["target"] if primary_probe else None,
            "probe_peak_layer": primary_probe["peak_layer"] if primary_probe else None,
            "probe_peak_score": primary_probe["peak_score"] if primary_probe else None,
            "probe_final_score": primary_probe["final_score"] if primary_probe else None,
            "probe_final_knn_score": primary_probe["final_knn_score"] if primary_probe else None,
            "probe_final_folding_gap": primary_probe["final_folding_gap"] if primary_probe else None,
        },
        "anomaly_count": len(anomalies),
        "recommendations": recs,
    }


def _sort_runs_by_outcome(runs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Order runs outcome-first: normalized prediction, rollout, planning decide; geometry explains."""
    if len(runs) <= 1:
        return runs, "única corrida"

    has_rollout = any(r["outcomes"].get("rollout_mse_h5") is not None for r in runs)
    has_pred = any(r["outcomes"].get("norm_pred_mse") is not None for r in runs)
    has_plan = any(r["outcomes"].get("plan_error") is not None for r in runs)
    has_probe = any(r["metrics"].get("mean_probe_linear") is not None for r in runs)

    if has_rollout or has_pred or has_plan:
        basis_parts: list[str] = []
        if has_rollout:
            basis_parts.append("Rollout H5 ↓")
        if has_pred:
            basis_parts.append("Norm Pred MSE ↓")
        if has_plan:
            basis_parts.append("Plan Error ↓")
        if has_probe:
            basis_parts.append("Probes ↑")

        def key_fn(r: dict[str, Any]):
            # Positive controls (e.g. frozen DINOv2) sit cleanly at top as calibration reference,
            # step 0 rows sit at bottom as untrained floor, trained runs ordered by outcome!
            group = 0 if r.get("is_control") else (2 if r.get("is_step0") else 1)
            ro = r["outcomes"].get("rollout_mse_h5")
            pr = r["outcomes"].get("norm_pred_mse")
            pl = r["outcomes"].get("plan_error")
            pb = r["metrics"].get("mean_probe_linear")
            return (
                group,
                ro if ro is not None else float("inf"),
                pr if pr is not None else float("inf"),
                pl if pl is not None else float("inf"),
                -(pb if pb is not None else float("-inf")),
            )

        return sorted(runs, key=key_fn), " · ".join(basis_parts)

    if has_probe:
        def probe_key(r: dict[str, Any]):
            group = 0 if r.get("is_control") else (2 if r.get("is_step0") else 1)
            pb = r["metrics"].get("mean_probe_linear")
            pk = r["metrics"].get("mean_probe_knn")
            return (
                group,
                -(pb if pb is not None else float("-inf")),
                -(pk if pk is not None else float("-inf")),
            )

        return sorted(runs, key=probe_key), "Probes Lineal / kNN ↑"

    return runs, "orden de entrada (sin métricas de resultado registradas)"


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    title = report.get("title") or "latentlab Diagnostic Report"
    probe_targets: list[str] = list(report.get("probe_targets") or [])
    runs = report["runs"]

    lines.append(f"# {title}")
    lines.append("")
    lines.append(
        f"> Generado por `latentlab` · **{len(runs)} corrida(s)** · "
        f"`{runs[0]['num_samples']}` muestras alineadas · "
        f"**Ordenado por resultado:** `{report.get('ranking_basis', '—')}` · "
        f"Probes: `{', '.join(probe_targets) if probe_targets else 'ninguno'}`"
    )
    lines.append("")

    # 1. OUTCOME-FIRST TABLE (prediction, rollout, planning, linear vs kNN probes)
    lines.append("## 1. Resultados primero (deciden el ranking)")
    lines.append("")
    has_pred = any(r["outcomes"].get("norm_pred_mse") is not None for r in runs)
    has_rollout = any(r["outcomes"].get("rollout_mse_h5") is not None for r in runs)
    has_plan = any(r["outcomes"].get("plan_error") is not None for r in runs)

    out_hdr = ["Corrida", "Step"]
    if has_pred:
        out_hdr.append("Norm Pred MSE ↓")
    if has_rollout:
        out_hdr.append("Rollout H5 ↓")
    if has_plan:
        out_hdr.append("Plan Err ↓")
    for t_col in probe_targets:
        out_hdr.append(f"`{t_col}` Lin [95% CI] ↑")
        out_hdr.append(f"`{t_col}` kNN [95% CI] ↑")
        out_hdr.append(f"`{t_col}` kNN−Lin")

    lines.append("| " + " | ".join(out_hdr) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(out_hdr) - 1)) + " |")
    for r in runs:
        tag = " `[CONTROL]`" if r.get("is_control") else (" `[STEP 0]`" if r.get("is_step0") else "")
        row = [f"**{r['label']}**{tag}", str(r["step"])]
        if has_pred:
            row.append(_fmt(r["outcomes"].get("norm_pred_mse"), 4))
        if has_rollout:
            row.append(_fmt(r["outcomes"].get("rollout_mse_h5"), 4))
        if has_plan:
            row.append(_fmt(r["outcomes"].get("plan_error"), 4))
        for t_col in probe_targets:
            ps = (r.get("probes") or {}).get(t_col) or {}
            row.append(_fmt_ci(ps.get("linear_final"), ps.get("linear_ci"), 3))
            row.append(_fmt_ci(ps.get("knn_final"), ps.get("knn_ci"), 3))
            gap = ps.get("folding_gap_final")
            if gap is None:
                row.append("—")
            else:
                flag = " ⚠ plegada" if ps.get("folded_final") else ""
                row.append(f"{gap:+.3f}{flag}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # 2. EXPLANATORY GEOMETRY + SAME-(N, D) GAUSSIAN NULL REFERENCE + PRE-BN STD + BOOTSTRAP CI
    lines.append("## 2. Geometría explicativa, Pre-BN std y referencia Gaussiana (mismo N y D)")
    lines.append("")
    geo_hdr = [
        "Corrida",
        "Step",
        "H Rank",
        "Z Rank [95% CI]",
        "H CEF",
        "Z CEF",
        "Pre-BN std",
        "TwoNN (H/Z)",
        "Z Fold",
        "R_N ↓",
        "Min Cos",
        "Reg/Task",
    ]
    lines.append("| " + " | ".join(geo_hdr) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(geo_hdr) - 1)) + " |")
    for r in runs:
        m = r["metrics"]
        z_ci = (r.get("z_bootstrap_ci") or {}).get("effective_rank")
        pb_val = m.get("pre_bn_std_median")
        pb_str = _fmt(pb_val, 3) if pb_val is not None else "—"
        if pb_val is not None and pb_val < 0.02:
            pb_str += " ⚠"
        row = [
            f"**{r['label']}**",
            str(r["step"]),
            _fmt(m["h_effective_rank"], 1),
            _fmt_ci(m["z_effective_rank"], z_ci, 1),
            _fmt(m["h_centered_energy"], 3),
            _fmt(m["z_centered_energy"], 3),
            pb_str,
            f"{_fmt(m['h_twonn_id'], 1)} / {_fmt(m['z_twonn_id'], 1)}",
            f"{_fmt(m['z_folding_ratio'], 1)}×" if m["z_folding_ratio"] is not None else "—",
            _fmt(m["z_sigreg_rn"], 2),
            _fmt(m["min_grad_cosine"], 2),
            f"{_fmt(m['final_reg_task_ratio'], 2)}×" if m["final_reg_task_ratio"] is not None else "—",
        ]
        lines.append("| " + " | ".join(row) + " |")

    # Append exact (N, D) Gaussian null reference rows (deduplicated by (N, D))
    seen_nd: set[tuple[int, int]] = set()
    for r in runs:
        gr = r.get("gaussian_ref")
        if gr and gr.get("n") and gr.get("dim"):
            key = (int(gr["n"]), int(gr["dim"]))
            if key not in seen_nd:
                seen_nd.add(key)
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            f"*Ref. Gaussiana N(0,I) `N={key[0]}, D={key[1]}`*",
                            "—",
                            "—",
                            _fmt(gr.get("effective_rank"), 1),
                            "—",
                            _fmt(gr.get("centered_energy_fraction"), 3),
                            "1.000",
                            f"— / {_fmt(gr.get('intrinsic_dim_twonn'), 1)}",
                            f"{_fmt(gr.get('folding_ratio'), 1)}×" if gr.get("folding_ratio") else "—",
                            _fmt(gr.get("sigreg_rn"), 2),
                            "—",
                            "—",
                        ]
                    )
                    + " |"
                )
    lines.append("")

    # 3. Cross-run highlights
    highlights = report.get("highlights") or []
    if highlights:
        lines.append("## 3. Comparativa rápida (ganadores y compromisos)")
        lines.append("")
        for h in highlights:
            lines.append(f"- {h}")
        lines.append("")

    # 4. Per-run evidence-backed diagnosis & recommendations
    lines.append("## 4. Diagnóstico y mejoras propuestas por corrida")
    lines.append("")
    for r in runs:
        m = r["metrics"]
        lines.append(f"### {r['label']} (`step {r['step']}`, `H={r['h_layer']}`, `Z={r['ref_layer']}`)")
        if m["early_min_grad_cosine"] is not None:
            lines.append(
                f"- Gradiente más tenso en historial: `cos={_fmt(m['early_min_grad_cosine'], 3)}` en `step {m['early_min_grad_step']}`."
            )
        if r.get("pre_bn") and r["pre_bn"].get("std_median") is not None:
            pb = r["pre_bn"]
            lines.append(
                f"- Estadística pre-BN (`{pb['layer']}`): mediana=`{_fmt(pb['std_median'], 4)}`, "
                f"p10=`{_fmt(pb.get('std_p10'), 4)}`, min=`{_fmt(pb.get('std_min'), 4)}`, "
                f"CEF pre-BN=`{_fmt(pb.get('cef'), 3)}`."
            )
        recs = r.get("recommendations") or []
        if not recs:
            lines.append("- Sin alertas críticas detectadas en este snapshot.")
        else:
            for rec in recs:
                tag = {"high": "ALTA", "medium": "MEDIA", "low": "BAJA"}.get(rec["priority"], "INFO")
                lines.append(f"- **[{tag}] {rec['title']}**")
                lines.append(f"  - *Evidencia:* {rec['evidence']}")
                lines.append(f"  - *Propuesta:* {rec['action']}")
        lines.append("")

    # 5. Dedicated Layer-by-Layer Flow & Topology section
    lines.append("## 5. Flujo capa por capa (`Flow`) y probes por profundidad")
    lines.append("")
    for r in runs:
        topo = r.get("topology") or {}
        t_att = ", ".join(topo.get("task_attached_to") or []) or "—"
        r_att = ", ".join(topo.get("reg_attached_to") or []) or "—"
        lines.append(f"### Flow — {r['label']} (`step {r['step']}`)")
        lines.append(
            f"- Topología: `{topo.get('num_layers', 0)}` bloques · `{topo.get('num_edges', 0)}` aristas "
            f"(`{topo.get('num_skips', 0)}` skips) · `L_task` → `{t_att}` · `L_reg` → `{r_att}`"
        )
        if r.get("hotspot_layer"):
            lines.append(
                f"- **Capa crítica (candidata a intervención selectiva):** `{r['hotspot_layer']}` — {r['hotspot_reason']}."
            )
        lines.append("")
        lines.append(
            "| Capa | Rank | TwoNN | CEF | Pre-BN std | Hidden % | Grad Cos | ρ (R/T) | Cancel % |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fp in r.get("flow_profile") or []:
            zv_tag = " *(const)*" if fp.get("zero_variance") else ""
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{fp['layer']}`{zv_tag}",
                        _fmt(fp["effective_rank"], 1),
                        _fmt(fp["twonn_id"], 1),
                        _fmt(fp["centered_energy_fraction"], 3),
                        _fmt(fp["pre_bn_std_median"], 3),
                        f"{fp['hidden_variance_fraction'] * 100:.0f}%" if fp["hidden_variance_fraction"] is not None else "—",
                        _fmt(fp["grad_cosine"], 2),
                        f"{_fmt(fp['reg_to_task_ratio'], 2)}×" if fp["reg_to_task_ratio"] is not None else "—",
                        f"{fp['cancel_ratio'] * 100:.0f}%" if fp["cancel_ratio"] is not None else "—",
                    ]
                )
                + " |"
            )
        lines.append("")

    # 6. Copy-paste prompt block for LLM
    lines.append("## 6. Prompt listo para enviar a un LLM")
    lines.append("")
    lines.append("```text")
    lines.append(
        "Actúa como investigador en aprendizaje autosupervisado / JEPA / world models. "
        "Con base en el siguiente diagnóstico ordenado por resultado (predicción normalizada, rollout, "
        "probes Lineal vs kNN por capa, CEF, pre-BN std y flujo de gradientes), propón 3 hipótesis "
        "concretas para el próximo experimento."
    )
    lines.append("")
    for r in runs:
        m = r["metrics"]
        out_bits = []
        if m.get("norm_pred_mse") is not None:
            out_bits.append(f"norm_pred={_fmt(m['norm_pred_mse'], 4)}")
        if m.get("rollout_mse_h5") is not None:
            out_bits.append(f"rollout_h5={_fmt(m['rollout_mse_h5'], 4)}")
        if m.get("plan_error") is not None:
            out_bits.append(f"plan={_fmt(m['plan_error'], 4)}")
        for t_col, ps in (r.get("probes") or {}).items():
            out_bits.append(
                f"{t_col}(lin={_fmt(ps['linear_final'],3)},knn={_fmt(ps['knn_final'],3)})"
            )
        out_str = (", ".join(out_bits) + " | ") if out_bits else ""
        lines.append(
            f"- {r['label']} [step {r['step']}]: {out_str}"
            f"H_rk={_fmt(m['h_effective_rank'], 1)}, Z_rk={_fmt(m['z_effective_rank'], 1)}, "
            f"CEF(H/Z)={_fmt(m['h_centered_energy'], 2)}/{_fmt(m['z_centered_energy'], 2)}, "
            f"preBN_std={_fmt(m['pre_bn_std_median'], 3)}, TwoNN(H/Z)={_fmt(m['h_twonn_id'], 1)}/{_fmt(m['z_twonn_id'], 1)}, "
            f"Z_fold={_fmt(m['z_folding_ratio'], 1)}x, R_N={_fmt(m['z_sigreg_rn'], 2)}, "
            f"min_cos={_fmt(m['min_grad_cosine'], 2)}"
        )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def build_report(
    entries: Sequence[ReportRunInput],
    *,
    title: str | None = None,
    probe_target: str | None = None,
    probe_targets: Sequence[str] | None = None,
    compute_bootstrap: bool = True,
) -> dict[str, Any]:
    """Generate a structured outcome-first JSON + Markdown diagnostic report across 1 or N runs."""
    if not entries:
        raise ValueError("build_report requires at least one run")

    # Resolve probe targets: explicit list > explicit single > auto-pick vector/continuous state columns (up to 2) or first column
    resolved_targets: list[str] = []
    primary_meta = entries[0].store.read_meta()
    cols = list(primary_meta.get("metadata_columns") or [])
    metadata = primary_meta.get("metadata") or {}

    if probe_targets:
        resolved_targets = [str(t) for t in probe_targets if str(t) in metadata]
    elif probe_target:
        if probe_target in metadata:
            resolved_targets = [str(probe_target)]
    elif cols:
        # Prefer multi-dim vector state targets (e.g. agent_xy, block_pose) if present
        vec_cols = [c for c in cols if metadata.get(c) and isinstance(metadata[c][0], (list, tuple))]
        if vec_cols:
            resolved_targets = vec_cols[:3]
        else:
            resolved_targets = [str(cols[0])]

    resolved_primary = resolved_targets[0] if resolved_targets else None

    runs = [
        _diagnose_single_run(
            e,
            probe_target=resolved_primary,
            probe_targets=resolved_targets,
            compute_bootstrap=compute_bootstrap,
        )
        for e in entries
    ]
    runs, ranking_basis = _sort_runs_by_outcome(runs)

    # Cross-run winner / trade-off highlights (excluding controls & step 0 from trained winners where possible)
    trained_runs = [r for r in runs if not r.get("is_control") and not r.get("is_step0")]
    pool = trained_runs if len(trained_runs) >= 2 else runs
    highlights: list[str] = []
    if len(runs) >= 2:
        def best(key: str, mode: str = "max", src: list[dict[str, Any]] = pool):
            cands = [(r["label"], r["metrics"].get(key)) for r in src if r["metrics"].get(key) is not None]
            if not cands:
                return None
            return max(cands, key=lambda x: x[1]) if mode == "max" else min(cands, key=lambda x: x[1])

        b_roll = best("rollout_mse_h5", "min")
        b_pred = best("norm_pred_mse", "min")
        b_plan = best("plan_error", "min")
        b_lin = best("mean_probe_linear", "max")
        b_knn = best("mean_probe_knn", "max")
        b_cef = best("h_centered_energy", "max")
        b_rank = best("z_effective_rank", "max")
        b_cos = best("min_grad_cosine", "max")

        if b_roll:
            highlights.append(f"**Mejor rollout 5-pasos (↓):** `{b_roll[0]}` (`{_fmt(b_roll[1], 4)}`).")
        if b_pred:
            highlights.append(f"**Mejor predicción normalizada 1-paso (↓):** `{b_pred[0]}` (`{_fmt(b_pred[1], 4)}`).")
        if b_plan:
            highlights.append(f"**Menor error de planificación (↓):** `{b_plan[0]}` (`{_fmt(b_plan[1], 4)}`).")
        if b_lin:
            highlights.append(f"**Mejor probe Lineal promedio (↑):** `{b_lin[0]}` (`{_fmt(b_lin[1], 3)}`).")
        if b_knn and (not b_lin or b_knn[0] != b_lin[0]):
            highlights.append(f"**Mejor probe kNN promedio (↑):** `{b_knn[0]}` (`{_fmt(b_knn[1], 3)}`).")
        if b_cef:
            highlights.append(f"**Mejor energía centrada interna (`H` CEF ↑):** `{b_cef[0]}` (`{_fmt(b_cef[1], 3)}`).")
        if b_cos:
            highlights.append(f"**Menor conflicto de gradientes (`min cos`):** `{b_cos[0]}` (`{_fmt(b_cos[1], 2)}`).")

        # Explicitly call out folded information runs (kNN >> Linear)
        for r in runs:
            for t_col, ps in (r.get("probes") or {}).items():
                if ps.get("folded_final"):
                    highlights.append(
                        f"**Información plegada detectada en `{r['label']}` (`{t_col}`):** "
                        f"kNN=`{_fmt(ps['knn_final'], 3)}` vs Lineal=`{_fmt(ps['linear_final'], 3)}` "
                        f"(`+{_fmt(ps['folding_gap_final'], 3)}`). La señal física existe, pero está doblada no linealmente."
                    )

        # Positive control calibration anchor
        for ctrl in [r for r in runs if r.get("is_control")]:
            c_lin = ctrl["metrics"].get("mean_probe_linear")
            c_knn = ctrl["metrics"].get("mean_probe_knn")
            highlights.append(
                f"**Ancla de calibración (`{ctrl['label']}`):** "
                f"Probes Lineal=`{_fmt(c_lin, 3)}` / kNN=`{_fmt(c_knn, 3)}`, "
                f"Z Rank=`{_fmt(ctrl['metrics'].get('z_effective_rank'), 1)}`, "
                f"Z CEF=`{_fmt(ctrl['metrics'].get('z_centered_energy'), 3)}`."
            )

        # Flag classic "pretty geometry, worse outcome" trap
        if b_lin and b_rank and b_lin[0] != b_rank[0]:
            rank_run = next((r for r in pool if r["label"] == b_rank[0]), None)
            if rank_run and (
                (rank_run["metrics"].get("z_folding_ratio") or 0) >= 4.0
                or (rank_run["metrics"].get("final_reg_task_ratio") or 0) >= 3.0
            ):
                highlights.append(
                    f"**Alerta de compromiso:** `{b_rank[0]}` tiene mayor rango (`{_fmt(b_rank[1], 1)}`), "
                    f"pero rinde menos en probe lineal que `{b_lin[0]}` por plegamiento / sobre-regularización."
                )

    report = {
        "title": title or (" vs ".join(r["label"] for r in runs[:5]) if len(runs) > 1 else runs[0]["label"]),
        "probe_target": resolved_primary,
        "probe_targets": resolved_targets,
        "ranking_basis": ranking_basis,
        "highlights": highlights,
        "runs": runs,
    }
    report["markdown"] = _render_markdown(report)
    return report
