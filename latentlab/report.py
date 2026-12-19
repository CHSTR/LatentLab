"""Evidence-based diagnostic report generator for latentlab (Markdown + JSON).

Outcome-first scientific diagnostic report:
  1. Outcome metrics (normalized prediction MSE, multi-step rollout, planning error,
     and multi-output Linear vs kNN probes with 95% bootstrap CIs) decide the ranking.
  2. Representation geometry (centered effective rank, CEF, TwoNN intrinsic dimension,
     pre-BN std, SIGReg R_N, and same-(N, D) isotropic Gaussian null references)
     plus layer-by-layer gradient flow explain *why* those outcomes occurred.
  3. Cross-run alignment: held-out Procrustes retrieval of every run against a reference
     run (episode-grouped split when an episode column exists), with chance level,
     ridge-vs-rotation isometry gap and state-space retrieval error.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from latentlab.report_spatial import compute_spatial_section, render_spatial_section
from latentlab.metrics import (
    _infer_probe_task,
    bootstrap_layer_geometry,
    detect_group_column,
    gaussian_reference,
    paired_r2_difference,
    probe_by_depth,
    procrustes_retrieval,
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
    group_col: str | None = None,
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

    label_low = entry.label.lower()
    is_control = "control" in label_low or "dinov" in label_low or "oracle" in label_low
    is_step0 = int(step) == 0

    # Outcomes are held-out evaluation metrics. Training mini-batch scalars (pred_loss,
    # sigreg_loss, ...) are not outcomes and must not decide the ranking.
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
    }
    training_scalars = {
        "pred_loss": _pick_scalar(scalars, ("pred_loss", "pred_mse", "task_loss")),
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
    g_col = detect_group_column(metadata, group_col)
    probe_groups = metadata.get(g_col) if g_col else None
    if probe_groups is not None and len(probe_groups) != int(meta.get("num_samples") or len(probe_groups)):
        probe_groups, g_col = None, None
    paired_probe_errors: dict[str, dict[str, Any]] = {}
    if req_targets:
        acts = entry.store.load_activations(step, layers)
        for t_col in req_targets:
            p_res = probe_by_depth(
                layers, acts, metadata[t_col], groups=probe_groups,
                include_sample_errors=True,
            )
            p_res["target"] = t_col
            probes[t_col] = p_res
            ref_pl = (p_res.get("per_layer") or {}).get(ref) or {}
            paired_probe_errors[t_col] = {
                "linear": ref_pl.get("sample_sq_error_linear"),
                "knn": ref_pl.get("sample_sq_error_knn"),
                "target_ss": ref_pl.get("target_ss_row"),
            }
            # Within-run paired test for an internal->final probe drop (gates the recommendation).
            peak_layer = p_res.get("peak_layer")
            if (
                peak_layer and peak_layer != ref
                and p_res.get("peak_score") is not None
                and p_res.get("final_score") is not None
                and float(p_res["peak_score"]) > float(p_res["final_score"])
            ):
                peak_pl = (p_res.get("per_layer") or {}).get(peak_layer) or {}
                err_peak = peak_pl.get("sample_sq_error_linear")
                err_final = ref_pl.get("sample_sq_error_linear")
                ts_row = ref_pl.get("target_ss_row") or peak_pl.get("target_ss_row")
                if err_peak and err_final and ts_row:
                    p_res["drop_significance"] = paired_r2_difference(
                        err_peak, err_final, ts_row, groups=probe_groups,
                        n_boot=300, seed=11,
                    )

    primary_probe: dict[str, Any] | None = probes[req_targets[0]] if req_targets else None

    # Bootstrap 95% CIs on final layer Z geometry + exact (N, D) Gaussian null reference
    z_boot_ci: dict[str, Any] = {}
    if compute_bootstrap and not g_ref.get("zero_variance"):
        if acts is None:
            acts = entry.store.load_activations(step, [ref])
        if ref in acts:
            z_boot_ci = bootstrap_layer_geometry(
                acts[ref], n_boot=60, seed=0, groups=probe_groups,
            )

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
    min_cos = g_pen.get("min_grad_cosine")
    final_rt = g_pen.get("final_reg_task_ratio")
    pen = g_pen.get("reg_penetration")

    h_is_cone = _is_true_cone(g_h)
    z_is_cone = _is_true_cone(g_ref)
    significant_drops = []
    for t_col, p_info in probes.items():
        drop = p_info.get("drop_significance") or {}
        if (
            drop.get("ci_low") is not None
            and drop.get("diff") is not None
            and float(drop["diff"]) > 0.0
            and float(drop["ci_low"]) > 0.0
        ):
            significant_drops.append((t_col, p_info, drop))
    cone_harm = bool(significant_drops)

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

    # 2) Cone observations based on CEF + centered effective rank (not raw anisotropy alone).
    #    A cone is only actionable evidence of harm if an internal->Z probe drop is significant (or
    #    held-out outcomes degrade); otherwise it is reported as an observation, not a prescription.
    if h_layer != ref and h_is_cone and not z_is_cone:
        harm_txt = (
            "caída significativa del probe interno→Z" if cone_harm else
            "sin evidencia de daño en el probe interno→Z ni en outcomes retenidos"
        )
        add_rec(
            "high" if cone_harm else "low",
            "masked_cone",
            "Cono interno enmascarado por el proyector/normalización (CEF + erank)",
            f"{h_layer}: CEF={_fmt(h_cef, 3)}, erank={_fmt(h_rank, 1)}, aniso={_fmt(h_aniso, 3)}; "
            f"mientras {ref} aparenta CEF={_fmt(z_cef, 3)}, erank={_fmt(z_rank, 1)}; {harm_txt}.",
            "Experimento a contrastar: probar un puente de capacidad sobre H (p. ej. SADL con warmup) o "
            "reducir la normalización del proyector frente a esta corrida y verificar si mejora el probe "
            "interno o los outcomes. No es una intervención justificada solo por el CEF."
            if cone_harm else
            "Observación geométrica: el cono en H no viene acompañado de una pérdida significativa de "
            "decodificabilidad hacia Z. No cambies λ ni el proyector por este indicador aislado; solo "
            "investígalo como experimento controlado si además fallan probes u outcomes.",
        )
    elif h_is_cone and z_is_cone:
        harm_txt = (
            "caída significativa del probe interno→Z" if cone_harm else
            "sin evidencia de daño en probe ni outcomes retenidos"
        )
        add_rec(
            "high" if cone_harm else "low",
            "global_cone",
            "Colapso de cono global (H y Z confirmados por CEF + erank)",
            f"{h_layer}: CEF={_fmt(h_cef, 3)}, erank={_fmt(h_rank, 1)}; "
            f"{ref}: CEF={_fmt(z_cef, 3)}, erank={_fmt(z_rank, 1)}; {harm_txt}.",
            "Experimento sugerido: comparar una regularización anti-colapso centrada (covarianza, SVReg "
            "o SIGReg con warmup) contra esta corrida y validar con probes y outcomes retenidos."
            if cone_harm else
            "Observación geométrica: sin evidencia de daño en probe/outcomes. Verifica con una corrida "
            "de control antes de cambiar la regularización.",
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

    # 5) Folding vs over-regularization. A linear rank far above the TwoNN intrinsic dimension
    #    is EXPECTED when a world with few degrees of freedom is spread isotropically by the
    #    regularizer; it only signals over-regularization together with evidence of harm.
    gauss_fold = (gauss_ref or {}).get("folding_ratio")
    fold_rel = (float(z_fold) / float(gauss_fold)) if (z_fold is not None and gauss_fold) else None
    fold_high = (
        z_fold is not None
        and z_rank is not None
        and z_rank >= 4.0
        and z_fold >= 4.0
        and (fold_rel is None or fold_rel >= 2.0)
    )
    folded_probe = any(bool(p_info.get("folded_final")) for p_info in probes.values())
    reg_dominates = final_rt is not None and final_rt >= 3.0
    fold_txt = (
        f"Folding en {ref}={_fmt(z_fold, 1)}× (Rank {_fmt(z_rank, 1)} vs TwoNN ID {_fmt(z_id, 1)}"
        + (f"; ref. gaussiana mismo N,D={_fmt(gauss_fold, 1)}×" if gauss_fold else "")
        + ")"
    )
    if fold_high and (folded_probe or reg_dominates):
        ev_parts = [fold_txt]
        if reg_dominates:
            ev_parts.append(f"Reg/Task={_fmt(final_rt, 2)}×")
        if folded_probe:
            ev_parts.append("probe kNN ≫ Lineal en Z")
        add_rec(
            "high",
            "over_regularization_folding",
            "Sobre-regularización probable: variedad plegada con evidencia de daño",
            ", ".join(ev_parts) + ".",
            "El regularizador fuerza curvatura que el readout lineal ya no sigue. Reduce λ_reg (0.5×) o usa warmup "
            "lineal, y confirma con los outcomes (pred/rollout) que la corrida con menos λ no empeora.",
        )
    else:
        if reg_dominates:
            add_rec(
                "medium",
                "reg_dominance",
                "El regularizador domina el gradiente en la cabeza",
                f"Reg/Task={_fmt(final_rt, 2)}× en '{ref}'.",
                "Una razón alta no es daño por sí misma: compárala con los outcomes y con una corrida con λ_reg/2. "
                "Si el resultado no empeora, no hace falta bajar λ.",
            )
        if fold_high:
            add_rec(
                "low",
                "manifold_folding",
                "Rango lineal muy superior a la dimensión intrínseca",
                fold_txt + ".",
                "Esperable si el entorno tiene pocos grados de libertad y el regularizador isotropiza el latente: "
                "la variedad se curva para llenar el espacio. Solo preocupa si el probe lineal cae frente al kNN "
                "o empeoran los outcomes.",
            )
        elif h_fold is not None and h_rank is not None and h_rank >= 4.0 and h_fold >= 3.0:
            add_rec(
                "low",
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

    # 7b) Penetration far above 100% is amplification, not "better" penetration
    if pen is not None and pen >= 5.0:
        add_rec(
            "medium",
            "grad_amplification",
            "Penetración del regularizador ≫ 100%: amplificación de gradiente",
            f"||∇L_reg|| en capas tempranas = {_fmt(pen * 100, 0)}% del valor en la cabeza.",
            "No significa que el regularizador moldee mejor el backbone. Suele venir de normalizaciones (BN/LN) cuyo "
            "jacobiano escala como 1/σ cuando la varianza previa es pequeña, o de un gradiente casi nulo en la cabeza. "
            "Revisa la std pre-normalización y la norma del gradiente en la cabeza antes de interpretar la penetración.",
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

    # 9) Probe drop from internal layer to final Z: only if the paired episode bootstrap CI
    #    of the difference excludes zero (marginal IC overlap or a fixed threshold is not enough).
    for t_col, p_info, drop in significant_drops:
        add_rec(
            "medium",
            f"probe_drop_{t_col}",
            f"Caída de decodificabilidad de '{t_col}' hacia '{ref}'",
            f"pico en '{p_info['peak_layer']}' ({_fmt(p_info['peak_score'], 3)}) → final '{ref}' "
            f"({_fmt(p_info['final_score'], 3)}); Δ={_fmt(drop.get('diff'), 3)} "
            f"[{_fmt(drop.get('ci_low'), 3)}, {_fmt(drop.get('ci_high'), 3)}] (bootstrap pareado por episodio).",
            "Hipótesis: las capas previas capturan mejor el factor físico que la salida proyectada. "
            "Prueba un readout intermedio o un proyector más suave y verifica el Δ pareado y los outcomes.",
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
                "effective_rank_ln": gl.get("effective_rank_ln"),
                "twonn_id": gl.get("intrinsic_dim_twonn"),
                "folding_ratio": gl.get("folding_ratio"),
                "anisotropy": gl.get("anisotropy_raw"),
                "centered_energy_fraction": gl.get("centered_energy_fraction"),
                "pre_bn_std_median": hl.get("pre_bn_std_median"),
                "hidden_variance_fraction": dl.get("hidden_variance_fraction"),
                "residual_update_ratio": hl.get("residual_update_ratio"),
                "token_residual_erank": hl.get("token_residual_erank"),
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
        # Per-sample LayerNorm-style rank (``effective_rank_ln``) when available: in a residual
        # stream, norm growth and a few massive-activation channels shrink the raw erank between
        # blocks without any loss of information, and the next LayerNorm undoes it.
        use_ln = all(r.get("effective_rank_ln") is not None for r in active_flow) and len(active_flow) >= 2
        rank_key = "effective_rank_ln" if use_ln else "effective_rank"
        max_drop = 0.0
        drop_pair = None
        for i in range(1, len(active_flow)):
            r_prev = active_flow[i - 1][rank_key]
            r_cur = active_flow[i][rank_key]
            if r_prev is not None and r_cur is not None and r_prev > 1.0:
                # A layer narrower than the previous rank cannot hold it: only count the part of
                # the drop the new layer had room for (e.g. a 384 -> 192 projector is not a collapse).
                g_cur = geom.get(active_flow[i]["layer"]) or {}
                room = min(int(g_cur.get("n") or 10**9) - 1, int(g_cur.get("dim") or 10**9))
                drop = min(r_prev, float(room)) - r_cur
                if drop > max_drop:
                    max_drop = drop
                    drop_pair = (active_flow[i - 1]["layer"], active_flow[i]["layer"], r_prev, r_cur)
        if drop_pair and max_drop >= 3.0:
            hotspot_layer = drop_pair[1]
            rank_txt = "rango normalizado por muestra" if use_ln else "rango"
            hotspot_reason = (
                f"mayor caída de {rank_txt} en un solo salto (`{drop_pair[0]}` {_fmt(drop_pair[2], 1)} → "
                f"`{drop_pair[1]}` {_fmt(drop_pair[3], 1)})"
            )
        else:
            # A cone only matters as an intervention point if it persists up to H. A cone in the
            # first blocks that later recovers is common (patch embedding + positional terms
            # dominate the residual stream early) and is not a bottleneck.
            internal = [r for r in active_flow if r["layer"] != ref]
            cone_flags = [_is_true_cone(geom.get(r["layer"]) or {}) for r in internal]
            if internal and cone_flags[-1]:
                start = len(cone_flags) - 1
                while start > 0 and cone_flags[start - 1]:
                    start -= 1
                first_cone = internal[start]
                hotspot_layer = first_cone["layer"]
                hotspot_reason = (
                    f"inicio del cono que persiste hasta `{internal[-1]['layer']}` "
                    f"(`CEF={_fmt(first_cone['centered_energy_fraction'], 3)}`, "
                    f"`erank={_fmt(first_cone['effective_rank'], 1)}`)"
                )
                if start == 0:
                    hotspot_reason += (
                        "; empieza en el primer bloque observado: sin una corrida `step 0` no se sabe si la "
                        "entrada ya es un cono por construcción"
                    )

    # Compact per-target probe summary for JSON + Markdown
    probe_summaries: dict[str, dict[str, Any]] = {}
    for t_col, p_info in probes.items():
        ref_p = (p_info.get("per_layer") or {}).get(ref) or {}
        probe_summaries[t_col] = {
            "task": p_info.get("task"),
            "metric": p_info.get("metric"),
            "target_dim": ref_p.get("target_dim"),
            "active_target_dims": ref_p.get("active_target_dims"),
            "per_dim_linear_r2": ref_p.get("per_dim_linear_r2"),
            "per_dim_knn_r2": ref_p.get("per_dim_knn_r2"),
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
            "grouped": bool(p_info.get("grouped")),
            "group_col": g_col if p_info.get("grouped") else None,
            "n_groups": p_info.get("n_groups"),
            "ill_posed": p_info.get("ill_posed"),
            "drop_significance": p_info.get("drop_significance"),
            "per_layer": {
                ln: {
                    "linear": pl.get("linear_score"),
                    "linear_ci": pl.get("linear_ci"),
                    "knn": pl.get("knn_score"),
                    "knn_ci": pl.get("knn_ci"),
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

    if is_step0:
        recs = []
        hotspot_layer = None
        hotspot_reason = "Corrida de inicialización (step 0): línea base sin diagnóstico de capa crítica."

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
        "training_scalars": training_scalars,
        "outcomes": outcomes,
        "probes": probe_summaries,
        "_paired_probe_errors": paired_probe_errors,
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
            "z_sigreg_rn_raw": g_ref.get("sigreg_rn_raw"),
            "z_gaussian_sigreg_rn": (gauss_ref or {}).get("sigreg_rn"),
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

        return sorted(runs, key=probe_key), "Probes Lineal / kNN ↑ (proxy, sin outcomes de evaluación)"

    return runs, "orden de entrada (sin métricas de resultado registradas)"


def _flatten_contract(model: Mapping[str, Any] | None) -> dict[str, Any]:
    """Flatten ``model`` / ``model.contract`` metadata into scalar hyperparameter entries."""
    out: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                child = f"{prefix}.{key}" if prefix else str(key)
                walk(child, item)
        else:
            out[prefix] = value

    for key, value in (model or {}).items():
        if key in {"target_layers", "layer_roles"}:
            continue
        walk(str(key), value)
    return out


def _config_comparability(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Differing hyperparameters plus warnings when a contrast is not single-factor."""
    ignore = {
        "contract.cell", "cell", "id", "label", "directory", "name",
        "step", "steps", "contract.id",
    }
    contracts = {
        r["label"]: _flatten_contract(r.get("model")) for r in runs
    }

    def same_value(a: Any, b: Any) -> bool:
        try:
            return bool(np.array_equal(a, b)) if isinstance(a, (list, tuple, np.ndarray)) else a == b
        except Exception:
            return str(a) == str(b)

    all_keys = sorted({k for c in contracts.values() for k in c})
    varying: list[str] = []
    for key in all_keys:
        if key in ignore or key.endswith(".cell"):
            continue
        vals = [contracts[r["label"]].get(key) for r in runs]
        if any(v is not None for v in vals) and any(
            not same_value(vals[0], v) for v in vals[1:]
        ):
            varying.append(key)
    rows = []
    for r in runs:
        label = r["label"]
        row = {"label": label, "step": r.get("step"), "is_step0": bool(r.get("is_step0"))}
        for key in varying:
            row[key] = contracts[label].get(key)
        rows.append(row)

    warnings: list[str] = []
    seeds = set()
    for r in runs:
        c = contracts[r["label"]]
        for key in ("contract.seed", "seed"):
            if c.get(key) is not None:
                seeds.add(str(c[key]))
                break
    if len(seeds) <= 1:
        seed_txt = next(iter(seeds)) if seeds else "no registrada"
        warnings.append(
            f"Una sola semilla de entrenamiento por condición (semilla={seed_txt}): los IC de los "
            "probes reflejan muestreo de episodios, no variación entre semillas de entrenamiento."
        )

    def _get(contract: Mapping[str, Any], *keys: str) -> Any:
        for key in keys:
            if contract.get(key) is not None:
                return contract[key]
        return None

    trained = [r for r in runs if not r.get("is_step0") and not r.get("is_control")]
    for i in range(len(trained)):
        for j in range(i + 1, len(trained)):
            ra, rb = trained[i], trained[j]
            ca, cb = contracts[ra["label"]], contracts[rb["label"]]
            reg_a = _get(ca, "contract.demand_regularizer", "demand_regularizer")
            reg_b = _get(cb, "contract.demand_regularizer", "demand_regularizer")
            sadl_a = _get(ca, "contract.sadl_weight", "sadl_weight")
            sadl_b = _get(cb, "contract.sadl_weight", "sadl_weight")
            if reg_a is not None and reg_a == reg_b and sadl_a is not None and sadl_b is not None:
                if (float(sadl_a) > 0.0) != (float(sadl_b) > 0.0):
                    pair_diff = [
                        k for k in all_keys
                        if k not in ignore
                        and not k.endswith(".cell")
                        and not same_value(ca.get(k), cb.get(k))
                    ]
                    other = [
                        k for k in pair_diff
                        if k not in {
                            "contract.demand_regularizer", "demand_regularizer",
                            "contract.sadl_weight", "sadl_weight",
                        }
                    ]
                    if other:
                        warnings.append(
                            f"`{ra['label']}` vs `{rb['label']}` comparan con/sin SADL pero además "
                            f"difieren en {', '.join(other)}; el contraste no aísla SADL."
                        )
    if any(k.endswith("sadl_weight") for k in varying):
        weights = sorted({
            str(_get(contracts[r["label"]], "contract.sadl_weight", "sadl_weight"))
            for r in trained
            if _get(contracts[r["label"]], "contract.sadl_weight", "sadl_weight") is not None
        })
        if len(weights) > 1:
            warnings.append(
                "Los pesos SADL difieren entre corridas ("
                + ", ".join(w for w in weights)
                + "): las comparaciones entre regularizadores no comparten λ_SADL; "
                "compara con/sin SADL solo dentro del mismo regularizador de demanda."
            )
    if any(k.endswith("demand_regularizer") for k in varying):
        warnings.append(
            "Las corridas cambian de regularizador de demanda (y habitualmente su peso de salida "
            "sigreg_weight): no es una comparación de un solo factor; revisa la tabla de configuración."
        )
    return {"varying_keys": varying, "rows": rows, "warnings": warnings}


def _holm_adjust(tests: list[dict[str, Any]]) -> None:
    """Holm-Bonferroni adjusted p-values across all tests (in place)."""
    valid = [i for i, t in enumerate(tests) if t.get("p_value") is not None]
    order = sorted(valid, key=lambda i: float(tests[i]["p_value"]))
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        raw = float(tests[idx]["p_value"])
        adj = min(1.0, max(running, (m - rank) * raw))
        running = adj
        tests[idx]["p_adj"] = adj
        tests[idx]["significant"] = bool(
            adj < 0.05
            and tests[idx].get("ci_low") is not None
            and (float(tests[idx]["ci_low"]) > 0.0 or float(tests[idx]["ci_high"]) < 0.0)
        )
    for i, t in enumerate(tests):
        if t.get("p_adj") is None:
            t["p_adj"] = None
            t["significant"] = False


def _paired_probe_contrasts(
    runs: Sequence[Mapping[str, Any]],
    pool: Sequence[Mapping[str, Any]],
    targets: Sequence[str],
    groups: Sequence[Any] | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Paired episode-bootstrap contrasts between runs, with Holm correction."""
    tests: list[dict[str, Any]] = []
    for t_col in targets:
        for metric in ("linear", "knn"):
            available = []
            for r in pool:
                data = ((r.get("_paired_probe_errors") or {}).get(t_col) or {})
                err = data.get(metric)
                ts = data.get("target_ss")
                if err and data.get("target_ss"):
                    score = (
                        (r.get("probes") or {}).get(t_col, {}).get("linear_final")
                        if metric == "linear" else
                        (r.get("probes") or {}).get(t_col, {}).get("knn_final")
                    )
                    available.append((r, err, ts, score))
            available.sort(key=lambda x: -(float(x[3]) if x[3] is not None else -1e9))
            for i in range(len(available)):
                for j in range(i + 1, len(available)):
                    ra, ea, tsa, sa = available[i]
                    rb, eb, tsb, sb = available[j]
                    test = paired_r2_difference(
                        ea, eb, tsa if tsa is not None else tsb,
                        groups=groups, n_boot=1000, seed=17 + len(tests),
                    )
                    tests.append({
                        "target": t_col,
                        "metric": metric,
                        "label_a": ra["label"],
                        "label_b": rb["label"],
                        "score_a": sa,
                        "score_b": sb,
                        **test,
                    })
    # Control the family-wise error rate within each (target, metric) family.
    families: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for test in tests:
        families.setdefault((test["target"], test["metric"]), []).append(test)
    for family in families.values():
        _holm_adjust(family)

    highlights: list[str] = []
    for t_col in targets:
        linear_tests = [t for t in tests if t["target"] == t_col and t["metric"] == "linear"]
        if not linear_tests:
            continue
        significant = [t for t in linear_tests if t.get("significant")]
        top = max(linear_tests, key=lambda t: max(
            float(t.get("score_a") or -1e9), float(t.get("score_b") or -1e9)
        ))
        if significant:
            parts = []
            for t in sorted(significant, key=lambda x: -abs(float(x.get("diff") or 0.0)))[:4]:
                parts.append(
                    f"`{t['label_a']}` vs `{t['label_b']}`: Δ={_fmt(t.get('diff'), 3)} "
                    f"[{_fmt(t.get('ci_low'), 3)}, {_fmt(t.get('ci_high'), 3)}], "
                    f"p_adj={_fmt(t.get('p_adj'), 3)}"
                )
            highlights.append(
                f"**Contrastes pareados por episodio en `{t_col}` (probe lineal, Holm por target/métrica):** "
                + "; ".join(parts) + "."
            )
        else:
            top_label = top["label_a"]
            top_comp = [
                t for t in linear_tests if top_label in (t["label_a"], t["label_b"])
            ]
            comp_parts = [
                f"vs `{t['label_b'] if t['label_a'] == top_label else t['label_a']}` "
                f"Δ={_fmt(t.get('diff') if t['label_a'] == top_label else -float(t.get('diff') or 0.0), 3)} "
                f"[{_fmt(t.get('ci_low'), 3)}, {_fmt(t.get('ci_high'), 3)}], "
                f"p_adj={_fmt(t.get('p_adj'), 3)}"
                for t in top_comp[:6]
            ]
            highlights.append(
                f"**Sin diferencia significativa en `{t_col}` (probe lineal, bootstrap pareado por "
                f"episodio + Holm por target/métrica):** el orden de la tabla es provisional; mayor puntaje "
                f"`{top_label}` (" + "; ".join(comp_parts) + ")."
            )
    return highlights, tests


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    title = report.get("title") or "latentlab Diagnostic Report"
    probe_targets: list[str] = list(report.get("probe_targets") or [])
    runs = report["runs"]

    sec_counter = iter(range(1, 50))

    def sec(text: str) -> str:
        return f"## {next(sec_counter)}. {text}"

    lines.append(f"# {title}")
    lines.append("")
    n_episodes = report.get("n_episodes")
    sample_txt = f"`{runs[0]['num_samples']}` muestras"
    if n_episodes:
        sample_txt += f" · **N efectivo: {n_episodes} episodios**"
    lines.append(
        f"> Generado por `latentlab` · **{len(runs)} corrida(s)** · "
        f"{sample_txt} · "
        f"**Ordenado por:** `{report.get('ranking_basis', '—')}` · "
        f"Probes: `{', '.join(probe_targets) if probe_targets else 'ninguno'}`"
    )
    if report.get("has_outcomes") is False:
        lines.append(
            ">\n> ⚠ **Sin outcomes de evaluación retenidos** (norm_pred_mse / rollout / plan_error): "
            "el orden usa probes como proxy y no mide calidad de planificación ni predicción multi-paso."
        )
    if report.get("disabled_diagnostics"):
        lines.append(
            ">\n> Diagnósticos no disponibles: " + "; ".join(report["disabled_diagnostics"]) + "."
        )
    capture_pools = sorted({
        str((r.get("model") or {}).get("pool"))
        for r in runs if (r.get("model") or {}).get("pool")
    })
    layer_roles = (runs[0].get("model") or {}).get("layer_roles") or {}
    h_role = layer_roles.get(runs[0].get("h_layer")) if isinstance(layer_roles, Mapping) else None
    if capture_pools:
        role_txt = f" · H=`{runs[0].get('h_layer')}` ({h_role})" if h_role else ""
        lines.append(
            f">\n> Captura declarada: pooling=`{'/'.join(capture_pools)}`{role_txt}."
        )
    elif h_role:
        lines.append(f">\n> Capa H declarada: `{runs[0].get('h_layer')}` ({h_role}).")
    first_probe = next(iter((runs[0].get("probes") or {}).values()), None)
    if first_probe is not None:
        if first_probe.get("grouped"):
            lines.append(
                f">\n> Probes con CV agrupada por `{first_probe.get('group_col')}` "
                f"({first_probe.get('n_groups')} episodios; ningún episodio en train y validación a la vez), "
                "α elegido con CV anidada e IC por bootstrap de episodios. Objetivos multi-D estandarizados "
                "por dimensión; R² por componente en JSON."
            )
        else:
            lines.append(
                ">\n> ⚠ Probes con CV por muestra: no hay columna de episodio. Si las muestras son frames de "
                "trayectorias, los frames vecinos caen en train y validación a la vez e inflan sobre todo el kNN "
                "(y con él las alertas de información plegada). Registra `episode` o usa `--group-col`."
            )
    z_dim = runs[0].get("z_dim")
    if n_episodes and z_dim and int(z_dim) > 2 * int(n_episodes):
        lines.append(
            f">\n> ⚠ N efectivo pequeño frente a la dimensión: `D={z_dim}` con `{n_episodes}` episodios. "
            "Rango, R_N, TwoNN y las proyecciones PCA de Procrustes tienen pocos grados de libertad reales; "
            "interprétalos como descriptivos."
        )
    ill = sorted({t for r in runs for t, ps in (r.get("probes") or {}).items() if ps.get("ill_posed")})
    if ill:
        lines.append(
            f">\n> ⚠ Probe mal planteado para `{', '.join(ill)}`: sus clases no aparecen en los folds de "
            "entrenamiento (p. ej. el id de episodio con split por episodio). No se reporta un puntaje; usa una "
            "variable de estado."
        )
    lines.append("")

    # 1. RESULTS / PROXY TABLE (outcomes if present; otherwise probes clearly marked as proxy)
    lines.append(sec(
        "Resultados primero (deciden el ranking)" if report.get("has_outcomes") else
        "Resultados primero — SIN outcomes de evaluación: ranking provisional por probe (proxy)"
    ))
    lines.append("")
    has_pred = any(r["outcomes"].get("norm_pred_mse") is not None for r in runs)
    has_rollout = any(r["outcomes"].get("rollout_mse_h5") is not None for r in runs)
    has_plan = any(r["outcomes"].get("plan_error") is not None for r in runs)
    if not (has_pred or has_rollout or has_plan):
        lines.append(
            "*No hay MSE de predicción retenido, rollout ni error de planning: esta tabla ordena por probes "
            "de estado (proxy), no por outcomes del world model.*"
        )
        lines.append("")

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
    lines.append(sec("Geometría explicativa, Pre-BN std y referencia Gaussiana (mismo N y D)"))
    lines.append("")
    geo_hdr = [
        "Corrida",
        "Step",
        "H Rank",
        "Z Rank [95% CI]",
        "H CEF",
        "Z CEF",
        "Pre-BN std",
        "TwoNN (H/Z, sin mismo ep.)",
        "Z Fold",
        "R_N forma (diag. SIGReg)",
        "R_N crudo (diag. SIGReg)",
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
            _fmt(m.get("z_sigreg_rn_raw"), 2),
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
                            _fmt(gr.get("sigreg_rn"), 2),
                            "—",
                            "—",
                        ]
                    )
                    + " |"
                )
    lines.append("")
    lines.append(
        "*R_N forma / crudo*: diagnóstico específico de la familia SIGReg (Epps-Pulley), no una medida de "
        "calidad entre regularizadores. Se calcula sobre el latente centrado y escalado (forma) o crudo "
        "(offset+escala); compáralo solo contra la referencia Gaussiana del mismo N,D con el mismo "
        "preprocesamiento (no se usa el piso analítico antiguo). TwoNN excluye vecinos del mismo episodio "
        "cuando hay columna de episodio; el folding y los CEF/rango son descriptores, no ganadores."
    )
    lines.append("")

    # Configuration comparability table (hyperparameters that differ across runs).
    config = report.get("config") or {}
    if config.get("rows"):
        lines.append(sec("Configuración y comparabilidad de las corridas"))
        lines.append("")
        keys = list(config.get("varying_keys") or [])
        if keys:
            hdr = ["Corrida", "Step"] + [f"`{k}`" for k in keys]
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("| " + " | ".join(["---", "---:"] + ["---"] * len(keys)) + " |")
            for row in config["rows"]:
                vals = [f"**{row['label']}**", str(row.get("step", "—"))]
                for key in keys:
                    v = row.get(key)
                    vals.append("—" if v is None else (str(v) if isinstance(v, (str, int, float, bool)) else json.dumps(v, ensure_ascii=False)))
                lines.append("| " + " | ".join(vals) + " |")
        else:
            lines.append("Sin hiperparámetros registrados que difieran entre corridas (o contratos no presentes).")
        for warning in config.get("warnings") or []:
            lines.append(f"- ⚠ {warning}")
        lines.append("")

    # Cross-run alignment (held-out Procrustes retrieval)
    alignment = report.get("alignment")
    if alignment and alignment.get("rows"):
        lines.extend(_render_alignment_section(alignment, sec))

    lines.extend(render_spatial_section(report.get("spatial"), sec))

    # Cross-run highlights (descriptive; probes/outcomes decide)
    highlights = report.get("highlights") or []
    if highlights:
        lines.append(sec("Comparativa rápida (lectura; la geometría describe, no decide)"))
        lines.append("")
        for h in highlights:
            lines.append(f"- {h}")
        lines.append("")

    # 4. Per-run evidence-backed diagnosis & recommendations
    lines.append(sec("Diagnóstico y experimentos sugeridos por corrida"))
    lines.append("")
    for r in runs:
        m = r["metrics"]
        lines.append(f"### {r['label']} (`step {r['step']}`, `H={r['h_layer']}`, `Z={r['ref_layer']}`)")
        if r.get("is_step0"):
            lines.append(
                "- Corrida de inicialización (step 0): se usa como línea base; "
                "no se emiten recomendaciones ni capa crítica para un modelo sin entrenar."
            )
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
        if r.get("delta_vs_init"):
            base_label = report.get("init_label") or "init"
            h_delta = (r["delta_vs_init"].get(r["h_layer"]) or {})
            z_delta = (r["delta_vs_init"].get(r["ref_layer"]) or {})
            lines.append(
                f"- Δ vs `{base_label}` (step 0): H Rank={_fmt(h_delta.get('effective_rank'), 1)}, "
                f"H CEF={_fmt(h_delta.get('centered_energy_fraction'), 3)}, "
                f"H TwoNN={_fmt(h_delta.get('twonn_id'), 1)}; "
                f"Z Rank={_fmt(z_delta.get('effective_rank'), 1)}, "
                f"Z CEF={_fmt(z_delta.get('centered_energy_fraction'), 3)}."
            )
        recs = r.get("recommendations") or []
        if not r.get("is_step0"):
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
    lines.append(sec("Flujo capa por capa (`Flow`) y probes por profundidad"))
    lines.append("")
    has_init_deltas = any(bool(r.get("delta_vs_init")) for r in runs)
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
                f"- **Capa de interés (hipótesis a verificar; no intervención automática):** "
                f"`{r['hotspot_layer']}` — {r['hotspot_reason']}."
            )
        lines.append("")
        flow_hdr = [
            "Capa", "Rank", "Rank LN", "TwoNN", "CEF", "Pre-BN std", "Hidden %",
            "Grad Cos", "ρ (R/T)", "Cancel %",
        ]
        if has_init_deltas:
            flow_hdr.extend(["ΔRank vs init", "ΔCEF vs init"])
        lines.append("| " + " | ".join(flow_hdr) + " |")
        lines.append("| " + " | ".join(["---"] + ["---:"] * (len(flow_hdr) - 1)) + " |")
        for fp in r.get("flow_profile") or []:
            zv_tag = " *(const)*" if fp.get("zero_variance") else ""
            delta = (r.get("delta_vs_init") or {}).get(fp["layer"]) or {}
            row = [
                f"`{fp['layer']}`{zv_tag}",
                _fmt(fp["effective_rank"], 1),
                _fmt(fp.get("effective_rank_ln"), 1),
                _fmt(fp["twonn_id"], 1),
                _fmt(fp["centered_energy_fraction"], 3),
                _fmt(fp["pre_bn_std_median"], 3),
                f"{fp['hidden_variance_fraction'] * 100:.0f}%" if fp["hidden_variance_fraction"] is not None else "—",
                _fmt(fp["grad_cosine"], 2),
                f"{_fmt(fp['reg_to_task_ratio'], 2)}×" if fp["reg_to_task_ratio"] is not None else "—",
                f"{fp['cancel_ratio'] * 100:.0f}%" if fp["cancel_ratio"] is not None else "—",
            ]
            if has_init_deltas:
                row.extend([
                    _fmt(delta.get("effective_rank"), 1),
                    _fmt(delta.get("centered_energy_fraction"), 3),
                ])
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.append(
        "*Probes por profundidad*: cada capa incluye IC 95% (bootstrap de episodios) y R² por componente en "
        "`report.json` (`probes.<target>.per_layer`). La regla de caída interno→Z solo se emite si el "
        "contraste pareado por episodio excluye cero."
    )
    lines.append("")

    # 6. Copy-paste prompt block for LLM
    lines.append(
        "*Rank LN*: rango efectivo tras normalizar cada muestra (media 0, varianza 1 entre features, como un "
        "LayerNorm sin parámetros). Si el Rank cae entre bloques pero el Rank LN no, la caída viene del "
        "crecimiento de la norma del residual o de canales con activaciones masivas, no de pérdida de información."
    )
    lines.append("")

    lines.append(sec("Prompt listo para enviar a un LLM"))
    lines.append("")
    lines.append("```text")
    lines.append(
        "Actúa como investigador en aprendizaje autosupervisado / JEPA / world models. "
        "Con base en el siguiente diagnóstico"
        + ("" if report.get("has_outcomes") else " (sin outcomes de evaluación: el ranking usa probes como proxy)")
        + " (probes Lineal vs kNN por capa, CEF, pre-BN std, configuración y flujo de gradientes), "
        "propón 3 hipótesis concretas para el próximo experimento y señala qué comparaciones son confundidas."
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
    if alignment and alignment.get("rows"):
        lines.append("")
        lines.append(
            f"Alineación Procrustes retenida vs {alignment['reference']} "
            f"(azar top-1={_fmt(alignment.get('chance_top1'), 3)}):"
        )
        for row in alignment["rows"]:
            z = row.get("z") or {}
            if z.get("top1") is None:
                continue
            lines.append(
                f"- {row['label']} [step {row['step']}]: Z top1={_fmt(z.get('top1'), 3)}, "
                f"top10={_fmt(z.get('top10'), 3)}, gap_isometria={_fmt(z.get('isometry_gap_top1'), 3)}, "
                f"err_estado={_fmt(z.get('state_err_top1'), 3)}"
            )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


_ALIGN_KEYS = (
    "top1",
    "top1_std",
    "top10",
    "mrr",
    "match_cos",
    "top1_ridge",
    "isometry_gap_top1",
    "isometry_gap_cos",
    "null_permuted_top1",
    "lift_over_chance",
    "state_err_top1",
    "group_top1",
    "group_chance",
    "k_dims",
    "n_fit",
    "n_test",
    "repeats",
    "grouped",
    "n_groups",
)


def _compact_alignment(res: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not res or res.get("top1") is None:
        return {"warnings": list((res or {}).get("warnings") or [])} if res else None
    out = {k: res.get(k) for k in _ALIGN_KEYS}
    out["chance_top1"] = (res.get("chance") or {}).get("top1")
    out["chance_top10"] = (res.get("chance") or {}).get("top10")
    out["warnings"] = list(res.get("warnings") or [])
    return out


def _state_matrix_from_metadata(
    metadata: Mapping[str, Any], cols: Sequence[str], n: int, *, skip_categorical: bool = False
) -> tuple[np.ndarray | None, list[str]]:
    """Concatenate numeric metadata columns (scalars or vectors), z-scored per dimension."""
    blocks: list[np.ndarray] = []
    used: list[str] = []
    for col in cols:
        vals = metadata.get(col)
        if vals is None or len(vals) != n:
            continue
        if skip_categorical and _infer_probe_task(vals) == "classification":
            continue  # class ids are not coordinates: distances between them mean nothing
        try:
            arr = np.asarray(vals, dtype=np.float64).reshape(n, -1)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(arr).all():
            continue
        std = arr.std(axis=0)
        keep = std > 1e-12
        if not np.any(keep):
            continue
        blocks.append((arr[:, keep] - arr[:, keep].mean(axis=0)) / std[keep])
        used.append(str(col))
    if not blocks:
        return None, []
    return np.concatenate(blocks, axis=1), used


def _compute_alignment(
    runs: list[dict[str, Any]],
    entry_of: Mapping[int, ReportRunInput],
    *,
    probe_targets: Sequence[str],
    group_col: str | None = None,
    state_col: str | Sequence[str] | None = None,
    align_ref: str | None = None,
    n_repeats: int = 5,
) -> dict[str, Any] | None:
    """Held-out Procrustes retrieval of every run against one reference run (Z and H layers)."""
    if len(runs) < 2:
        return None
    ref_run = None
    if align_ref:
        ref_run = next((r for r in runs if r["label"] == align_ref or r["id"] == align_ref), None)
    if ref_run is None:
        ref_run = next((r for r in runs if r.get("is_control")), None)
    if ref_run is None:
        ref_run = next((r for r in runs if not r.get("is_step0")), runs[0])

    notes: list[str] = []
    ref_entry = entry_of[id(ref_run)]
    ref_meta = ref_entry.store.read_meta()
    metadata = ref_meta.get("metadata") or {}
    n = int(ref_run["num_samples"])

    g_col = detect_group_column(metadata, group_col)
    if group_col and g_col is None:
        notes.append(f"La columna de grupos `{group_col}` no existe en la metadata.")
    groups = list(metadata[g_col]) if g_col and len(metadata.get(g_col) or []) == n else None
    if groups is None:
        g_col = None
        notes.append(
            "Sin columna de episodio: split aleatorio por muestra. Con frames consecutivos esto deja "
            "casi-duplicados a ambos lados del split; registra `episode` en la metadata o usa `--group-col`."
        )

    if state_col:
        s_cols = [state_col] if isinstance(state_col, str) else list(state_col)
    else:
        s_cols = list(probe_targets)
    states, state_used = _state_matrix_from_metadata(metadata, s_cols, n, skip_categorical=not state_col)

    def _load(run: dict[str, Any], layer: str) -> np.ndarray | None:
        entry = entry_of[id(run)]
        acts = entry.store.load_activations(run["step"], [layer])
        return acts.get(layer)

    ref_z = _load(ref_run, ref_run["ref_layer"])
    ref_h = _load(ref_run, ref_run["h_layer"]) if ref_run["h_layer"] != ref_run["ref_layer"] else None

    rows: list[dict[str, Any]] = []
    for r in runs:
        if r is ref_run:
            continue
        row: dict[str, Any] = {
            "label": r["label"],
            "id": r["id"],
            "step": r["step"],
            "is_control": bool(r.get("is_control")),
            "is_step0": bool(r.get("is_step0")),
            "z": None,
            "h": None,
            "skipped": None,
        }
        if int(r["num_samples"]) != n:
            row["skipped"] = f"{r['num_samples']} muestras vs {n} en la referencia"
            rows.append(row)
            continue
        if g_col is not None:
            other_meta = entry_of[id(r)].store.read_meta().get("metadata") or {}
            other_groups = other_meta.get(g_col)
            if other_groups is not None and [str(v) for v in other_groups] != [str(v) for v in groups]:
                row["skipped"] = f"la columna `{g_col}` no coincide: las muestras no están alineadas"
                rows.append(row)
                continue
        z = _load(r, r["ref_layer"])
        if z is not None and ref_z is not None:
            row["z"] = _compact_alignment(
                procrustes_retrieval(ref_z, z, groups=groups, states=states, n_repeats=n_repeats)
            )
        if ref_h is not None and r["h_layer"] != r["ref_layer"]:
            h = _load(r, r["h_layer"])
            if h is not None:
                row["h"] = _compact_alignment(
                    procrustes_retrieval(ref_h, h, groups=groups, states=states, n_repeats=n_repeats)
                )
        rows.append(row)

    first = next((row["z"] for row in rows if row.get("z") and row["z"].get("top1") is not None), None)
    has_step0 = any(bool(r.get("is_step0")) for r in runs)
    if not has_step0:
        notes.append(
            "Falta una corrida `step 0` (encoder sin entrenar): sin ella no se sabe cuánta alineación "
            "viene solo de la arquitectura y de los píxeles."
        )

    # All-pairs alignment matrix (including init) so no arbitrary reference drives the comparison.
    labels = [r["label"] for r in runs]
    n_runs = len(runs)
    top1_matrix: list[list[float | None]] = [[None] * n_runs for _ in range(n_runs)]
    state_matrix_err: list[list[float | None]] = [[None] * n_runs for _ in range(n_runs)]
    z_cache: dict[int, np.ndarray | None] = {}
    meta_cache: dict[int, Mapping[str, Any]] = {}
    for idx, r in enumerate(runs):
        if int(r["num_samples"]) != n:
            z_cache[idx] = None
            meta_cache[idx] = {}
            continue
        z_cache[idx] = _load(r, r["ref_layer"])
        meta_cache[idx] = entry_of[id(r)].store.read_meta().get("metadata") or {}
        top1_matrix[idx][idx] = 1.0
        state_matrix_err[idx][idx] = 0.0
    for i in range(n_runs):
        if z_cache.get(i) is None:
            continue
        for j in range(i + 1, n_runs):
            if z_cache.get(j) is None:
                continue
            if g_col is not None:
                gi = meta_cache[i].get(g_col)
                gj = meta_cache[j].get(g_col)
                if gi is not None and gj is not None and [str(v) for v in gi] != [str(v) for v in gj]:
                    continue
            pair_res = procrustes_retrieval(
                z_cache[i], z_cache[j], groups=groups, states=states,
                n_repeats=3, seed=0, with_ridge=False, with_null=False,
            )
            top1_matrix[i][j] = top1_matrix[j][i] = pair_res.get("top1")
            state_matrix_err[i][j] = state_matrix_err[j][i] = pair_res.get("state_err_top1")
    return {
        "reference": ref_run["label"],
        "reference_id": ref_run["id"],
        "reference_step": ref_run["step"],
        "group_col": g_col,
        "n_groups": (first or {}).get("n_groups"),
        "state_cols": state_used,
        "k_dims": (first or {}).get("k_dims"),
        "n_test": (first or {}).get("n_test"),
        "chance_top1": (first or {}).get("chance_top1"),
        "rows": rows,
        "notes": notes,
        "matrix": {
            "labels": labels,
            "top1": top1_matrix,
            "state_err_top1": state_matrix_err,
        },
    }


def _ci_bounds(ci: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    if not ci:
        return None, None
    lo = ci.get("ci_low") if ci.get("ci_low") is not None else ci.get("lo")
    hi = ci.get("ci_high") if ci.get("ci_high") is not None else ci.get("hi")
    return lo, hi


def _probe_tie_highlights(pool: list[dict[str, Any]], probe_targets: Sequence[str]) -> list[str]:
    """Per-target linear probe winner, flagged as a statistical tie when 95% CIs overlap."""
    out: list[str] = []
    for t_col in probe_targets:
        cands = []
        for r in pool:
            ps = (r.get("probes") or {}).get(t_col) or {}
            if ps.get("linear_final") is not None:
                cands.append((r["label"], float(ps["linear_final"]), ps.get("linear_ci")))
        if len(cands) < 2:
            continue
        cands.sort(key=lambda c: c[1], reverse=True)
        win_label, win_val, win_ci = cands[0]
        win_lo, _ = _ci_bounds(win_ci)
        if win_lo is None:
            continue
        tied = []
        for label, val, ci in cands[1:]:
            _, hi = _ci_bounds(ci)
            if hi is not None and hi >= win_lo:
                tied.append(f"`{label}` ({_fmt_ci(val, ci, 3)})")
        if tied:
            out.append(
                f"**Empate estadístico en `{t_col}` (probe lineal):** `{win_label}` ({_fmt_ci(win_val, win_ci, 3)}) "
                f"no se separa de {', '.join(tied)}: los IC 95% se solapan, la diferencia no es concluyente con este N."
            )
    return out


_ALIGN_WARNING_TXT = {
    "no_groups": "split aleatorio (sin episodios)",
    "pca_reduced": "PCA reducido",
    "few_test_samples": "pocas muestras de test",
    "few_fit_samples": "pocas muestras de ajuste",
    "group_split_fallback": "split por grupos no posible",
    "zero_variance": "varianza cero",
    "too_few_samples": "muy pocas muestras",
    "states_ignored": "estados no numéricos",
}


def _render_alignment_section(alignment: Mapping[str, Any], sec: Any) -> list[str]:
    lines: list[str] = []
    lines.append(sec("Alineación entre corridas (Procrustes con datos retenidos)"))
    lines.append("")
    split_txt = (
        f"split por `{alignment['group_col']}` ({alignment.get('n_groups') or '?'} episodios)"
        if alignment.get("group_col")
        else "split aleatorio por muestra"
    )
    state_txt = (
        f"estados: `{', '.join(alignment['state_cols'])}`" if alignment.get("state_cols") else "sin estados"
    )
    lines.append(
        f"> Referencia de la tabla detallada: **{alignment['reference']}** (`step {alignment['reference_step']}`) · {split_txt} · "
        f"{state_txt} · `k={alignment.get('k_dims') or '—'}` dims PCA · "
        f"≈`{alignment.get('n_test') or '—'}` muestras de test · azar top-1 = `{_fmt(alignment.get('chance_top1'), 3)}`"
    )
    lines.append(
        "> La referencia solo ordena la tabla detallada; usa la matriz todos contra todos para comparar "
        "geometrías sin asumir que una corrida es el patrón."
    )
    lines.append("")
    matrix = alignment.get("matrix") or {}
    matrix_labels = list(matrix.get("labels") or [])
    matrix_top1 = matrix.get("top1") or []
    if matrix_labels and matrix_top1:
        lines.append("### Matriz Z top-1 (Procrustes retenido, todos contra todos)")
        lines.append("")
        lines.append("| Corrida | " + " | ".join(matrix_labels) + " |")
        lines.append("| --- | " + " | ".join(["---:"] * len(matrix_labels)) + " |")
        for i, label in enumerate(matrix_labels):
            row_vals = []
            for j in range(len(matrix_labels)):
                if i == j:
                    row_vals.append("—")
                else:
                    v = matrix_top1[i][j]
                    row_vals.append(_fmt(v, 3) if v is not None else "—")
            lines.append("| " + " | ".join([f"**{label}**"] + row_vals) + " |")
        lines.append("")
        lines.append("*Sin flechas ni orden:* cada celda es el top-1 recíproco de la rotación Procrustes retenida entre dos corridas; la diagonal se omite. El error en estado por par está en `report.json` (`alignment.matrix.state_err_top1`).")
        lines.append("")
    hdr = [
        "Corrida",
        "Step",
        "Z top-1",
        "Z top-10",
        "Z cos",
        "Gap isometría",
        "Z err. estado",
        "Z episodio top-1",
        "H top-1",
        "H err. estado",
        "Null top-1",
    ]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(hdr) - 1)) + " |")
    warn_set: set[str] = set()
    for row in alignment["rows"]:
        tag = " `[CONTROL]`" if row.get("is_control") else (" `[STEP 0]`" if row.get("is_step0") else "")
        if row.get("skipped"):
            lines.append(
                "| " + " | ".join([f"**{row['label']}**{tag}", str(row["step"])] + [f"omitida: {row['skipped']}"] + ["—"] * (len(hdr) - 3)) + " |"
            )
            continue
        z = row.get("z") or {}
        h = row.get("h") or {}
        warn_set.update(z.get("warnings") or [])
        top1_txt = _fmt(z.get("top1"), 3)
        if z.get("top1_std") is not None and z.get("top1") is not None:
            top1_txt += f" ±{_fmt(z.get('top1_std'), 3)}"
        gap = z.get("isometry_gap_top1")
        gap_txt = _fmt(gap, 3) if gap is not None else "—"
        if gap is not None and gap >= 0.15:
            gap_txt += " ⚠"
        grp = z.get("group_top1")
        grp_txt = f"{_fmt(grp, 3)} (azar {_fmt(z.get('group_chance'), 3)})" if grp is not None else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"**{row['label']}**{tag}",
                    str(row["step"]),
                    top1_txt,
                    _fmt(z.get("top10"), 3),
                    _fmt(z.get("match_cos"), 3),
                    gap_txt,
                    _fmt(z.get("state_err_top1"), 3),
                    grp_txt,
                    _fmt(h.get("top1"), 3),
                    _fmt(h.get("state_err_top1"), 3),
                    _fmt(z.get("null_permuted_top1"), 3),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        "*Cómo leerla:* cada corrida se alinea con la referencia mediante una rotación ajustada en un subconjunto "
        "y evaluada en muestras (episodios) no vistas. top-1 cerca del azar = geometrías distintas; "
        "*Gap isometría* = top-1 con un mapa lineal general menos top-1 con rotación (≥0.15: relación lineal pero no "
        "una rotación); *err. estado* = distancia en el estado real entre la consulta y lo recuperado, relativa a la "
        "distancia media (0 perfecto, ≈1 azar). Compara siempre contra la fila `STEP 0`: un encoder sin entrenar ya "
        "conserva parte de la geometría de los píxeles."
    )
    if warn_set:
        lines.append("")
        lines.append(
            "*Avisos:* " + ", ".join(sorted(_ALIGN_WARNING_TXT.get(w, w) for w in warn_set)) + "."
        )
    for note in alignment.get("notes") or []:
        lines.append(f"- {note}")
    lines.append("")
    return lines


def build_report(
    entries: Sequence[ReportRunInput],
    *,
    title: str | None = None,
    probe_target: str | None = None,
    probe_targets: Sequence[str] | None = None,
    compute_bootstrap: bool = True,
    align: bool = True,
    group_col: str | None = None,
    state_col: str | Sequence[str] | None = None,
    align_ref: str | None = None,
    spatial: bool = True,
    grid_cells: int = 4,
) -> dict[str, Any]:
    """Generate a structured outcome-first JSON + Markdown diagnostic report across 1 or N runs.

    With ``spatial=True`` adds a positive control from pixel thumbnails, spatial probes on stored
    tokens (pooled vs patch mean vs ``grid_cells x grid_cells`` grid) and attention-per-block
    diagnostics (head shape and, with object masks, CLS attention on each object).

    With ``align=True`` and >= 2 runs, adds held-out Procrustes retrieval of every run against a
    reference run (``align_ref`` label, else the first control, else the best trained run).
    ``group_col`` names the episode column (auto-detected: episode, episode_id, traj_id, ...);
    ``state_col`` the ground-truth state column(s) used for state-space retrieval error (default:
    the numeric probe targets).
    """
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
        # Prefer multi-dim vector state targets (e.g. agent_xy, block_pose) if present. Never pick
        # bookkeeping columns: the episode id is not a state, and with an episode-grouped split
        # it cannot be probed at all (every held-out class is unseen).
        g_auto = detect_group_column(metadata, group_col)
        skip = {g_auto, "t", "timestep", "time_step", "frame", "frame_idx", "frame_id", "frame_index", "step", "index"}
        cand = [c for c in cols if c not in skip]
        vec_cols = [c for c in cand if metadata.get(c) and isinstance(metadata[c][0], (list, tuple))]
        if vec_cols:
            resolved_targets = vec_cols[:3]
        elif cand:
            resolved_targets = [str(cand[0])]

    resolved_primary = resolved_targets[0] if resolved_targets else None

    runs = [
        _diagnose_single_run(
            e,
            probe_target=resolved_primary,
            probe_targets=resolved_targets,
            compute_bootstrap=compute_bootstrap,
            group_col=group_col,
        )
        for e in entries
    ]
    entry_of = {id(r): e for r, e in zip(runs, entries)}
    runs, ranking_basis = _sort_runs_by_outcome(runs)
    alignment = (
        _compute_alignment(
            runs,
            entry_of,
            probe_targets=resolved_targets,
            group_col=group_col,
            state_col=state_col,
            align_ref=align_ref,
        )
        if align and len(runs) >= 2
        else None
    )
    spatial_sec = (
        compute_spatial_section(
            runs,
            lambda run: entry_of[id(run)].store,
            targets=resolved_targets,
            group_col=group_col,
            grid_cells=grid_cells,
        )
        if spatial
        else None
    )
    # Align probe error arrays by sample using the episode column of the primary metadata.
    paired_groups = None
    g_alignment = detect_group_column(metadata or {}, group_col)
    if g_alignment and metadata and len(metadata.get(g_alignment) or []) == int(runs[0].get("num_samples", 0)):
        paired_groups = metadata.get(g_alignment)

    # Configuration comparability table + warnings (differing hyperparameters, single seed).
    config = _config_comparability(runs)

    # Use the step-0 run as an explicit baseline: deltas per layer and no recommendations for init.
    init_run = next((r for r in runs if r.get("is_step0")), None)
    if init_run is not None:
        init_profile = {
            fp["layer"]: fp for fp in (init_run.get("flow_profile") or [])
        }
        for r in runs:
            if r is init_run:
                continue
            deltas: dict[str, dict[str, float | None]] = {}
            for fp in r.get("flow_profile") or []:
                base = init_profile.get(fp["layer"])
                if not base:
                    continue
                deltas[fp["layer"]] = {
                    key: (
                        float(fp[key]) - float(base[key])
                        if fp.get(key) is not None and base.get(key) is not None
                        else None
                    )
                    for key in (
                        "effective_rank", "effective_rank_ln", "centered_energy_fraction",
                        "twonn_id", "folding_ratio", "hidden_variance_fraction",
                    )
                }
            r["delta_vs_init"] = deltas
            if r.get("hotspot_reason"):
                r["hotspot_reason"] = r["hotspot_reason"].replace(
                    "; empieza en el primer bloque observado: sin una corrida `step 0` no se sabe si la "
                    "entrada ya es un cono por construcción",
                    f"; empieza en el primer bloque observado (línea base: `{init_run['label']}` step 0)",
                )

    # Cross-run winner / trade-off highlights (excluding controls & step 0 from trained winners where possible)
    trained_runs = [r for r in runs if not r.get("is_control") and not r.get("is_step0")]
    pool = trained_runs if len(trained_runs) >= 2 else runs
    highlights: list[str] = []
    paired_tests: list[dict[str, Any]] = []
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
        b_cos = best("min_grad_cosine", "max")

        if b_roll:
            highlights.append(f"**Mejor rollout 5-pasos (↓):** `{b_roll[0]}` (`{_fmt(b_roll[1], 4)}`).")
        if b_pred:
            highlights.append(f"**Mejor predicción normalizada 1-paso (↓):** `{b_pred[0]}` (`{_fmt(b_pred[1], 4)}`).")
        if b_plan:
            highlights.append(f"**Menor error de planificación (↓):** `{b_plan[0]}` (`{_fmt(b_plan[1], 4)}`).")
        if b_lin:
            highlights.append(f"**Mayor probe Lineal promedio (↑):** `{b_lin[0]}` (`{_fmt(b_lin[1], 3)}`).")
        if b_knn and (not b_lin or b_knn[0] != b_lin[0]):
            highlights.append(f"**Mayor probe kNN promedio (↑):** `{b_knn[0]}` (`{_fmt(b_knn[1], 3)}`).")
        if b_cos:
            highlights.append(f"**Menor conflicto de gradientes (`min cos`):** `{b_cos[0]}` (`{_fmt(b_cos[1], 2)}`).")

        paired_highlights, paired_tests = _paired_probe_contrasts(
            runs, pool, resolved_targets, paired_groups,
        )
        highlights.extend(paired_highlights)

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

        # Geometry descriptors are descriptive only; no winner is declared for them.

    for r in runs:
        r.pop("_paired_probe_errors", None)

    has_outcomes = any(
        r["outcomes"].get(key) is not None
        for r in runs
        for key in ("norm_pred_mse", "rollout_mse_h5", "plan_error")
    )
    n_episodes = None
    for r in runs:
        for ps in (r.get("probes") or {}).values():
            if ps.get("grouped") and ps.get("n_groups") is not None:
                n_episodes = int(ps["n_groups"])
                break
        if n_episodes is not None:
            break
    if n_episodes is None and alignment is not None:
        n_episodes = alignment.get("n_groups")
    disabled: list[str] = []
    if not any(
        (fp.get("grad_cosine") is not None)
        for r in runs for fp in (r.get("flow_profile") or [])
    ):
        disabled.append("Gradientes Task vs Reg (requiere losses_fn)")
    if not any((r.get("pre_bn") or {}).get("std_median") is not None for r in runs):
        disabled.append("Pre-BN std (sin captura de BatchNorm/pre-BN)")
    if not has_outcomes:
        disabled.append(
            "Outcomes de evaluación retenidos (norm_pred_mse / rollout / plan_error): "
            "el ranking usa probes como proxy"
        )

    report = {
        "title": title or (" vs ".join(r["label"] for r in runs[:5]) if len(runs) > 1 else runs[0]["label"]),
        "probe_target": resolved_primary,
        "probe_targets": resolved_targets,
        "ranking_basis": ranking_basis,
        "has_outcomes": has_outcomes,
        "n_samples": int(runs[0]["num_samples"]),
        "n_episodes": n_episodes,
        "init_label": init_run["label"] if init_run is not None else None,
        "config": config,
        "paired_probe_tests": paired_tests,
        "disabled_diagnostics": disabled,
        "highlights": highlights,
        "alignment": alignment,
        "spatial": spatial_sec,
        "runs": runs,
    }
    report["markdown"] = _render_markdown(report)
    return report
