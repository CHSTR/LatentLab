"""Report section: positive control from pixels, spatial (token) probes and attention per block.

Dataset-agnostic: targets come from the run metadata, object masks from ``RunStore.set_masks``
with free names, token layouts from the stored summaries. Nothing assumes PushT.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from latentlab.metrics import detect_group_column
from latentlab.spatial import (
    cls_attention_on_masks,
    images_to_pixel_features,
    pixel_control_probe,
    spatial_probe_layer,
)

SIGNAL_MIN = 0.05  # R^2 / balanced-accuracy excess treated as "some signal"


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def _ci(res: Mapping[str, Any] | None, key: str = "linear") -> tuple[float | None, float | None]:
    ci = (res or {}).get(f"{key}_ci") or {}
    return ci.get("ci_low"), ci.get("ci_high")


def _score_txt(res: Mapping[str, Any] | None, key: str = "linear") -> str:
    if not res:
        return "—"
    if res.get("ill_posed"):
        return "mal planteado"
    lo, hi = _ci(res, key)
    val = res.get(f"{key}_score")
    if lo is None or hi is None:
        return _fmt(val)
    return f"{_fmt(val)} [{_fmt(lo, 2)}, {_fmt(hi, 2)}]"


def _excess(res: Mapping[str, Any] | None, key: str) -> float | None:
    """Score above chance (R^2 is already 0 at chance; balanced accuracy subtracts 1/C)."""
    if not res or res.get(f"{key}_score") is None:
        return None
    base = float(res.get("chance_level") or 0.0) if res.get("metric") == "balanced_accuracy" else 0.0
    return float(res[f"{key}_score"]) - base


def _ci_low_excess(res: Mapping[str, Any] | None, key: str) -> float | None:
    lo, _ = _ci(res, key)
    if lo is None:
        return None
    base = float((res or {}).get("chance_level") or 0.0) if (res or {}).get("metric") == "balanced_accuracy" else 0.0
    return float(lo) - base


def _ci_high_excess(res: Mapping[str, Any] | None, key: str) -> float | None:
    _, hi = _ci(res, key)
    if hi is None:
        return None
    base = float((res or {}).get("chance_level") or 0.0) if (res or {}).get("metric") == "balanced_accuracy" else 0.0
    return float(hi) - base


def compute_spatial_section(
    runs: Sequence[dict[str, Any]],
    store_of: Callable[[dict[str, Any]], Any],
    *,
    targets: Sequence[str],
    group_col: str | None = None,
    grid_cells: int = 4,
    n_boot: int = 300,
) -> dict[str, Any] | None:
    """Pixel control, spatial probes for every stored token layer, attention stats and masks."""
    if not runs:
        return None
    first_store = store_of(runs[0])
    meta = first_store.read_meta()
    metadata = meta.get("metadata") or {}
    n = int(runs[0]["num_samples"])
    g_col = detect_group_column(metadata, group_col)
    groups = list(metadata[g_col]) if g_col and len(metadata.get(g_col) or []) == n else None
    tgt = [t for t in targets if t in metadata and len(metadata[t]) == n]

    out: dict[str, Any] = {
        "group_col": g_col if groups is not None else None,
        "targets": tgt,
        "grid_cells": int(grid_cells),
        "pixel_control": {},
        "runs": [],
        "masks": [],
        "flags": [],
        "has_tokens": False,
        "has_attention": False,
        "n_groups": (len(set(map(str, groups))) if groups is not None else None),
    }

    # Positive control from pixels (thumbnails of the shared canary batch).
    thumbs = None
    for r in runs:
        thumbs = store_of(r).load_thumbnails()
        if thumbs is not None and thumbs.shape[0] == n:
            break
        thumbs = None
    if thumbs is not None and tgt:
        pix = images_to_pixel_features(thumbs, size=32)
        for t in tgt:
            out["pixel_control"][t] = pixel_control_probe(pix, metadata[t], groups=groups, n_boot=n_boot)

    masks = {}
    for r in runs:
        masks = store_of(r).load_masks()
        if masks:
            break
    masks = {k: v for k, v in masks.items() if v.shape[0] == n}
    out["masks"] = sorted(masks.keys())

    for r in runs:
        st = store_of(r)
        summary = st.read_step_summary(r["step"])
        tok_layers: Mapping[str, Any] = summary.get("token_layers") or {}
        att_layers: Mapping[str, Any] = summary.get("attention_layers") or {}
        run_out: dict[str, Any] = {
            "label": r["label"],
            "step": r["step"],
            "is_step0": bool(r.get("is_step0")),
            "h_layer": r.get("h_layer"),
            "token_layers": {},
            "attention_layers": {},
        }
        if tok_layers and tgt:
            out["has_tokens"] = True
            pooled_all = st.load_activations(r["step"], [ln for ln in tok_layers if ln in summary["layers"]])
            for layer in _layer_order(summary["layers"], tok_layers):
                toks = st.load_tokens(r["step"], layer)
                if toks is None:
                    continue
                layout = tok_layers[layer].get("layout") or {}
                per_t = {}
                for t in tgt:
                    per_t[t] = spatial_probe_layer(
                        toks,
                        metadata[t],
                        layout,
                        pooled=pooled_all.get(layer),
                        groups=groups,
                        grid_cells=grid_cells,
                        n_boot=n_boot,
                    )
                run_out["token_layers"][layer] = {
                    "layout": layout,
                    "pca_dims": tok_layers[layer].get("pca_dims"),
                    "pca_explained_variance": tok_layers[layer].get("pca_explained_variance"),
                    "targets": per_t,
                }
        for layer in _layer_order(summary["layers"], att_layers):
            info = att_layers.get(layer)
            if not info:
                continue
            out["has_attention"] = True
            entry: dict[str, Any] = {"head_stats": info.get("head_stats"), "layout": info.get("layout")}
            if masks:
                q0 = st.load_attention_query0(r["step"], layer)
                if q0 is not None and info.get("layout"):
                    entry["masks"] = cls_attention_on_masks(q0, masks, info["layout"], groups=groups, n_boot=n_boot)
            run_out["attention_layers"][layer] = entry
        out["runs"].append(run_out)

    out["flags"] = _spatial_flags(out)
    return out


def _report_layer(run_out: Mapping[str, Any]) -> str | None:
    layers = list((run_out.get("token_layers") or {}).keys())
    if not layers:
        return None
    h = run_out.get("h_layer")
    return h if h in layers else layers[-1]


def _layer_order(activation_layers: Sequence[str], extra: Mapping[str, Any]) -> list[str]:
    """Layers of ``extra`` in model order: those with a pooled activation first (in activation order),
    then token/attention-only layers in the order they were logged."""
    ordered = [ln for ln in activation_layers if ln in extra]
    return ordered + [ln for ln in extra if ln not in ordered]


def _spatial_flags(sec: Mapping[str, Any]) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    targets = sec.get("targets") or []
    pix = sec.get("pixel_control") or {}
    trained = [r for r in sec.get("runs") or [] if not r.get("is_step0")]
    for t in targets:
        p = pix.get(t)
        pix_signal = None
        if p:
            lows = [v for v in (_ci_low_excess(p, "linear"), _ci_low_excess(p, "knn")) if v is not None]
            highs = [v for v in (_ci_high_excess(p, "linear"), _ci_high_excess(p, "knn")) if v is not None]
            if lows and max(lows) > SIGNAL_MIN:
                pix_signal = True
            elif highs and max(highs) < SIGNAL_MIN:
                pix_signal = False
        rep_best: dict[str, float] = {}
        for r in trained:
            best = None
            for layer_res in (r.get("token_layers") or {}).values():
                tr = (layer_res.get("targets") or {}).get(t) or {}
                for ro in (tr.get("readouts") or {}).values():
                    for key in ("linear", "knn"):
                        v = _ci_low_excess(ro, key)
                        if v is not None:
                            best = v if best is None else max(best, v)
            if best is not None:
                rep_best[r["label"]] = best
        any_rep = any(v > SIGNAL_MIN for v in rep_best.values())
        if pix_signal is False and rep_best and not any_rep:
            flags.append({
                "kind": "no_signal_anywhere",
                "target": t,
                "text": f"`{t}`: sin evidencia de señal ni desde píxeles ni desde ninguna capa (pooled, patches o "
                "grilla). Dos explicaciones posibles: el objetivo está mal construido o no es observable en un frame "
                "(p. ej. velocidades con un encoder por frame), o ningún readout lineal/kNN de este tamaño lo "
                f"recupera con {sec.get('n_groups') or 'pocos'} episodios. Verifica primero el objetivo (que varíe en "
                "el canary y corresponda a lo que se ve en la imagen); este control no distingue entre ambas.",
            })
        elif pix_signal and rep_best:
            missing = [lab for lab, v in rep_best.items() if v <= SIGNAL_MIN]
            if missing and len(missing) == len(rep_best):
                flags.append({
                    "kind": "not_extracted",
                    "target": t,
                    "text": f"`{t}` se predice desde píxeles pero en ninguna corrida desde ninguna capa: el encoder no la "
                    "extrae (no es un problema de readout).",
                })
        for r in trained:
            layer = _report_layer(r)
            for lname, layer_res in (r.get("token_layers") or {}).items():
                tr = (layer_res.get("targets") or {}).get(t) or {}
                gap = tr.get("grid_minus_pooled") or {}
                if gap.get("ci_low") is not None and gap["ci_low"] > 0 and (gap.get("diff") or 0) >= SIGNAL_MIN:
                    flags.append({
                        "kind": "spatial_not_pooled",
                        "target": t,
                        "run": r["label"],
                        "layer": lname,
                        "text": f"`{r['label']}` · `{lname}`: `{t}` está en los patches (grilla R²="
                        f"{_fmt(gap.get('r2_a'))}) pero el readout pooled no la recoge (R²={_fmt(gap.get('r2_b'))}; "
                        f"Δ={_fmt(gap.get('diff'))} [{_fmt(gap.get('ci_low'))}, {_fmt(gap.get('ci_high'))}]).",
                        "is_report_layer": lname == layer,
                    })
    for r in trained:
        for lname, entry in (r.get("attention_layers") or {}).items():
            objs = ((entry.get("masks") or {}).get("objects") or {})
            for obj, info in objs.items():
                hi = info.get("enrichment_ci_high") or []
                lo = info.get("enrichment_ci_low") or []
                if hi and all(h is not None and h < 1.2 for h in hi):
                    flags.append({
                        "kind": "cls_ignores_object",
                        "run": r["label"],
                        "layer": lname,
                        "object": obj,
                        "text": f"`{r['label']}` · `{lname}`: ninguna cabeza del CLS concentra atención en `{obj}` "
                        f"(enriquecimiento máx. {_fmt(max(info.get('enrichment') or [0]), 2)}; 1 = sin preferencia).",
                    })
                elif lo and info.get("best_head") is not None and (lo[info["best_head"]] or 0) > 1.5:
                    flags.append({
                        "kind": "cls_attends_object",
                        "run": r["label"],
                        "layer": lname,
                        "object": obj,
                        "text": f"`{r['label']}` · `{lname}`: la cabeza {info['best_head']} del CLS mira `{obj}` "
                        f"{_fmt(info.get('best_enrichment'), 2)}× más que su área "
                        f"[{_fmt(lo[info['best_head']], 2)}, {_fmt((info.get('enrichment_ci_high') or [None])[info['best_head']], 2)}].",
                    })
    return flags


def render_spatial_section(sec: Mapping[str, Any] | None, heading: Callable[[str], str]) -> list[str]:
    if not sec:
        return []
    lines: list[str] = [heading("Control positivo, información espacial y atención por bloque"), ""]
    pix = sec.get("pixel_control") or {}
    if pix:
        lines.append("**Control positivo desde píxeles** (PCA de miniaturas, misma CV agrupada): si los píxeles no "
                     "predicen un objetivo, sospecha primero del objetivo, no del encoder.")
        lines.append("")
        lines.append("| Objetivo | Píxeles Lin [95% CI] | Píxeles kNN [95% CI] |")
        lines.append("| --- | ---: | ---: |")
        for t, p in pix.items():
            lines.append(f"| `{t}` | {_score_txt(p, 'linear')} | {_score_txt(p, 'knn')} |")
        lines.append("")
        lines.append("*Los píxeles a baja resolución son un control débil para rotaciones finas: léelo junto al kNN.*")
        lines.append("")
    else:
        lines.append("*Sin miniaturas: no hay control positivo desde píxeles (pasa `images=` a `set_samples`).*")
        lines.append("")

    if sec.get("has_tokens"):
        lines.append(f"**Probe espacial** (capa H de cada corrida; todas las capas en `report.json` → "
                     f"`spatial.runs[].token_layers`). *Pooled* = el vector que usa el pipeline (CLS o media); "
                     f"*Patches* = media de tokens de patch; *Grilla* = tokens promediados en "
                     f"{sec.get('grid_cells')}×{sec.get('grid_cells')} celdas (conserva dónde está cada cosa). "
                     "Δ = R²(grilla) − R²(pooled), bootstrap pareado por episodio.")
        lines.append("")
        lines.append("| Corrida | Capa | Objetivo | Pooled | Patches | Grilla | Δ grilla−pooled [95% CI] |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        for r in sec.get("runs") or []:
            layer = _report_layer(r)
            if not layer:
                continue
            tag = " `[STEP 0]`" if r.get("is_step0") else ""
            for t, tr in ((r["token_layers"][layer].get("targets")) or {}).items():
                ro = tr.get("readouts") or {}
                gap = tr.get("grid_minus_pooled") or {}
                gap_txt = (
                    f"{_fmt(gap.get('diff'))} [{_fmt(gap.get('ci_low'))}, {_fmt(gap.get('ci_high'))}]"
                    if gap.get("diff") is not None else "—"
                )
                lines.append(
                    f"| **{r['label']}**{tag} | `{layer}` | `{t}` | {_fmt((ro.get('pooled') or {}).get('linear_score'))} | "
                    f"{_fmt((ro.get('patch_mean') or {}).get('linear_score'))} | "
                    f"{_fmt((ro.get('grid') or {}).get('linear_score'))} | {gap_txt} |"
                )
        lines.append("")
        depth_rows = []
        for r in sec.get("runs") or []:
            tl = r.get("token_layers") or {}
            if len(tl) < 2:
                continue
            tag = " `[STEP 0]`" if r.get("is_step0") else ""
            for t in sec.get("targets") or []:
                cells = []
                for lname, lres in tl.items():
                    ro = (((lres.get("targets") or {}).get(t) or {}).get("readouts") or {})
                    cells.append(
                        f"`{'.'.join(lname.split('.')[-2:])}` {_fmt((ro.get('grid') or {}).get('linear_score'), 2)}"
                        f"/{_fmt((ro.get('pooled') or {}).get('linear_score'), 2)}"
                    )
                depth_rows.append(f"| **{r['label']}**{tag} | `{t}` | " + " → ".join(cells) + " |")
        if depth_rows:
            lines.append("**Por profundidad** (R² lineal grilla/pooled en cada capa con tokens): dónde aparece y dónde "
                         "se pierde cada variable.")
            lines.append("")
            lines.append("| Corrida | Objetivo | Capas (grilla/pooled) |")
            lines.append("| --- | --- | --- |")
            lines.extend(depth_rows)
            lines.append("")
    else:
        lines.append("*Sin tokens guardados: activa `LatentProbe(capture_token_layers=\"auto\")` o pasa "
                     "`tokens={capa: [N, T, D]}` a `RunStore.log_step` para el probe espacial.*")
        lines.append("")

    if sec.get("has_attention"):
        lines.append("**Forma de la atención por bloque** (media sobre cabezas; mín–máx entre paréntesis). Entropía "
                     "normalizada: 1 = mezcla uniforme, 0 = un solo token. Masa en prefijo: atención de los patches al "
                     "CLS/registros (sumideros). Distancia: atención a patches lejanos (0 local, 1 diagonal de la grilla).")
        lines.append("")
        lines.append("| Corrida | Bloque | Entropía | Entropía fila CLS | Masa en prefijo | Distancia | Redundancia entre cabezas |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")

        def agg(vals: Any) -> str:
            if not vals:
                return "—"
            arr = [float(v) for v in vals if v is not None]
            if not arr:
                return "—"
            return f"{np.mean(arr):.2f} ({min(arr):.2f}–{max(arr):.2f})"

        for r in sec.get("runs") or []:
            tag = " `[STEP 0]`" if r.get("is_step0") else ""
            for layer, entry in (r.get("attention_layers") or {}).items():
                hs = entry.get("head_stats") or {}
                lines.append(
                    f"| **{r['label']}**{tag} | `{layer}` | {agg(hs.get('entropy_norm'))} | "
                    f"{agg(hs.get('query0_entropy_norm'))} | {agg(hs.get('prefix_mass'))} | "
                    f"{agg(hs.get('distance_norm'))} | {_fmt(hs.get('redundancy'), 2)} |"
                )
        lines.append("")
        if sec.get("masks"):
            lines.append("**Atención del CLS sobre objetos** (enriquecimiento = masa de atención en el objeto / área del "
                         "objeto; 1 = sin preferencia; IC por bootstrap de episodios).")
            lines.append("")
            lines.append("| Corrida | Bloque | Objeto | Mejor cabeza [95% CI] | Media cabezas | Área media |")
            lines.append("| --- | --- | --- | ---: | ---: | ---: |")
            for r in sec.get("runs") or []:
                tag = " `[STEP 0]`" if r.get("is_step0") else ""
                for layer, entry in (r.get("attention_layers") or {}).items():
                    for obj, info in ((entry.get("masks") or {}).get("objects") or {}).items():
                        if info.get("best_head") is None:
                            continue
                        b = info["best_head"]
                        lo = (info.get("enrichment_ci_low") or [None])[b]
                        hi = (info.get("enrichment_ci_high") or [None])[b]
                        lines.append(
                            f"| **{r['label']}**{tag} | `{layer}` | `{obj}` | h{b}: {_fmt(info.get('best_enrichment'), 2)} "
                            f"[{_fmt(lo, 2)}, {_fmt(hi, 2)}] | {_fmt(info.get('mean_enrichment'), 2)} | "
                            f"{_fmt(info.get('area_mean'), 3)} |"
                        )
            lines.append("")
            lines.append("*La atención no es una explicación: que el CLS mire un objeto no prueba que use su información "
                         "(eso requiere ablación).*")
            lines.append("")
        else:
            lines.append("*Sin máscaras de objeto: usa `RunStore.set_masks({\"agente\": ..., \"bloque\": ...})` "
                         "(helpers en `latentlab.masks`) para medir dónde mira el CLS.*")
            lines.append("")
    else:
        lines.append("*Sin mapas de atención: activa `LatentProbe(capture_attention=True)` o pasa "
                     "`attention={bloque: [N, H, T, T]}` a `RunStore.log_step`.*")
        lines.append("")

    flags = sec.get("flags") or []
    shown = [f for f in flags if f["kind"] != "spatial_not_pooled" or f.get("is_report_layer")]
    hidden = len(flags) - len(shown)
    if shown or hidden:
        lines.append("**Lecturas (hipótesis, no veredictos):**")
        for f in shown:
            lines.append(f"- {f['text']}")
        if hidden:
            lines.append(f"- (+{hidden} en otras capas con la misma señal espacial no recogida; ver `spatial.flags` en JSON)")
        lines.append("")
    return lines
