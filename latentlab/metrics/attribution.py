"""Planner failure attribution (4 axes) and decoder-free nearest-real frame retrieval."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or y.size < 3:
        return None
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom < 1e-12:
        return None
    return float(np.dot(rx, ry) / denom)


def nearest_real_frame_index(
    z_query: np.ndarray,
    z_bank: np.ndarray,
    *,
    center: bool = True,
    k: int = 1,
) -> dict[str, Any]:
    """Decoder-free visual grounding: find nearest real frame(s) in z_bank by centered cosine.

    Args:
        z_query: [Q, D] or [D] query latent vector(s) (e.g. predicted/imagined latent).
        z_bank:  [B, D] bank of real encoded latents corresponding to observed frames.
        center:  Whether to subtract bank mean before cosine similarity (avoids cone offset).
        k:       Number of neighbors to return per query.

    Returns:
        {"indices": list[list[int]], "similarities": list[list[float]]}
    """
    zq = np.asarray(z_query, dtype=np.float64)
    zb = np.asarray(z_bank, dtype=np.float64)
    if zq.ndim == 1:
        zq = zq[None, :]
    if zb.ndim != 2 or zb.shape[0] == 0:
        return {"indices": [[] for _ in range(zq.shape[0])], "similarities": [[] for _ in range(zq.shape[0])]}

    if center and zb.shape[0] >= 2:
        mu = zb.mean(axis=0, keepdims=True)
        zb_c = zb - mu
        zq_c = zq - mu
    else:
        zb_c = zb
        zq_c = zq

    nb = np.linalg.norm(zb_c, axis=1, keepdims=True)
    nq = np.linalg.norm(zq_c, axis=1, keepdims=True)
    zb_u = zb_c / np.where(nb > 1e-8, nb, 1.0)
    zq_u = zq_c / np.where(nq > 1e-8, nq, 1.0)
    sim = zq_u @ zb_u.T  # [Q, B]

    kk = max(1, min(int(k), zb.shape[0]))
    indices: list[list[int]] = []
    similarities: list[list[float]] = []
    for row in sim:
        order = np.argsort(-row)[:kk]
        indices.append([int(i) for i in order])
        similarities.append([float(row[i]) for i in order])
    return {"indices": indices, "similarities": similarities}


def _extract_replan_candidates(
    frame: Mapping[str, Any], plans: Mapping[str, Any] | None = None
) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Support v3 generic planner frames, v1/v2 planning_runs frames, and v2 fan bundles."""
    # v2 Guarded Flow+V bundle: plans[plan_id]["fan"] = [{"pts": [[x,y,z],...], "cost": float, "winner": bool}]
    if isinstance(plans, Mapping):
        plan_id = frame.get("plan_id")
        if plan_id is not None:
            plan_obj = plans.get(plan_id)
            fan = plan_obj.get("fan") if isinstance(plan_obj, Mapping) else None
            if isinstance(fan, Sequence) and not isinstance(fan, (str, bytes)) and len(fan) > 0:
                fan_pts: list[np.ndarray] = []
                fan_scores: list[float] = []
                fan_chosen = 0
                for item in fan:
                    if not isinstance(item, Mapping):
                        continue
                    p = item.get("pts")
                    if p is None:
                        p = item.get("z_end") or item.get("z_traj") or item.get("pts_3d")
                    if p is None:
                        continue
                    arr = np.asarray(p, dtype=np.float64)
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    if arr.ndim != 2 or arr.shape[0] == 0:
                        continue
                    fan_pts.append(arr)
                    score = item.get("score")
                    if score is None:
                        score = item.get("value")
                    if score is None:
                        score = item.get("v")
                    if score is None and item.get("cost") is not None:
                        try:
                            score = -float(item["cost"])
                        except (TypeError, ValueError):
                            score = None
                    try:
                        fan_scores.append(float(score) if score is not None else 0.0)
                    except (TypeError, ValueError):
                        fan_scores.append(0.0)
                    if item.get("winner") or item.get("chosen") or item.get("is_chosen"):
                        fan_chosen = len(fan_pts) - 1
                if fan_pts:
                    dim = fan_pts[0].shape[-1]
                    ends = np.stack([p[-1] for p in fan_pts if p.shape[-1] == dim], axis=0)[:, None, :]
                    return (
                        ends,
                        np.asarray(fan_scores[: ends.shape[0]], dtype=np.float64),
                        min(fan_chosen, ends.shape[0] - 1),
                    )

    # v3 format: frame["replan"] = {"candidates_z": [K,H,D], "scores": [K], "chosen_idx": int}
    rep = frame.get("replan")
    if isinstance(rep, Mapping) and rep.get("candidates_z") is not None:
        cz = np.asarray(rep["candidates_z"], dtype=np.float64)
        if cz.ndim == 2:
            cz = cz[:, None, :]
        sc = np.asarray(rep.get("scores", []), dtype=np.float64).reshape(-1)
        idx = int(rep.get("chosen_idx", 0))
        if cz.ndim == 3 and cz.shape[0] > 0:
            if sc.shape[0] != cz.shape[0]:
                sc = np.zeros(cz.shape[0], dtype=np.float64)
            return cz, sc, max(0, min(idx, cz.shape[0] - 1))

    # v1/v2 planning_runs format: frame["cands"] = list of {"z_end" or "pts_3d", "value" or "score", "chosen"}
    cands = frame.get("cands") or frame.get("candidates")
    if isinstance(cands, Sequence) and len(cands) > 0:
        pts_list = []
        scores = []
        chosen_idx = 0
        for i, c in enumerate(cands):
            if not isinstance(c, Mapping):
                continue
            vec = c.get("z_end") or c.get("z_traj") or c.get("pts_3d") or c.get("pts")
            if vec is None:
                continue
            arr = np.asarray(vec, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            pts_list.append(arr)
            v = c.get("score")
            if v is None:
                v = c.get("value")
            if v is None:
                v = c.get("v")
            if v is None and c.get("cost") is not None:
                v = -float(c["cost"])
            scores.append(float(v) if v is not None else 0.0)
            if c.get("chosen") or c.get("is_chosen") or c.get("winner"):
                chosen_idx = len(pts_list) - 1
        if pts_list:
            # Pad/align to terminal points [K, 1, D] if lengths differ
            dim = pts_list[0].shape[-1]
            ends = np.stack([p[-1] for p in pts_list if p.shape[-1] == dim], axis=0)[:, None, :]
            return ends, np.asarray(scores[: ends.shape[0]], dtype=np.float64), min(chosen_idx, ends.shape[0] - 1)
    return None, None, 0


def attribute_planner_failures(
    episodes: Sequence[Mapping[str, Any]],
    *,
    dynamics_summary: Mapping[str, Any] | None = None,
    encoder_summary: Mapping[str, Any] | None = None,
    probe_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attribute planner failures across 4 causal axes: encoder, predictor, value_cost, sampling.

    Works on generic v3 episode dicts and legacy v1/v2 planning_runs episode bundles.
    """
    # Global encoder signal (shared across episodes if provided)
    enc_global_score = 0.0
    enc_reasons: list[str] = []
    if isinstance(encoder_summary, Mapping):
        dire = encoder_summary.get("directional_vs_ref") or {}
        if dire:
            max_hid = max(
                (float(v.get("hidden_variance_fraction", 0.0)) for v in dire.values() if isinstance(v, Mapping)),
                default=0.0,
            )
            if max_hid > 0.35:
                enc_global_score = max(enc_global_score, min(1.0, (max_hid - 0.25) / 0.5))
                enc_reasons.append(f"Final projection discards {max_hid*100:.0f}% of internal layer variance.")
    if isinstance(probe_summary, Mapping):
        final_r2 = probe_summary.get("final_score")
        drop = probe_summary.get("drop_to_final")
        if final_r2 is not None and float(final_r2) < 0.5:
            enc_global_score = max(enc_global_score, min(1.0, (0.6 - float(final_r2)) / 0.6))
            enc_reasons.append(f"Low final-latent state probe score ({float(final_r2):.2f}).")
        if drop is not None and float(drop) > 0.2:
            enc_global_score = max(enc_global_score, min(1.0, float(drop) / 0.5))
            enc_reasons.append(f"State decodability drops by {float(drop):.2f} into final projection.")

    # Global dynamics signal if provided
    dyn_global_score = 0.0
    dyn_reasons: list[str] = []
    if isinstance(dynamics_summary, Mapping):
        kpis = dynamics_summary.get("kpis") or {}
        if kpis.get("action_blind"):
            dyn_global_score = max(dyn_global_score, 0.9)
            dyn_reasons.append("Predictor is action-blind under counterfactual actions.")
        if kpis.get("collapse_horizon") is not None:
            dyn_global_score = max(dyn_global_score, 0.75)
            dyn_reasons.append(f"Rollout collapses at horizon h={kpis['collapse_horizon']}.")
        d_end = kpis.get("drift_h_end")
        if d_end is not None and float(d_end) > 0.85:
            dyn_global_score = max(dyn_global_score, min(1.0, (float(d_end) - 0.4) / 0.8))
            dyn_reasons.append(f"High normalized horizon drift ({float(d_end):.2f}).")

    axis_counts = {"encoder": 0, "predictor": 0, "value_cost": 0, "sampling": 0}
    n_failed = 0
    n_success = 0
    per_episode: list[dict[str, Any]] = []

    for idx_ep, ep in enumerate(episodes):
        summary = ep.get("summary") if isinstance(ep.get("summary"), Mapping) else {}
        frames = ep.get("frames") or ep.get("steps") or []
        success_val = ep.get("success")
        if success_val is None:
            success_val = summary.get("success")
        success = bool(success_val) if success_val is not None else None

        z_goal_raw = ep.get("z_goal")
        if z_goal_raw is None:
            z_goal_raw = ep.get("goal_z")
        if z_goal_raw is None:
            z_goal_raw = ep.get("goal_pca")
        if z_goal_raw is None:
            z_goal_raw = ep.get("goal_3d")
        if z_goal_raw is None and frames:
            z_goal_raw = frames[0].get("z_goal")
        z_goal = np.asarray(z_goal_raw, dtype=np.float64).ravel() if z_goal_raw is not None else None
        plans = ep.get("plans") if isinstance(ep.get("plans"), Mapping) else None

        # Collect per-step latent trajectory & drifts
        z_reals = []
        drifts = []
        spearmans = []
        misrank_flags = []
        no_progress_flags = []

        for f in frames:
            if not isinstance(f, Mapping):
                continue
            zr = f.get("z_real")
            if zr is None:
                zr = f.get("z_real_pca")
            if zr is None:
                zr = f.get("z_3d")
            if zr is None:
                zr = f.get("z_real_192")
            zi = f.get("z_imag")
            if zi is None:
                zi = f.get("z_imag_pca")
            if zi is None:
                zi = f.get("z_imag_192")
            if zr is not None:
                zr_arr = np.asarray(zr, dtype=np.float64).ravel()
                z_reals.append(zr_arr)
                if f.get("drift") is not None:
                    drifts.append(float(f["drift"]))
                elif f.get("drift_l2") is not None:
                    drifts.append(float(f["drift_l2"]))
                elif zi is not None:
                    zi_arr = np.asarray(zi, dtype=np.float64).ravel()
                    if zi_arr.shape == zr_arr.shape:
                        drifts.append(float(np.linalg.norm(zi_arr - zr_arr)))

            cz, sc, chosen = _extract_replan_candidates(f, plans)
            if cz is not None and cz.shape[0] >= 2:
                ends = cz[:, -1, :]  # [K, D]
                # Compare candidates against z_goal (matching dims) or next real state
                goal_ref = z_goal if (z_goal is not None and z_goal.shape[0] == ends.shape[1]) else None
                if goal_ref is None and f.get("goal_3d") is not None:
                    g3 = np.asarray(f["goal_3d"], dtype=np.float64).ravel()
                    if g3.shape[0] == ends.shape[1]:
                        goal_ref = g3
                if goal_ref is not None:
                    d_to_goal = np.linalg.norm(ends - goal_ref[None, :], axis=1)
                    rho = _spearman_corr(sc, -d_to_goal)
                    if rho is not None:
                        spearmans.append(rho)
                    best_dist = float(d_to_goal.min())
                    chosen_dist = float(d_to_goal[chosen])
                    spread = float(d_to_goal.max() - best_dist)
                    if spread > 1e-6 and (chosen_dist - best_dist) > 0.25 * spread:
                        misrank_flags.append(1.0)
                    else:
                        misrank_flags.append(0.0)

                    # Sampling check: does best candidate move meaningfully closer than anchor?
                    anchor = None
                    if zr is not None and np.asarray(zr).ravel().shape[0] == ends.shape[1]:
                        anchor = np.asarray(zr, dtype=np.float64).ravel()
                    if anchor is not None:
                        cur_d = float(np.linalg.norm(anchor - goal_ref))
                        if cur_d > 1e-6:
                            no_progress_flags.append(1.0 if best_dist >= 0.98 * cur_d else 0.0)

        # Normalize episode drift by trajectory spread
        traj_scale = 1.0
        if len(z_reals) >= 2:
            Z = np.stack(z_reals, axis=0)
            Zc = Z - Z.mean(axis=0, keepdims=True)
            s = float(np.sqrt(np.mean(np.sum(Zc * Zc, axis=1))))
            if s > 1e-6:
                traj_scale = s

        mean_drift_norm = float(np.mean(drifts) / traj_scale) if drifts else 0.0
        pred_score = max(dyn_global_score, min(1.0, max(0.0, (mean_drift_norm - 0.30) / 0.70)))

        mean_rho = float(np.mean(spearmans)) if spearmans else None
        misrank_rate = float(np.mean(misrank_flags)) if misrank_flags else 0.0
        val_score = 0.0
        if mean_rho is not None:
            val_score = max(val_score, min(1.0, max(0.0, (0.5 - mean_rho) / 1.0)))
        val_score = max(val_score, min(1.0, misrank_rate * 1.15))

        no_prog_rate = float(np.mean(no_progress_flags)) if no_progress_flags else 0.0
        samp_score = min(1.0, max(0.0, (no_prog_rate - 0.25) / 0.65))

        # Encoder score: global + check whether latent distance to goal contradicts failure
        enc_score = enc_global_score

        scores_map = {
            "encoder": round(float(enc_score), 4),
            "predictor": round(float(pred_score), 4),
            "value_cost": round(float(val_score), 4),
            "sampling": round(float(samp_score), 4),
        }

        is_failure = (success is False)
        if success is True:
            n_success += 1
        elif success is False:
            n_failed += 1

        primary = "none"
        if is_failure or (success is None and max(scores_map.values()) >= 0.35):
            best_axis = max(scores_map.items(), key=lambda kv: kv[1])
            primary = best_axis[0] if best_axis[1] >= 0.15 else "unattributed"
            if primary in axis_counts:
                axis_counts[primary] += 1

        evidence = list(enc_reasons) + list(dyn_reasons)
        if drifts:
            evidence.append(f"Normalized episode latent drift = {mean_drift_norm:.2f}.")
        if mean_rho is not None:
            evidence.append(f"Candidate score-vs-goal Spearman rho = {mean_rho:.2f}; mis-rank rate = {misrank_rate*100:.0f}%.")
        if no_progress_flags:
            evidence.append(f"No-progress sampling rate = {no_prog_rate*100:.0f}% of replans.")

        per_episode.append(
            {
                "episode_id": ep.get("episode_id", ep.get("ep_idx", idx_ep)),
                "task": ep.get("task", summary.get("task", "default")),
                "planner": ep.get("planner", summary.get("planner", "unknown")),
                "success": success,
                "primary_cause": primary,
                "axis_scores": scores_map,
                "mean_drift_norm": round(mean_drift_norm, 4) if drifts else None,
                "score_goal_spearman": round(mean_rho, 4) if mean_rho is not None else None,
                "misrank_rate": round(misrank_rate, 4) if misrank_flags else None,
                "no_progress_rate": round(no_prog_rate, 4) if no_progress_flags else None,
                "evidence": evidence,
            }
        )

    total_attributed = sum(axis_counts.values())
    axis_fractions = {
        k: (round(v / total_attributed, 4) if total_attributed > 0 else 0.0)
        for k, v in axis_counts.items()
    }
    dominant_axis = (
        max(axis_counts.items(), key=lambda kv: kv[1])[0]
        if total_attributed > 0
        else None
    )

    recommendations: list[str] = []
    if dominant_axis == "value_cost":
        recommendations.append(
            "Value/Cost mis-ranking is the leading failure mode: good candidate trajectories exist in the fan, "
            "so prioritize value calibration or reward/goal shaping before expanding sampling budget."
        )
    elif dominant_axis == "predictor":
        recommendations.append(
            "Predictor rollout drift is the leading failure mode: shorten planning horizon or strengthen multi-step rollout training."
        )
    elif dominant_axis == "sampling":
        recommendations.append(
            "Planner sampling fails to generate progress-making trajectories: increase action diversity, warm-start, or widen proposal std."
        )
    elif dominant_axis == "encoder":
        recommendations.append(
            "Encoder representation bottleneck is the leading failure mode: inspect pre_proj vs post_proj state probes."
        )

    return {
        "num_episodes": len(episodes),
        "num_success": n_success,
        "num_failed": n_failed,
        "success_rate": round(n_success / len(episodes), 4) if (episodes and (n_success + n_failed) > 0) else None,
        "axis_counts": axis_counts,
        "axis_fractions": axis_fractions,
        "dominant_axis": dominant_axis,
        "recommendations": recommendations,
        "episodes": per_episode,
    }
