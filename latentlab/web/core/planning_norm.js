/**
 * Planner bundle normalization across v1, v2 (`guarded_flow_v`) and v3 (`world_model_v3`).
 *
 * v2 episodes store planner outcomes as a dict in `epMeta.planners` and fan/candidate
 * data under `ep.plans[plan_id].fan`, whereas v3 uses list-valued `epMeta.planners`
 * plus top-level `epMeta.success`.  Everything downstream (planner.js, latent_3d.js)
 * consumes the normalized shape produced here.
 */

function numOrNull(value) {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function boolOrNull(value) {
  if (value === true) return true;
  if (value === false) return false;
  return null;
}

/**
 * Return the planners available for an episode-meta entry as
 * `[{ id, label, outcome, ... }, ...]`.
 * Supports both v2 dict `epMeta.planners = { id: {...} }` and
 * v3 array `epMeta.planners = ["cem", ...]`.
 */
export function getEpisodePlanners(epMeta, taskPlanners = []) {
  const taskList = Array.isArray(taskPlanners) ? taskPlanners.filter(Boolean) : [];
  const byId = new Map(taskList.map((pl) => [pl.id, pl]));
  const epPlanners = epMeta?.planners;

  let ids = [];
  if (Array.isArray(epPlanners)) {
    ids = epPlanners
      .map((pl) => (typeof pl === "string" ? pl : pl?.id))
      .filter((id) => id !== undefined && id !== null && id !== "");
  } else if (epPlanners && typeof epPlanners === "object") {
    ids = Object.keys(epPlanners);
  }

  if (!ids.length) ids = taskList.map((pl) => pl.id).filter(Boolean);
  if (!ids.length) return [];

  const idSet = new Set(ids);
  const orderedIds = [];
  for (const pl of taskList) {
    if (pl?.id && idSet.has(pl.id) && !orderedIds.includes(pl.id)) orderedIds.push(pl.id);
  }
  for (const id of ids) {
    if (!orderedIds.includes(id)) orderedIds.push(id);
  }

  return orderedIds.map((id) => {
    const base = byId.get(id) || {};
    const epEntry = Array.isArray(epPlanners)
      ? epPlanners.find((pl) => (typeof pl === "string" ? pl : pl?.id) === id)
      : epPlanners && typeof epPlanners === "object"
      ? epPlanners[id]
      : null;
    const extra =
      epEntry && typeof epEntry === "object" && !Array.isArray(epEntry)
        ? epEntry
        : epEntry && typeof epEntry === "string"
        ? { label: epEntry }
        : {};
    const outcome = getEpisodeOutcome(epMeta, id);
    return {
      ...extra,
      ...base,
      id,
      label: base.label || extra.label || id,
      outcome,
    };
  });
}

/**
 * Return the outcome for one planner within an episode-meta entry.
 * v2: reads `epMeta.planners[plannerId]` (dict). v1/v3: falls back to
 * top-level `epMeta.success` (plus `actions` / `wm_calls` if present).
 */
export function getEpisodeOutcome(epMeta, plannerId) {
  const empty = { success: null, actions: null, wm_calls: null, blk_success: null };
  if (!epMeta || typeof epMeta !== "object") return empty;

  const epPlanners = epMeta.planners;
  const isDict = Boolean(epPlanners) && !Array.isArray(epPlanners) && typeof epPlanners === "object";

  if (isDict) {
    const rec = plannerId !== null && plannerId !== undefined ? epPlanners[plannerId] : undefined;
    if (typeof rec === "boolean") {
      return { success: rec, actions: null, wm_calls: null, blk_success: null };
    }
    if (rec && typeof rec === "object") {
      return {
        success: boolOrNull(rec.success),
        actions: numOrNull(rec.actions),
        wm_calls: numOrNull(rec.wm_calls),
        blk_success: boolOrNull(rec.blk_success !== undefined ? rec.blk_success : epMeta.blk_success),
      };
    }
    return empty;
  }

  return {
    success: boolOrNull(epMeta.success),
    actions: numOrNull(epMeta.actions),
    wm_calls: numOrNull(epMeta.wm_calls),
    blk_success: boolOrNull(epMeta.blk_success),
  };
}

function normalizeCand(cand, i, fromFan) {
  const src = cand && typeof cand === "object" ? cand : {};
  const cost = src.cost ?? null;
  const score =
    src.score ?? (cost != null ? -Number(cost) : Number(src.value ?? 0));
  const value = fromFan ? src.v_leaf ?? src.value ?? null : src.value ?? src.v_leaf ?? null;
  const pts = fromFan ? src.pts || src.pts_3d || [] : src.pts_3d || src.pts || [];
  return {
    idx: src.idx ?? i,
    pts_3d: pts,
    cost,
    score,
    value,
    chosen: Boolean(src.winner || src.chosen),
    is_mode0: Boolean(src.is_mode || src.is_mode0),
    delta_vs_mode: src.delta_vs_mode ?? null,
    t_stop: src.t_stop ?? null,
    reason: src.reason || "",
    img: src.img || null,
    imag_cos: src.imag_cos ?? null,
  };
}

function normalizeFrame(rawFrame, index, ep) {
  const f = rawFrame && typeof rawFrame === "object" ? rawFrame : {};
  const planMeta =
    f.plan_id && ep?.plans?.[f.plan_id] ? ep.plans[f.plan_id] : null;

  let cands = [];
  if (Array.isArray(f.cands) && f.cands.length) {
    cands = f.cands.map((c, i) => normalizeCand(c, i, false));
  } else if (Array.isArray(planMeta?.fan) && planMeta.fan.length) {
    cands = planMeta.fan.map((c, i) => normalizeCand(c, i, true));
  }

  return {
    ...f,
    t: f.t ?? index,
    real_img: f.real_img || f.img_real || null,
    imag_img: f.imag_img || f.img_imag || null,
    nearest_real_img: f.nearest_real_img || null,
    nearest_real_sim: f.nearest_real_sim ?? f.imag_cos ?? null,
    z_3d: f.z_3d || f.z_real_pca || null,
    z_imag_3d: f.z_imag_3d || f.z_imag_pca || null,
    goal_3d: f.goal_3d || ep?.goal_3d || ep?.goal_pca || null,
    z_real: f.z_real || f.z_real_192 || null,
    z_imag: f.z_imag || f.z_imag_192 || null,
    drift: f.drift ?? f.drift_l2 ?? null,
    value: f.value ?? f.v_real ?? null,
    v_imag: f.v_imag ?? null,
    dist: f.dist ?? f.goal_dist ?? null,
    latent_cos: f.latent_cos ?? null,
    cum_wm_calls: f.cum_wm_calls ?? null,
    delta_j: f.delta_j ?? null,
    ok_now: f.ok_now ?? null,
    is_replan: Boolean(f.is_replan),
    switched: Boolean(f.switched || f.system2),
    plan_id: f.plan_id ?? null,
    plan_meta: planMeta,
    mode_label:
      f.mode_label || f.stop_reason || (planMeta && planMeta.reason) || "",
    cands,
  };
}

/**
 * Normalize one episode payload (v1 / v2 / v3) into a uniform shape.
 */
export function normalizeEpisode(ep) {
  if (!ep || typeof ep !== "object") return null;
  const goal3d = ep.goal_3d || ep.goal_pca || null;
  const success = ep.success ?? ep.summary?.success ?? null;
  const frames = Array.isArray(ep.frames)
    ? ep.frames.map((f, i) => normalizeFrame(f, i, ep))
    : [];
  return {
    ...ep,
    goal_img: ep.goal_img || null,
    goal_3d: goal3d,
    success,
    summary: { ...(ep.summary || {}), success },
    frames,
  };
}
