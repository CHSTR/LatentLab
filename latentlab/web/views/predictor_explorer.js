/**
 * Predictor Latent Explorer
 * Compares ground-truth vs predicted latent manifolds side-by-side via the shared
 * Dual Manifold stage, with rollout displacement flows, pair metrics and sample readout.
 */
import { createDualManifoldStage } from "../charts/dual_manifold.js";
import { getDynamicsProjection } from "../core/api.js";
import { getPalette, viridisColor } from "../core/colors.js";
import { state } from "../core/store.js";

function fmt(v, d = 2) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Module-level workspace state
let predRunId = null;
let mode = "real_vs_pred"; // real_vs_pred | horizon_pair
let horizon = 1;
let leftKey = "real:0";
let rightKey = "pred:5";
let colorBy = "drift"; // drift | norm | episode
let dims = 2;
let selectedRow = null;

// Runtime-only state
let seq = 0;
let dual = null;
let rootEl = null;
let controlHost = null;
let stageHost = null;
let readoutEl = null;
let lastPayload = null;
let lastData = null;
let lastLeftKey = "real:0";
let lastRightKey = "pred:5";
let maxHorizon = 1;
let availableKeys = [];
let pairSig = "";
let dynRuns = [];

function clampInt(v, lo, hi) {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return lo;
  return Math.max(lo, Math.min(hi, n));
}

function deriveKeys(h) {
  const out = ["real:0"];
  for (let i = 1; i <= h; i++) out.push(`pred:${i}`);
  for (let i = 1; i <= h; i++) out.push(`real:${i}`);
  return out;
}

function destroyStage() {
  if (dual) {
    try {
      dual.destroy?.();
    } catch {
      // ignore teardown errors
    }
    dual = null;
  }
  lastPayload = null;
}

export function cleanupPredictorExplorer() {
  seq++;
  destroyStage();
  rootEl = null;
  controlHost = null;
  stageHost = null;
  readoutEl = null;
  lastData = null;
}

function renderLockedCard(root) {
  root.innerHTML = `
    <div class="container">
      <article class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">Predictor Latent Explorer</h2>
            <p class="card-sub">Compare ground-truth vs predicted latent manifolds &amp; rollout displacement flows</p>
          </div>
        </div>
        <div class="empty-state">
          <strong style="color:var(--text);">No World-Model Rollouts Available</strong>
          <span>Log open-loop rollouts with <code>exp.log_rollouts(step, z_real, z_pred, ...)</code> (and optionally <code>z_counterfactual</code>, <code>states</code>) to unlock the Predictor Latent Explorer.</span>
        </div>
      </article>
    </div>`;
}

function currentOptionKeys() {
  const base = availableKeys.length ? availableKeys : deriveKeys(maxHorizon);
  const left = [...base];
  const right = base.filter((k) => k !== "real:0");
  if (!left.includes(leftKey)) left.unshift(leftKey);
  if (!right.includes(rightKey)) right.push(rightKey);
  return { left, right };
}

function optionTag(value, selected) {
  return `<option value="${esc(value)}" ${value === selected ? "selected" : ""}>${esc(value)}</option>`;
}

function controlsHtml() {
  const hMax = Math.max(1, maxHorizon);
  const { left, right } = currentOptionKeys();
  const runOptions = dynRuns.length
    ? `<select id="pe-run" class="select-compact" aria-label="Model">
        ${dynRuns
          .map(
            (r) =>
              `<option value="${esc(r.id)}" ${r.id === predRunId ? "selected" : ""}>${esc(r.label || r.id)}</option>`
          )
          .join("")}
      </select>`
    : "";

  const pairControls =
    mode === "real_vs_pred"
      ? `<label class="field-inline" style="flex:1;min-width:190px;max-width:320px;">
          <span class="field-label">Horizon h</span>
          <input id="pe-horizon" type="range" min="1" max="${hMax}" step="1" value="${clampInt(horizon, 1, hMax)}" style="flex:1;min-width:80px;">
          <span class="mono" id="pe-horizon-lbl" style="font-weight:650;min-width:34px;">h = ${clampInt(horizon, 1, hMax)}</span>
        </label>`
      : `<label class="field-inline">
          <span class="field-label">Left</span>
          <select id="pe-left" class="select-compact" aria-label="Left state">${left.map((k) => optionTag(k, leftKey)).join("")}</select>
        </label>
        <label class="field-inline">
          <span class="field-label">Right</span>
          <select id="pe-right" class="select-compact" aria-label="Right state">${right.map((k) => optionTag(k, rightKey)).join("")}</select>
        </label>`;

  return `
    ${runOptions ? `<label class="field-inline"><span class="field-label">Model</span>${runOptions}</label>` : ""}
    <div class="seg-mini" role="tablist" aria-label="Comparison mode">
      <button type="button" class="seg-mini-btn ${mode === "real_vs_pred" ? "active" : ""}" data-pe-mode="real_vs_pred">Real vs Predicted (h)</button>
      <button type="button" class="seg-mini-btn ${mode === "horizon_pair" ? "active" : ""}" data-pe-mode="horizon_pair">Horizon A → B</button>
    </div>
    ${pairControls}
    <label class="field-inline">
      <span class="field-label">Color by</span>
      <select id="pe-color" class="select-compact" aria-label="Color by">
        <option value="drift" ${colorBy === "drift" ? "selected" : ""}>Prediction Shift ||R−L||</option>
        <option value="norm" ${colorBy === "norm" ? "selected" : ""}>Latent Norm ||z||</option>
        <option value="episode" ${colorBy === "episode" ? "selected" : ""}>Episode</option>
      </select>
    </label>
    <div class="seg-mini" role="group" aria-label="Dimensionality">
      <button type="button" class="seg-mini-btn ${dims === 2 ? "active" : ""}" data-pe-dims="2">2D</button>
      <button type="button" class="seg-mini-btn ${dims === 3 ? "active" : ""}" data-pe-dims="3">3D</button>
    </div>`;
}

function updateControls() {
  if (!controlHost) return;
  controlHost.innerHTML = controlsHtml();
}

function buildEpisodeRows(epIds, disp) {
  const map = new Map();
  for (let i = 0; i < epIds.length; i++) {
    const ep = epIds[i];
    const key = String(ep);
    if (!map.has(key)) {
      map.set(key, { episode: ep, episode_id: ep, count: 0, sum: 0, max: 0, rows: [] });
    }
    const entry = map.get(key);
    const d = Number(disp?.[i]) || 0;
    entry.count += 1;
    entry.sum += d;
    entry.max = Math.max(entry.max, d);
    entry.rows.push(i);
  }
  return [...map.values()].map((e) => ({
    episode: e.episode,
    episode_id: e.episode_id,
    count: e.count,
    mean_displacement: e.sum / Math.max(1, e.count),
    max_displacement: e.max,
    rows: e.rows,
  }));
}

function numericColors(values, fallback) {
  const arr = Array.isArray(values) ? values : [];
  const nums = arr.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
  if (!nums.length) return [];
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of nums) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const span = Math.max(hi - lo, 1e-8);
  if (hi - lo <= 1e-12) {
    return nums.map(() => fallback);
  }
  return nums.map((v) => {
    const [r, g, b] = viridisColor((v - lo) / span);
    return `rgb(${r},${g},${b})`;
  });
}

function buildColors(data, lk, rk, disp, epIds) {
  const pal = getPalette();
  const rightState = data.states?.[rk];
  const leftState = data.states?.[lk];
  const n = Math.max(
    epIds.length,
    Array.isArray(disp) ? disp.length : 0,
    Array.isArray(rightState?.norms) ? rightState.norms.length : 0
  );

  if (colorBy === "episode") {
    const uniq = [...new Set(epIds.map((e) => String(e)))];
    return epIds.map((ep) => pal.runs[uniq.indexOf(String(ep)) % pal.runs.length]);
  }

  if (colorBy === "norm") {
    const vals = rightState?.norms || leftState?.norms || [];
    return numericColors(vals, pal.runs[0]);
  }

  const vals = Array.isArray(disp) ? disp : rightState?.drift_norm || leftState?.drift_norm || [];
  const out = numericColors(vals, pal.runs[0]);
  if (out.length < n) {
    out.push(...new Array(n - out.length).fill(pal.runs[0]));
  }
  return out;
}

function updateReadout() {
  if (!readoutEl) return;
  if (!lastData || selectedRow === null || selectedRow === undefined) {
    readoutEl.textContent =
      "Click any sample point or top-mover chip in the stage to inspect its prediction shift.";
    return;
  }
  const row = Number(selectedRow);
  if (!Number.isFinite(row) || row < 0) {
    readoutEl.textContent =
      "Click any sample point or top-mover chip in the stage to inspect its prediction shift.";
    return;
  }
  const data = lastData;
  const ep = (data.episode_ids || [])[row];
  const pm = data.pair_metrics || {};
  const disp = pm.per_sample_displacement || [];
  const lState = data.states?.[lastLeftKey];
  const rState = data.states?.[lastRightKey];
  const drift = Number.isFinite(Number(disp[row]))
    ? Number(disp[row])
    : Number(rState?.drift_norm?.[row] ?? lState?.drift_norm?.[row] ?? NaN);
  const lNorm = lState?.norms?.[row];
  const rNorm = rState?.norms?.[row];
  readoutEl.innerHTML =
    `<span class="mono" style="font-weight:700;color:var(--text);">Sample #${esc(row)}</span>` +
    ` · Episode #${esc(ep ?? "—")}` +
    ` · Norm. Drift = <span class="mono">${fmt(drift, 3)}</span>` +
    ` · Left ||z|| <span class="mono">${fmt(lNorm, 2)}</span> vs Right ||z|| <span class="mono">${fmt(rNorm, 2)}</span>`;
}

function handleSelectSample(rowInput) {
  let row = NaN;
  if (typeof rowInput === "number") row = rowInput;
  else if (rowInput && typeof rowInput === "object") {
    const v = rowInput.row ?? rowInput.index ?? rowInput.sample ?? rowInput.idx;
    row = Number(v);
    // A top-mover chip may carry the row under a nested field.
    if (!Number.isFinite(row)) row = Number(rowInput.row_idx);
  } else {
    row = Number(rowInput);
  }
  if (!Number.isFinite(row)) return;
  selectedRow = row;
  updateReadout();
  if (dual && lastPayload) {
    try {
      dual.setData({ ...lastPayload, selectedRow });
    } catch {
      // ignore stage redraw errors
    }
  }
}

function ensureStage() {
  if (!stageHost) return;
  if (!dual) {
    stageHost.innerHTML = "";
    dual = createDualManifoldStage(stageHost, {
      onSelectSample: (row) => handleSelectSample(row),
    });
  }
}

function showStageMessage(msg) {
  destroyStage();
  if (!stageHost) return;
  stageHost.innerHTML = `<div class="empty-state" style="min-height:260px;"><span>${esc(msg)}</span></div>`;
}

async function load() {
  const my = ++seq;
  if (!stageHost) return;
  if (readoutEl) readoutEl.textContent = "Loading projection…";

  // Resolve effective keys for the active mode.
  if (mode === "real_vs_pred") {
    const h = clampInt(horizon, 1, Math.max(1, maxHorizon));
    leftKey = `real:${h}`;
    rightKey = `pred:${h}`;
  }
  const lk = leftKey;
  const rk = rightKey;

  let data = null;
  try {
    data = await getDynamicsProjection({
      run_id: predRunId,
      dims,
      left_key: lk,
      right_key: rk,
    });
  } catch (err) {
    if (my !== seq) return;
    showStageMessage(`Projection unavailable: ${err?.message || err}`);
    updateControls();
    return;
  }
  if (my !== seq) return;

  if (!data || !data.states || !data.states[lk] || !data.states[rk]) {
    showStageMessage("No dynamics projection returned for this state pair.");
    updateControls();
    return;
  }

  lastData = data;
  maxHorizon = Math.max(1, Number(data.horizon) || maxHorizon);
  if (Array.isArray(data.available_keys) && data.available_keys.length) {
    availableKeys = data.available_keys.slice();
  } else {
    availableKeys = deriveKeys(maxHorizon);
  }

  const sig = `${predRunId}|${lk}|${rk}`;
  if (sig !== pairSig) {
    pairSig = sig;
    selectedRow = null;
  }
  lastLeftKey = lk;
  lastRightKey = rk;

  const lState = data.states[lk];
  const rState = data.states[rk];
  const pm = data.pair_metrics || {};
  const epIds = Array.isArray(data.episode_ids) ? data.episode_ids : [];
  const disp = Array.isArray(pm.per_sample_displacement) ? pm.per_sample_displacement : [];

  const metrics = {
    unbiased_cka: pm.unbiased_cka,
    hidden_in_a_from_b: pm.directional?.hidden_in_a_from_b,
    r2_a_to_b: pm.directional?.r2_a_to_b,
    knn_overlap: pm.knn_overlap,
    mean_shift: pm.drift_norm,
    rank_a: pm.rank_left,
    rank_b: pm.rank_right,
    variance_ratio: pm.variance_ratio,
    cosine_centered: pm.cosine_centered,
  };

  const payload = {
    leftTitle: lState?.label || lk,
    rightTitle: rState?.label || rk,
    leftCoords: lState?.coords || [],
    rightCoords: rState?.coords || [],
    colors: buildColors(data, lk, rk, disp, epIds),
    dims,
    displacements: disp,
    metrics,
    topMovers: Array.isArray(pm.top_movers) ? pm.top_movers : [],
    selectedRow,
    episodeRows: buildEpisodeRows(epIds, disp),
  };

  try {
    ensureStage();
    if (!dual) throw new Error("Dual manifold stage unavailable");
    lastPayload = payload;
    dual.setData(payload);
  } catch (err) {
    if (my !== seq) return;
    showStageMessage(`Could not render dual manifold stage: ${err?.message || err}`);
  }

  updateControls();
  updateReadout();
}

export async function renderPredictorExplorer(container, { dims: initialDims = 2 } = {}) {
  if (!container) return;
  destroyStage();
  seq++;
  lastData = null;
  lastPayload = null;
  rootEl = container;
  controlHost = null;
  stageHost = null;
  readoutEl = null;
  dims = initialDims === 3 ? 3 : 2;

  dynRuns = (state.runInfo?.runs || []).filter((r) => r && r.has_dynamics);

  if (state.staticMode || !dynRuns.length) {
    renderLockedCard(container);
    return;
  }

  if (!predRunId || !dynRuns.some((r) => r.id === predRunId)) {
    predRunId = dynRuns[0].id;
    selectedRow = null;
    pairSig = "";
  }

  container.innerHTML = `
    <div class="container">
      <article class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">Predictor Latent Explorer</h2>
            <p class="card-sub">Compare ground-truth vs predicted latent manifolds &amp; rollout displacement flows</p>
          </div>
        </div>
        <div class="card-controls" id="pe-controls" style="flex-wrap:wrap;justify-content:flex-start;gap:10px;"></div>
        <div class="canvas-stage xl" id="pe-stage-host" style="margin-top:10px;"></div>
        <div id="pe-readout" class="muted" style="font-size:12px;margin-top:8px;min-height:18px;"></div>
      </article>
    </div>`;

  controlHost = container.querySelector("#pe-controls");
  stageHost = container.querySelector("#pe-stage-host");
  readoutEl = container.querySelector("#pe-readout");

  controlHost?.addEventListener("click", (ev) => {
    const modeBtn = ev.target.closest?.("[data-pe-mode]");
    if (modeBtn) {
      const next = modeBtn.dataset.peMode === "horizon_pair" ? "horizon_pair" : "real_vs_pred";
      if (next === mode) return;
      mode = next;
      selectedRow = null;
      if (mode === "real_vs_pred") {
        leftKey = `real:${horizon}`;
        rightKey = `pred:${horizon}`;
      } else {
        leftKey = "real:0";
        rightKey = `pred:${Math.min(5, Math.max(1, maxHorizon))}`;
      }
      load();
      return;
    }
    const dimsBtn = ev.target.closest?.("[data-pe-dims]");
    if (dimsBtn) {
      const next = dimsBtn.dataset.peDims === "3" ? 3 : 2;
      if (next === dims) return;
      dims = next;
      load();
    }
  });

  controlHost?.addEventListener("change", (ev) => {
    const el = ev.target;
    if (!el) return;
    if (el.id === "pe-run") {
      const next = el.value;
      if (!next || next === predRunId) return;
      predRunId = next;
      selectedRow = null;
      pairSig = "";
      load();
      return;
    }
    if (el.id === "pe-horizon") {
      const h = clampInt(el.value, 1, Math.max(1, maxHorizon));
      if (h === horizon && mode === "real_vs_pred") return;
      horizon = h;
      leftKey = `real:${h}`;
      rightKey = `pred:${h}`;
      load();
      return;
    }
    if (el.id === "pe-left") {
      const next = el.value;
      if (!next || next === leftKey) return;
      leftKey = next;
      load();
      return;
    }
    if (el.id === "pe-right") {
      const next = el.value;
      if (!next || next === rightKey) return;
      rightKey = next;
      load();
      return;
    }
    if (el.id === "pe-color") {
      const next = el.value;
      if (!next || next === colorBy) return;
      colorBy = next;
      if (lastData && dual && lastPayload) {
        const lk = lastLeftKey;
        const rk = lastRightKey;
        const pm = lastData.pair_metrics || {};
        const epIds = Array.isArray(lastData.episode_ids) ? lastData.episode_ids : [];
        const disp = Array.isArray(pm.per_sample_displacement) ? pm.per_sample_displacement : [];
        lastPayload = {
          ...lastPayload,
          colors: buildColors(lastData, lk, rk, disp, epIds),
        };
        try {
          dual.setData(lastPayload);
        } catch {
          // ignore stage redraw errors
        }
      }
    }
  });

  controlHost?.addEventListener("input", (ev) => {
    const el = ev.target;
    if (el?.id === "pe-horizon") {
      const h = clampInt(el.value, 1, Math.max(1, maxHorizon));
      const lbl = controlHost.querySelector("#pe-horizon-lbl");
      if (lbl) lbl.textContent = `h = ${h}`;
    }
  });

  updateControls();
  await load();
}
