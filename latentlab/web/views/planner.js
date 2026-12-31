/**
 * View 4: World-Model Planner Observatory
 * Planner-agnostic (CEM, MPPI, Flow, Diffusion, Guarded Flow+V, INTACT, legacy v1/v2/v3).
 * Features:
 *   - Clean 2-panel hero (Observation + Interactive 2D/3D Latent Space; expands cleanly for A vs B)
 *   - Normalized episode schema (v1 / v2 guarded_flow_v / v3 world_model_v3)
 *   - Contextual Ghost popover + Goal target inset + Decoder-Free Nearest-Real mode
 *   - Contextual 2D/3D, Points opacity, Layers popover inside Latent Space card
 *   - Visual Planner Debugger Row: Candidate Ranking & Value Calibration + What-If Rollout Filmstrip
 *   - Sparkline Timeline Scrubber with drift curve & replan/switch event ticks
 *   - Collapsible Latent Vector Heatmaps (any dimension D) & Episode Curves + GIF Export
 */
import { drawHeatmap } from "../charts/heatmap.js";
import { buildLineChartSVG, drawLineChart } from "../charts/line_chart.js";
import { PlannerLatentViewer } from "../charts/latent_3d.js";
import { SparklineScrubber } from "../charts/scrubber.js";
import {
  getPlanningBgCloud,
  getPlanningCatalog,
  getPlanningEpisode,
  getPlanningPCA,
  planningFrameUrl,
  postJSON,
} from "../core/api.js";
import { getPalette } from "../core/colors.js";
import { downloadBlob, downloadCanvasPNG, downloadSVG } from "../core/export.js";
import {
  getEpisodeOutcome,
  getEpisodePlanners,
  normalizeEpisode,
} from "../core/planning_norm.js";
import { state, syncHash } from "../core/store.js";

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function fmt(v, d = 2) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function outcomeText(success) {
  if (success === true) return "✓ Success";
  if (success === false) return "✗ Failed";
  return "—";
}

function outcomeMark(success) {
  if (success === true) return "✓";
  if (success === false) return "✗";
  return "—";
}

function l2Distance(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || !a.length || !b.length) return null;
  const n = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = (Number(a[i]) || 0) - (Number(b[i]) || 0);
    sum += d * d;
  }
  if (!Number.isFinite(sum)) return null;
  return Math.sqrt(sum);
}

function inferGridShape(len) {
  if (len === 192) return [12, 16];
  let r = Math.floor(Math.sqrt(len));
  while (r > 1 && len % r !== 0) r -= 1;
  return [r, Math.max(1, Math.floor(len / Math.max(r, 1)))];
}

function toMatrix2D(vec) {
  if (!vec?.length) return [];
  const [rows, cols] = inferGridShape(vec.length);
  const out = [];
  for (let r = 0; r < rows; r++) {
    out.push(vec.slice(r * cols, (r + 1) * cols));
  }
  return out;
}

const imgCache = new Map();
function loadImg(url) {
  if (!url) return Promise.resolve(null);
  if (imgCache.has(url)) return imgCache.get(url);
  const p = new Promise((resolve) => {
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => resolve(im);
    im.onerror = () => resolve(null);
    im.src = url;
  });
  imgCache.set(url, p);
  return p;
}

function drawGhostOnCanvas(canvas, realImg, imagImg, { showGhost, mode, alpha }) {
  if (!canvas) return;
  const pal = getPalette();
  const W = 320;
  const H = 320;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  if (!realImg && !imagImg) {
    ctx.fillStyle = pal.muted;
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Decoder-free / No RGB frames", W / 2, H / 2);
    return;
  }

  if (realImg) ctx.drawImage(realImg, 0, 0, W, H);
  if (!showGhost || !imagImg) return;

  if (!realImg || mode === "blend") {
    ctx.save();
    ctx.globalAlpha = Math.max(0.05, Math.min(1, alpha));
    ctx.drawImage(imagImg, 0, 0, W, H);
    ctx.restore();
    return;
  }

  // Pixel-wise tint or diff blend matching server make_ghost_overlay
  const offR = document.createElement("canvas");
  const offI = document.createElement("canvas");
  offR.width = offI.width = W;
  offR.height = offI.height = H;
  const cR = offR.getContext("2d");
  const cI = offI.getContext("2d");
  cR.drawImage(realImg, 0, 0, W, H);
  cI.drawImage(imagImg, 0, 0, W, H);
  const dR = cR.getImageData(0, 0, W, H);
  const dI = cI.getImageData(0, 0, W, H);
  const out = ctx.createImageData(W, H);
  const a = Math.max(0, Math.min(1, alpha));

  for (let i = 0; i < dR.data.length; i += 4) {
    const r0 = dR.data[i] / 255;
    const g0 = dR.data[i + 1] / 255;
    const b0 = dR.data[i + 2] / 255;
    const r1 = dI.data[i] / 255;
    const g1 = dI.data[i + 1] / 255;
    const b1 = dI.data[i + 2] / 255;
    const diff = (Math.abs(r1 - r0) + Math.abs(g1 - g0) + Math.abs(b1 - b0)) / 3;

    let ro, go, bo;
    if (mode === "diff") {
      const heat = Math.min(1, diff * 4.5);
      ro = r0 * (1 - 0.55 * a) + heat * (0.2 + 0.9 * a);
      go = g0 * (1 - 0.55 * a) + heat * 0.45 * (0.2 + 0.9 * a);
      bo = b0 * (1 - 0.55 * a);
    } else {
      const mask = Math.max(0, Math.min(1, (diff - 0.04) / 0.18));
      const w = Math.min(0.78, 0.1 * a + a * mask);
      const gr = 0.45 * r1 + 0.55 * (r1 * 0.35 + 0.65);
      const gg = 0.45 * g1 + 0.55 * (g1 * 0.35 + 0.42 * 0.65);
      const gb = 0.45 * b1 + 0.55 * (b1 * 0.35 + 0.05 * 0.65);
      ro = (1 - w) * r0 + w * gr;
      go = (1 - w) * g0 + w * gg;
      bo = (1 - w) * b0 + w * gb;
    }
    out.data[i] = Math.max(0, Math.min(255, Math.round(ro * 255)));
    out.data[i + 1] = Math.max(0, Math.min(255, Math.round(go * 255)));
    out.data[i + 2] = Math.max(0, Math.min(255, Math.round(bo * 255)));
    out.data[i + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
}

let viewerInst = null;
let scrubberInst = null;
let playTimer = null;
let loadedPca = null;
let loadedEpA = null;
let loadedEpB = null;
let loadedBgCloud = null;
let plannerKeyHandler = null;

// UI-only toggles that are not part of the persisted store schema.
const plannerUi = {
  showGoalInset: true,
  showFuture: true,
};

// Cache for decoder-free horizon retrieval responses.
const whatIfCache = new Map();

function clearWhatIfCache() {
  whatIfCache.clear();
}

export function stopPlannerPlayback() {
  state.plan.playing = false;
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
  }
}

export async function renderPlannerView(root) {
  stopPlannerPlayback();
  if (plannerKeyHandler) {
    window.removeEventListener("keydown", plannerKeyHandler);
    plannerKeyHandler = null;
  }
  root.innerHTML = `<div class="container"><div class="empty-state">Loading Planning Observatory…</div></div>`;

  let cat = state.planningCatalog;
  if (!cat) {
    try {
      cat = await getPlanningCatalog();
      state.planningCatalog = cat;
    } catch {
      root.innerHTML = `
        <div class="container">
          <article class="card">
            <div class="empty-state">
              <strong style="color:var(--text);">No Planning Bundle Loaded</strong>
              <span>Pass <code>--planning-dir /path/to/planning_runs</code>, log episodes with <code>with exp.episode(...) as ep:</code>, or run <code>latentlab demo --world-model --serve</code>.</span>
            </div>
          </article>
        </div>`;
      return;
    }
  }

  const tasks = cat.tasks || [];
  if (!tasks.length) {
    root.innerHTML = `<div class="container"><div class="empty-state">Planning catalog contains zero tasks.</div></div>`;
    return;
  }

  const p = state.plan;
  let taskObj = tasks.find((t) => t.id === p.task) || tasks[0];
  p.task = taskObj.id;

  const benches = taskObj.benchmarks || [];
  let benchObj = benches.find((b) => b.id === p.bench) || benches[0];
  p.bench = benchObj?.id || "default";

  const eps = benchObj?.episodes || [];
  let epMeta = eps.find((e) => Number(e.ep_idx ?? e.episode_id) === Number(p.epIdx)) || eps[0];
  p.epIdx = Number(epMeta?.ep_idx ?? epMeta?.episode_id ?? 0);

  const taskPlanners = taskObj.planners || [];
  const epPlannerList = getEpisodePlanners(epMeta, taskPlanners);
  const plList = epPlannerList.length ? epPlannerList : taskPlanners;

  if (!p.plannerA || !plList.some((x) => x.id === p.plannerA)) {
    p.plannerA = plList[0]?.id || null;
  }
  if (!p.plannerB || !plList.some((x) => x.id === p.plannerB) || p.plannerB === p.plannerA) {
    p.plannerB = (plList.find((x) => x.id !== p.plannerA) || plList[0])?.id || p.plannerA;
  }

  // Fetch PCA + compact Float32Array bg cloud + Episode A (+ optional B)
  const [pca, rawEpA, rawEpB] = await Promise.all([
    getPlanningPCA(p.task),
    getPlanningEpisode(p.task, p.bench, p.epIdx, p.plannerA),
    p.compare && p.plannerB && p.plannerB !== p.plannerA
      ? getPlanningEpisode(p.task, p.bench, p.epIdx, p.plannerB).catch(() => null)
      : Promise.resolve(null),
  ]);
  const epA = normalizeEpisode(rawEpA);
  const epB = rawEpB ? normalizeEpisode(rawEpB) : null;
  loadedPca = pca;
  loadedEpA = epA;
  loadedEpB = epB;
  loadedBgCloud = await getPlanningBgCloud(p.task, pca);

  const framesA = epA?.frames || [];
  p.frameIdx = Math.max(0, Math.min(p.frameIdx, Math.max(0, framesA.length - 1)));
  syncHash();

  const pal = getPalette();
  const labelA = plList.find((x) => x.id === p.plannerA)?.label || p.plannerA || "Planner A";
  const labelB = plList.find((x) => x.id === p.plannerB)?.label || p.plannerB || "Planner B";

  // Outcomes are read from the episode metadata for the active planner(s),
  // seamlessly supporting v2 dict `planners` and v1/v3 top-level `success`.
  const outcomeA = getEpisodeOutcome(epMeta, p.plannerA);
  const outcomeB = getEpisodeOutcome(epMeta, p.plannerB);
  const successA = outcomeA.success ?? epA?.summary?.success ?? null;
  const successB = outcomeB.success ?? epB?.summary?.success ?? null;
  const actionsA = outcomeA.actions ?? epA?.summary?.actions ?? null;
  const wmCallsA = outcomeA.wm_calls ?? epA?.summary?.wm_calls ?? null;

  const epOptionLabel = (e, i) => {
    const id = Number(e.ep_idx ?? e.episode_id ?? i);
    const oa = getEpisodeOutcome(e, p.plannerA);
    if (p.compare && p.plannerB && p.plannerB !== p.plannerA) {
      const ob = getEpisodeOutcome(e, p.plannerB);
      return `#${id} — A:${outcomeMark(oa.success)} · B:${outcomeMark(ob.success)}`;
    }
    return `#${id} — ${outcomeText(oa.success)}`;
  };

  const outcomeBadgeClass =
    successA === true ? "pill-ok" : successA === false ? "pill-alert" : "";
  const outcomeBadgeText =
    successA === true ? "✓ Success" : successA === false ? "✗ Failed" : "—";
  const telemetryText = `actions ${
    actionsA !== null && actionsA !== undefined ? Number(actionsA).toLocaleString() : "—"
  } · wm_calls ${
    wmCallsA !== null && wmCallsA !== undefined ? Number(wmCallsA).toLocaleString() : "—"
  }`;

  const goalInsetSrc = epA?.goal_img ? planningFrameUrl(p.task, epA.goal_img) : "";
  const goalInsetVisible = Boolean(plannerUi.showGoalInset && epA?.goal_img);

  root.innerHTML = `
    <div class="container">
      <!-- Single slim Planner navigation bar -->
      <div class="card planner-nav" style="padding:9px 13px;flex-direction:row;align-items:center;flex-wrap:wrap;gap:10px;">
        <label class="field-inline">
          <span class="field-label">Env</span>
          <select id="pl-task" class="select-compact">${tasks.map((t) => `<option value="${esc(t.id)}" ${t.id === p.task ? "selected" : ""}>${esc(t.label || t.id)}</option>`).join("")}</select>
        </label>
        <label class="field-inline">
          <span class="field-label">Bench</span>
          <select id="pl-bench" class="select-compact">${benches.map((b) => `<option value="${esc(b.id)}" ${b.id === p.bench ? "selected" : ""}>${esc(b.label || b.id)}</option>`).join("")}</select>
        </label>
        <label class="field-inline">
          <span class="field-label">Episode</span>
          <select id="pl-ep" class="select-compact mono">${eps
            .map((e, i) => {
              const id = Number(e.ep_idx ?? e.episode_id ?? i);
              return `<option value="${id}" ${id === p.epIdx ? "selected" : ""}>${esc(epOptionLabel(e, i))}</option>`;
            })
            .join("")}</select>
        </label>
        <div class="context-divider"></div>
        <label class="field-inline">
          <span class="field-label">Planner A</span>
          <select id="pl-a" class="select-compact">${plList.map((pl) => `<option value="${esc(pl.id)}" ${pl.id === p.plannerA ? "selected" : ""}>${esc(pl.label || pl.id)}</option>`).join("")}</select>
        </label>
        <button type="button" id="pl-compare-btn" class="btn ${p.compare ? "active" : ""}" ${plList.length < 2 ? "disabled" : ""}>Compare A vs B</button>
        <label class="field-inline" id="pl-b-wrap" ${!p.compare ? "hidden" : ""}>
          <span class="field-label">Planner B</span>
          <select id="pl-b" class="select-compact">${plList.map((pl) => `<option value="${esc(pl.id)}" ${pl.id === p.plannerB ? "selected" : ""}>${esc(pl.label || pl.id)}</option>`).join("")}</select>
        </label>
        <span style="flex:1;"></span>
        <span class="pill ${outcomeBadgeClass}" id="pl-outcome-badge" title="Outcome for ${esc(labelA)}">${outcomeBadgeText}</span>
        ${
          p.compare && epB && p.plannerB !== p.plannerA
            ? `<span class="pill ${successB === true ? "pill-ok" : successB === false ? "pill-alert" : ""}" id="pl-outcome-badge-b" title="Outcome for ${esc(labelB)}">B: ${successB === true ? "✓ Success" : successB === false ? "✗ Failed" : "—"}</span>`
            : ""
        }
        <span class="pill pill-telemetry mono" id="pl-telemetry-pill" title="actions / wm_calls">${esc(telemetryText)}</span>
      </div>

      <!-- Clean 2-Panel (or 3-Panel Compare) Hero Stage -->
      <section class="grid-planner ${p.compare && epB ? "compare-mode" : ""}">
        <!-- Panel A: Observation + Contextual Ghost Popover + Goal inset -->
        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">${esc(labelA)}</h2>
              <p class="card-sub mono" id="pl-meta-a">—</p>
            </div>
            <div class="card-controls">
              <div class="popover-anchor">
                <button type="button" id="btn-ghost-pop" class="btn ${p.showGhost ? "active" : ""}">Ghost ${p.showGhost ? "On" : "Off"} ▾</button>
                <div id="pop-ghost" class="popover" hidden>
                  <label class="pop-row">
                    <span>Show imagined ghost</span>
                    <input type="checkbox" id="pl-ghost-chk" ${p.showGhost ? "checked" : ""}>
                  </label>
                  <label class="pop-row">
                    <span>Blend mode</span>
                    <select id="pl-ghost-mode" class="select-compact">
                      <option value="tint" ${p.ghostMode === "tint" ? "selected" : ""}>Amber tint</option>
                      <option value="blend" ${p.ghostMode === "blend" ? "selected" : ""}>Linear blend</option>
                      <option value="diff" ${p.ghostMode === "diff" ? "selected" : ""}>Diff heat</option>
                    </select>
                  </label>
                  <label class="pop-row">
                    <span>Opacity (<span id="pl-ghost-alpha-lbl" class="mono">${Math.round(p.ghostAlpha * 100)}%</span>)</span>
                    <input type="range" id="pl-ghost-alpha" min="0.1" max="0.95" step="0.05" value="${p.ghostAlpha}" style="width:92px;">
                  </label>
                  <label class="pop-row">
                    <span>Show Goal inset</span>
                    <input type="checkbox" id="pl-goal-inset-chk" ${plannerUi.showGoalInset ? "checked" : ""}>
                  </label>
                </div>
              </div>
              <button type="button" class="btn btn-ghost" id="btn-obs-png" title="Save observation PNG">⤓</button>
            </div>
          </div>
          <div class="obs-canvas-wrap">
            <canvas id="pl-canvas-a"></canvas>
            <span class="obs-overlay-badge" id="pl-badge-a">—</span>
            <div class="obs-goal-inset" id="pl-goal-inset" ${goalInsetVisible ? "" : "hidden"}>
              <img id="pl-goal-img" src="${esc(goalInsetSrc)}" alt="Goal target frame">
              <span class="obs-goal-tag">GOAL</span>
            </div>
          </div>
        </article>

        <!-- Panel B (Compare mode) -->
        <article class="card" id="pl-panel-b" ${!(p.compare && epB) ? "hidden" : ""}>
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title" style="color:var(--c-run-b);">${esc(labelB)}</h2>
              <p class="card-sub mono" id="pl-meta-b">—</p>
            </div>
          </div>
          <div class="obs-canvas-wrap">
            <canvas id="pl-canvas-b"></canvas>
            <span class="obs-overlay-badge" id="pl-badge-b">—</span>
          </div>
        </article>

        <!-- Panel Right: Interactive 2D/3D Latent Space with Contextual Controls -->
        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">Latent Space PCA <span class="help-tip" data-tip="Bounds locked to task cloud (p1..p99) so switching planners never rescales axes. Click any imagined branch to inspect it.">?</span></h2>
              <p class="card-sub mono" id="pl-pca-sub">Shared task coordinates</p>
            </div>
            <div class="card-controls">
              <label class="field-inline" title="Background task cloud opacity">
                <span class="field-label">Points</span>
                <input id="pl-bg-op" type="range" min="0" max="100" step="5" value="${Math.round(p.bgOpacity * 100)}" autocomplete="off" style="width:68px;">
                <span id="pl-bg-op-val" class="mono muted" style="font-size:11px;min-width:30px;">${Math.round(p.bgOpacity * 100)}%</span>
              </label>
              <div class="seg-mini">
                <button type="button" class="seg-mini-btn ${p.dims === 2 ? "active" : ""}" data-pdims="2">2D</button>
                <button type="button" class="seg-mini-btn ${p.dims === 3 ? "active" : ""}" data-pdims="3">3D</button>
              </div>
              <div class="popover-anchor">
                <button type="button" id="btn-layers-pop" class="btn">Layers ▾</button>
                <div id="pop-layers" class="popover" hidden>
                  <label class="pop-row"><span>Candidate fan</span><input type="checkbox" id="pl-chk-fan" ${p.showFan ? "checked" : ""}></label>
                  <label class="pop-row"><span>Actual future</span><input type="checkbox" id="pl-chk-future" ${plannerUi.showFuture ? "checked" : ""}></label>
                  <label class="pop-row"><span>Drift gap</span><input type="checkbox" id="pl-chk-drift" ${p.showDrift ? "checked" : ""}></label>
                  <label class="pop-row"><span>Goal</span><input type="checkbox" id="pl-chk-goal" ${p.showGoal ? "checked" : ""}></label>
                  <label class="pop-row"><span>Prior Mode #0</span><input type="checkbox" id="pl-chk-mode0" ${p.showMode0 ? "checked" : ""}></label>
                </div>
              </div>
              <button type="button" id="btn-pl-reset" class="btn btn-ghost" title="Reset camera">↺</button>
              <button type="button" id="btn-pl-pca-png" class="btn btn-ghost" title="Export Latent PNG">⤓ PNG</button>
            </div>
          </div>

          <div class="canvas-stage tall" style="flex:1;min-height:310px;">
            <canvas id="pl-pca-canvas"></canvas>
          </div>

          <div class="chart-legend" id="pl-pca-legend"></div>
        </article>
      </section>

      <!-- Visual Planner Debugger Row -->
      <section class="grid-2 planner-debug-row">
        <!-- Left: Candidate Ranking & Value Calibration Inspector -->
        <article class="card debug-card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">Candidate Ranking &amp; Value Calibration Inspector</h2>
              <p class="card-sub mono" id="pl-rank-meta">Terminal L2 distance to goal · sorted best → worst</p>
            </div>
            <span class="pill debug-status-pill" id="pl-rank-pill">—</span>
          </div>
          <div class="cand-rank-list" id="pl-rank-list"></div>
        </article>

        <!-- Right: Decoder-Free What-If Action Rollout Filmstrip -->
        <article class="card debug-card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">Decoder-Free “What-If” Action Rollout Filmstrip</h2>
              <p class="card-sub mono" id="pl-wi-meta">—</p>
            </div>
            <div class="card-controls" style="flex-wrap:nowrap;">
              <span class="mono" id="pl-wi-title" style="font-size:11.5px;font-weight:650;">Cand —</span>
              <button type="button" id="btn-cand-prev" class="btn" title="Previous candidate">←</button>
              <button type="button" id="btn-cand-next" class="btn" title="Next candidate">→</button>
              <button type="button" id="btn-cand-ghost" class="btn" title="Preview candidate in Ghost canvas">Ghost</button>
              <button type="button" id="btn-cand-clear" class="btn btn-ghost" title="Clear selection (Esc)">✕</button>
            </div>
          </div>
          <div class="whatif-strip" id="pl-whatif-strip">
            <div class="debug-empty">Scrub to a replan tick to inspect candidate rollouts.</div>
          </div>
        </article>
      </section>

      <!-- Sparkline Timeline Scrubber -->
      <section class="card scrubber-card">
        <div class="scrubber-row">
          <button type="button" id="btn-pl-play" class="btn btn-primary" title="Play / Pause (Space)">▶ Play</button>
          <button type="button" id="btn-pl-prev" class="btn" title="Previous step (←)">‹</button>
          <button type="button" id="btn-pl-next" class="btn" title="Next step (→)">›</button>
          <div class="scrubber-track-wrap" title="Click or drag to scrub; orange curve = latent drift; ticks = replan events">
            <canvas id="pl-scrubber-canvas"></canvas>
          </div>
          <span class="mono" id="pl-step-readout" style="min-width:64px;text-align:right;font-weight:600;">0 / 0</span>
          <select id="pl-fps" class="select-compact mono" style="width:70px;" aria-label="Playback speed">
            <option value="2" ${p.fps === 2 ? "selected" : ""}>2 fps</option>
            <option value="4" ${p.fps === 4 ? "selected" : ""}>4 fps</option>
            <option value="8" ${p.fps === 8 ? "selected" : ""}>8 fps</option>
          </select>
          ${
            !state.staticMode
              ? `
            <div class="popover-anchor">
              <button type="button" id="btn-gif-pop" class="btn">⤓ GIF</button>
              <div id="pop-gif" class="popover" style="bottom:calc(100% + 6px);top:auto;" hidden>
                <label class="pop-row">
                  <span>PCA dims</span>
                  <select id="gif-dims" class="select-compact"><option value="2">2D</option><option value="3">3D</option></select>
                </label>
                <label class="pop-row">
                  <span>FPS</span>
                  <select id="gif-fps" class="select-compact"><option value="2">2</option><option value="3" selected>3</option><option value="5">5</option></select>
                </label>
                <button type="button" id="btn-gif-go" class="btn btn-primary">Generate GIF</button>
                <span id="gif-status" class="muted mono" style="font-size:10.5px;"></span>
              </div>
            </div>`
              : ""
          }
        </div>
      </section>

      <!-- Collapsible Secondary Panels (Collapsed by default for clean focus) -->
      <details class="card accordion" id="pl-acc-heatmaps">
        <summary>
          <span class="card-title">Latent Vector Heatmaps <span class="muted mono" style="font-weight:450;font-size:11.5px;">(z_real · ẑ_imag · |ẑ − z|)</span></span>
          <span class="chev">▾</span>
        </summary>
        <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:10px;">
          <div>
            <div class="eyebrow" style="margin-bottom:4px;">Real z_t</div>
            <div class="canvas-stage" style="height:170px;"><canvas id="pl-hm-real"></canvas></div>
          </div>
          <div>
            <div class="eyebrow" style="margin-bottom:4px;">Imagined ẑ_t</div>
            <div class="canvas-stage" style="height:170px;"><canvas id="pl-hm-imag"></canvas></div>
          </div>
          <div>
            <div class="eyebrow" style="margin-bottom:4px;">|ẑ_t − z_t| Divergence</div>
            <div class="canvas-stage" style="height:170px;"><canvas id="pl-hm-diff"></canvas></div>
          </div>
        </div>
      </details>

      <details class="card accordion" id="pl-acc-curves">
        <summary>
          <span class="card-title">Episode Diagnostic Curves <span class="muted mono" style="font-weight:450;font-size:11.5px;">(Value V(z) · Latent Drift · Dist to Goal)</span></span>
          <span class="chev">▾</span>
        </summary>
        <div class="debug-curves-grid" style="margin-top:10px;">
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
              <span class="eyebrow">Value V(z, z_goal)</span>
              <button type="button" class="btn btn-ghost" id="btn-pl-val-svg">⤓ SVG</button>
            </div>
            <div class="canvas-stage" style="height:210px;"><canvas id="pl-chart-val"></canvas></div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
              <span class="eyebrow">Latent Drift ||ẑ − z||</span>
              <button type="button" class="btn btn-ghost" id="btn-pl-drift-svg">⤓ SVG</button>
            </div>
            <div class="canvas-stage" style="height:210px;"><canvas id="pl-chart-drift"></canvas></div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
              <span class="eyebrow">Dist to Goal</span>
              <button type="button" class="btn btn-ghost" id="btn-pl-dist-svg">⤓ SVG</button>
            </div>
            <div class="canvas-stage" style="height:210px;"><canvas id="pl-chart-dist"></canvas></div>
          </div>
        </div>
      </details>
    </div>
  `;

  // Ensure range slider visually matches value immediately
  const bgOpInput = root.querySelector("#pl-bg-op");
  if (bgOpInput) bgOpInput.value = String(Math.round(p.bgOpacity * 100));

  // Initialize 3D Viewer & Sparkline Scrubber
  viewerInst = new PlannerLatentViewer(root.querySelector("#pl-pca-canvas"), {
    onSelectCandidate: (ci) => {
      p.selectedCand = ci;
      drawCurrentFrame();
    },
  });
  viewerInst.setDims(p.dims);
  viewerInst.setBgOpacity(p.bgOpacity);
  viewerInst.setBackgroundCloud(loadedBgCloud);

  scrubberInst = new SparklineScrubber(root.querySelector("#pl-scrubber-canvas"), {
    onChange: (idx) => {
      p.frameIdx = idx;
      p.selectedCand = null;
      p.previewCandGhost = false;
      drawCurrentFrame();
      syncHash();
    },
  });
  scrubberInst.setData(framesA, p.frameIdx);

  const getActiveReplanFrame = (idx) => {
    for (let i = idx; i >= 0; i--) {
      if (framesA[i]?.cands?.length) return framesA[i];
    }
    return null;
  };

  const syncGhostButton = () => {
    const b = root.querySelector("#btn-ghost-pop");
    if (b) {
      b.textContent = `Ghost ${p.showGhost ? "On" : "Off"} ▾`;
      b.classList.toggle("active", p.showGhost);
    }
    const chk = root.querySelector("#pl-ghost-chk");
    if (chk) chk.checked = p.showGhost;
  };

  const syncGoalInset = () => {
    const inset = root.querySelector("#pl-goal-inset");
    const img = root.querySelector("#pl-goal-img");
    if (!inset) return;
    const src = epA?.goal_img ? planningFrameUrl(p.task, epA.goal_img) : "";
    if (img && src && img.getAttribute("src") !== src) img.src = src;
    inset.hidden = !(plannerUi.showGoalInset && src);
  };

  function buildRanking(cands, goal3d) {
    const items = cands.map((cand, ci) => {
      const pts = Array.isArray(cand.pts_3d) ? cand.pts_3d : [];
      const terminal = pts.length ? pts[pts.length - 1] : null;
      const goalDist = goal3d && terminal ? l2Distance(terminal, goal3d) : null;
      return { cand, ci, goalDist };
    });
    const chosenIdxRaw = cands.findIndex((c) => c.chosen);
    const chosenIdx = chosenIdxRaw >= 0 ? chosenIdxRaw : null;
    let closestToGoalIdx = null;
    let closestDist = Infinity;
    for (const item of items) {
      if (item.goalDist !== null && item.goalDist < closestDist - 1e-12) {
        closestDist = item.goalDist;
        closestToGoalIdx = item.ci;
      }
    }
    const sorted = items.slice().sort((a, b) => {
      const sa = Number(a.cand.score);
      const sb = Number(b.cand.score);
      if (Number.isFinite(sa) && Number.isFinite(sb) && sa !== sb) return sb - sa;
      const ca = a.cand.cost;
      const cb = b.cand.cost;
      if (ca != null && cb != null && Number(ca) !== Number(cb)) {
        return Number(ca) - Number(cb);
      }
      return a.ci - b.ci;
    });
    return { items, sorted, chosenIdx, closestToGoalIdx, closestDist };
  }

  let whatIfSeq = 0;

  function whatIfFrameHtml(label, imgFile, { accent = "", placeholder = "no img" } = {}) {
    const src = imgFile ? planningFrameUrl(p.task, imgFile) : "";
    return `
      <div class="whatif-frame ${accent}">
        <div class="whatif-img-wrap">
          ${
            imgFile
              ? `<img src="${esc(src)}" alt="${esc(label)}">`
              : `<span class="whatif-ph">${esc(placeholder)}</span>`
          }
        </div>
        <div class="whatif-label mono" title="${esc(label)}">${esc(label)}</div>
      </div>`;
  }

  async function refreshWhatIf(episode, fA, idx, repFrame, cands, activeIdx, buildMeta) {
    const seq = ++whatIfSeq;
    const titleEl = root.querySelector("#pl-wi-title");
    const metaEl = root.querySelector("#pl-wi-meta");
    const stripEl = root.querySelector("#pl-whatif-strip");
    const ghostBtn = root.querySelector("#btn-cand-ghost");
    if (ghostBtn) ghostBtn.classList.toggle("active", p.previewCandGhost);
    if (!stripEl) return;

    if (!cands.length) {
      if (titleEl) titleEl.textContent = "Candidate —";
      if (metaEl) metaEl.textContent = "No replan candidate fan at this step";
      stripEl.innerHTML = `<div class="debug-empty">No candidate fan at this step — scrub to a replan tick.</div>`;
      return;
    }

    const aIdx = activeIdx !== null && cands[activeIdx] ? activeIdx : 0;
    const cand = cands[aIdx];
    if (titleEl) {
      const tags = [];
      if (cand.chosen) tags.push("Chosen");
      if (cand.is_mode0) tags.push("Mode #0");
      if (buildMeta.closestToGoalIdx === aIdx) tags.push("Closest");
      titleEl.textContent = `Cand #${aIdx + 1}/${cands.length}${tags.length ? ` · ${tags.join(" · ")}` : ""}`;
    }

    const pts3d = Array.isArray(cand.pts_3d) ? cand.pts_3d : [];
    const horizonPts = pts3d.length > 1 ? pts3d.slice(1) : pts3d;
    const H = horizonPts.length;
    const frames = [
      { label: `Now (t=${fA.t ?? idx})`, img: fA.real_img || null, cls: "whatif-now" },
    ];
    let modeNote = "";

    if (H > 0) {
      if (state.staticMode) {
        modeNote = `static mode · H=${H} horizon pts`;
        if (cand.img) {
          frames.push({ label: `h+${H} · preview`, img: cand.img, cls: "whatif-horizon" });
        } else {
          frames.push({ label: `h+${H} · H=${H} pts`, img: null, cls: "whatif-horizon" });
        }
      } else {
        if (metaEl) metaEl.textContent = `H=${H} pts · retrieving horizon rollout…`;
        stripEl.innerHTML = `<div class="whatif-loading">Retrieving ${H} horizon step${H === 1 ? "" : "s"}…</div>`;

        const cacheKey = `${p.task}:${repFrame?.plan_id || idx}:${aIdx}`;
        let data = null;
        let err = null;
        try {
          let req = whatIfCache.get(cacheKey);
          if (!req) {
            req = postJSON("/api/planning/retrieve_steps", {
              task: p.task,
              pts: horizonPts,
            }).catch((e) => {
              whatIfCache.delete(cacheKey);
              throw e;
            });
            whatIfCache.set(cacheKey, req);
          }
          data = await req;
          if (seq !== whatIfSeq) return;
        } catch (e) {
          if (seq !== whatIfSeq) return;
          err = e;
        }

        if (err) {
          modeNote = `rollout unavailable (${err.message || "error"}) · H=${H} horizon pts`;
          if (cand.img) {
            frames.push({ label: `h+${H} · preview`, img: cand.img, cls: "whatif-horizon" });
          } else {
            frames.push({ label: `h+${H} · H=${H} pts`, img: null, cls: "whatif-horizon" });
          }
        } else {
          const steps = Array.isArray(data?.steps) ? data.steps : [];
          if (!steps.length) {
            modeNote = `H=${H} horizon pts`;
            if (cand.img) {
              frames.push({ label: `h+${H} · preview`, img: cand.img, cls: "whatif-horizon" });
            } else {
              frames.push({ label: `h+${H} · H=${H} pts`, img: null, cls: "whatif-horizon" });
            }
          } else {
            modeNote = "nearest-real retrieval";
            steps.forEach((st, k) => {
              const isLast = k === steps.length - 1;
              const img = isLast && cand.img ? cand.img : st.img;
              frames.push({
                label: `h+${k + 1} · ${fmt(st.sim, 2)}`,
                img,
                cls: "whatif-horizon",
              });
            });
          }
        }
      }
    } else if (cand.img) {
      frames.push({ label: "Terminal preview", img: cand.img, cls: "whatif-horizon" });
    } else {
      frames.push({ label: "No horizon pts", img: null, cls: "whatif-horizon" });
    }

    if (seq !== whatIfSeq) return;
    frames.push({ label: "Goal ★", img: episode?.goal_img || null, cls: "whatif-goal" });
    if (metaEl) {
      const bits = [`H=${H} pts`];
      if (cand.cost != null) bits.push(`Cost ${fmt(cand.cost, 2)}`);
      if (cand.value != null) bits.push(`V_leaf ${fmt(cand.value, 2)}`);
      if (modeNote) bits.push(modeNote);
      metaEl.textContent = bits.join(" · ");
    }
    stripEl.innerHTML = frames
      .map((fr, i) => {
        const arrow = i ? `<span class="whatif-arrow">→</span>` : "";
        return `${arrow}${whatIfFrameHtml(fr.label, fr.img, {
          accent: fr.cls,
          placeholder: fr.cls === "whatif-goal" ? "goal" : "no img",
        })}`;
      })
      .join("");
  }

  let lastValSpec = null;
  let lastDriftSpec = null;
  let lastDistSpec = null;

  async function drawCurrentFrame() {
    if (!framesA.length) return;
    const idx = Math.max(0, Math.min(p.frameIdx, framesA.length - 1));
    const fA = framesA[idx];
    const fB = loadedEpB?.frames?.[Math.min(idx, (loadedEpB.frames.length || 1) - 1)] || null;
    const repFrame = getActiveReplanFrame(idx);
    const cands = repFrame?.cands || [];
    const goal3d = fA.goal_3d || loadedEpA?.goal_3d || null;
    const ranking = buildRanking(cands, goal3d);
    const { chosenIdx, closestToGoalIdx } = ranking;
    const activeCandIdx =
      p.selectedCand !== null && cands[p.selectedCand]
        ? p.selectedCand
        : chosenIdx !== null
        ? chosenIdx
        : null;

    // Update scrubber & readout
    scrubberInst?.setIndex(idx);
    const readout = root.querySelector("#pl-step-readout");
    if (readout) readout.textContent = `t=${fA.t ?? idx} (${idx + 1}/${framesA.length})`;

    // Meta & badges
    const metaA = root.querySelector("#pl-meta-a");
    if (metaA) {
      const wm = fA.cum_wm_calls != null ? Number(fA.cum_wm_calls).toLocaleString() : "—";
      metaA.textContent = `Dist ${fmt(fA.dist, 2)} · V ${fmt(fA.value, 2)} · Drift ${fmt(fA.drift, 2)} · Cos ${fmt(fA.latent_cos, 2)} · WM ${wm}${fA.is_replan ? ` · Replan K=${cands.length}` : ""}`;
    }
    const badgeA = root.querySelector("#pl-badge-a");
    if (badgeA) {
      if (!fA.imag_img && fA.nearest_real_img) {
        badgeA.textContent = `DECODER-FREE · NEAREST REAL (${fmt(fA.nearest_real_sim, 2)})`;
      } else if (fA.switched) {
        badgeA.textContent = `SWITCH · ${fA.mode_label || "REPLAN"}`;
      } else if (fA.is_replan) {
        badgeA.textContent = (fA.mode_label || labelA).toUpperCase();
      } else {
        badgeA.textContent = p.showGhost ? "REAL vs GHOST" : "REAL";
      }
    }
    syncGoalInset();

    // Observation Canvas A
    const candSelected = p.selectedCand !== null && cands[p.selectedCand] ? cands[p.selectedCand] : null;
    const imagFileA =
      p.previewCandGhost && candSelected?.img
        ? candSelected.img
        : fA.imag_img || fA.nearest_real_img || null;
    const [rImgA, iImgA] = await Promise.all([
      loadImg(planningFrameUrl(p.task, fA.real_img)),
      loadImg(planningFrameUrl(p.task, imagFileA)),
    ]);
    drawGhostOnCanvas(root.querySelector("#pl-canvas-a"), rImgA, iImgA, {
      showGhost: p.showGhost,
      mode: p.ghostMode,
      alpha: p.ghostAlpha,
    });

    // Observation Canvas B (Compare mode)
    if (p.compare && fB) {
      const metaB = root.querySelector("#pl-meta-b");
      if (metaB) metaB.textContent = `Dist ${fmt(fB.dist, 2)} · V ${fmt(fB.value, 2)} · Drift ${fmt(fB.drift, 2)} · Cos ${fmt(fB.latent_cos, 2)}`;
      const badgeB = root.querySelector("#pl-badge-b");
      if (badgeB) badgeB.textContent = fB.is_replan ? (fB.mode_label || labelB).toUpperCase() : "COMPARE B";
      const [rImgB, iImgB] = await Promise.all([
        loadImg(planningFrameUrl(p.task, fB.real_img)),
        loadImg(planningFrameUrl(p.task, fB.imag_img || fB.nearest_real_img)),
      ]);
      drawGhostOnCanvas(root.querySelector("#pl-canvas-b"), rImgB, iImgB, {
        showGhost: p.showGhost,
        mode: p.ghostMode,
        alpha: p.ghostAlpha,
      });
    }

    // Update 3D PCA
    viewerInst?.updateFrame(
      loadedEpA,
      idx,
      {
        showFan: p.showFan,
        showDrift: p.showDrift,
        showGoal: p.showGoal,
        showMode0: p.showMode0,
        showFuture: plannerUi.showFuture,
        selectedCand: p.selectedCand,
        closestToGoalCand: closestToGoalIdx,
      },
      p.compare ? loadedEpB : null
    );

    // Dynamic PCA legend
    const legEl = root.querySelector("#pl-pca-legend");
    if (legEl) {
      const items = [
        `<span class="leg-item"><span class="leg-swatch" style="background:${pal.real};"></span>Real (${esc(labelA)})</span>`,
      ];
      if (p.compare && loadedEpB) {
        items.push(`<span class="leg-item"><span class="leg-swatch" style="background:${pal.runs[1]};"></span>Compare (${esc(labelB)})</span>`);
      }
      if (plannerUi.showFuture) {
        items.push(`<span class="leg-item"><span class="leg-swatch dashed" style="color:${pal.real};"></span>Actual future</span>`);
      }
      if (p.showFan && cands.length) {
        items.push(`<span class="leg-item"><span class="leg-swatch" style="background:${pal.imag};"></span>Chosen branch</span>`);
        if (closestToGoalIdx !== null && closestToGoalIdx !== chosenIdx) {
          items.push(`<span class="leg-item"><span class="leg-swatch-ring" style="border-color:${pal.real};"></span>Closest to goal</span>`);
        }
        if (p.showMode0 && cands.some((c) => c.is_mode0)) {
          items.push(`<span class="leg-item"><span class="leg-swatch" style="background:${pal.mode0};"></span>Prior mode #0</span>`);
        }
      }
      if (p.showDrift) {
        items.push(`<span class="leg-item"><span class="leg-swatch dashed" style="color:${pal.alert};"></span>Drift gap</span>`);
      }
      if (p.showGoal) {
        items.push(`<span class="leg-item"><span style="color:${pal.goal};">★</span> Goal</span>`);
      }
      legEl.innerHTML = items.join("");
    }

    // Left debugger card: candidate ranking + value calibration
    const rankPill = root.querySelector("#pl-rank-pill");
    const rankMeta = root.querySelector("#pl-rank-meta");
    const rankList = root.querySelector("#pl-rank-list");
    if (rankList) {
      if (!cands.length) {
        if (rankPill) {
          rankPill.className = "pill debug-status-pill";
          rankPill.textContent = "—";
        }
        if (rankMeta) rankMeta.textContent = "No candidate fan at this step";
        rankList.innerHTML = `<div class="debug-empty">No candidate fan at this step — scrub to a replan tick.</div>`;
      } else {
        const misrank =
          chosenIdx !== null &&
          closestToGoalIdx !== null &&
          chosenIdx !== closestToGoalIdx;
        const aligned =
          chosenIdx !== null &&
          closestToGoalIdx !== null &&
          chosenIdx === closestToGoalIdx;
        if (rankPill) {
          rankPill.className = `pill debug-status-pill ${
            misrank ? "pill-warn" : aligned ? "pill-ok" : ""
          }`;
          rankPill.textContent = misrank
            ? "⚠ Value Mis-rank"
            : aligned
            ? "✓ Aligned"
            : "—";
        }
        if (rankMeta) {
          rankMeta.textContent = `Closest Cand #${
            closestToGoalIdx !== null ? closestToGoalIdx + 1 : "—"
          } · Chosen Cand #${chosenIdx !== null ? chosenIdx + 1 : "—"}${
            closestToGoalIdx !== null && ranking.closestDist !== null
              ? ` · Goal L2 ${fmt(ranking.closestDist, 3)}`
              : ""
          }`;
        }
        const scoreVals = ranking.sorted.map((it) => Number(it.cand.score));
        const finiteScores = scoreVals.filter((v) => Number.isFinite(v));
        const sMin = finiteScores.length ? Math.min(...finiteScores) : 0;
        const sMax = finiteScores.length ? Math.max(...finiteScores) : 1;
        const sSpan = Math.max(sMax - sMin, 1e-6);
        rankList.innerHTML = ranking.sorted
          .map((item, rankIdx) => {
            const c = item.cand;
            const scoreNum = Number(c.score);
            const frac = Number.isFinite(scoreNum)
              ? Math.max(0, Math.min(1, (scoreNum - sMin) / sSpan))
              : 0;
            const pct = 8 + 92 * frac;
            const badges = [];
            if (c.chosen) badges.push(`<span class="rank-badge rank-badge-chosen">Chosen</span>`);
            if (c.is_mode0) badges.push(`<span class="rank-badge rank-badge-mode0">Mode #0</span>`);
            if (item.ci === closestToGoalIdx) {
              badges.push(`<span class="rank-badge rank-badge-closest">Closest</span>`);
            }
            const isActive = item.ci === activeCandIdx;
            return `
              <button type="button" class="cand-rank-row ${isActive ? "active" : ""}" data-cand-idx="${item.ci}" title="Select candidate ${item.ci + 1}">
                <span class="mono cand-rank-pos" title="Rank #${rankIdx + 1} (Cand #${item.ci + 1})">#${rankIdx + 1} <span class="muted">C${item.ci + 1}</span></span>
                <span class="cand-rank-bar"><span class="cand-rank-fill" style="width:${pct.toFixed(1)}%;"></span></span>
                <span class="mono cand-rank-nums">C ${fmt(c.cost, 2)} · S ${fmt(c.score, 2)}</span>
                <span class="mono cand-rank-nums">V ${fmt(c.value, 2)} · Δ ${fmt(c.delta_vs_mode, 2)}</span>
                <span class="cand-rank-badges">${badges.join("")}</span>
              </button>`;
          })
          .join("");
      }
    }

    // Right debugger card: What-If rollout filmstrip
    void refreshWhatIf(loadedEpA, fA, idx, repFrame, cands, activeCandIdx, {
      closestToGoalIdx,
      chosenIdx,
    });

    // Collapsible Latent Heatmaps (only draw when opened for max speed!)
    if (root.querySelector("#pl-acc-heatmaps")?.open) {
      const zr = fA.z_real || [];
      const zi = fA.z_imag || [];
      const diff = zr.length && zi.length === zr.length ? zr.map((v, i) => Math.abs(zi[i] - v)) : [];
      drawHeatmap(root.querySelector("#pl-hm-real"), { matrix: toMatrix2D(zr), cmap: "rdbu", min: -2.5, max: 2.5 });
      drawHeatmap(root.querySelector("#pl-hm-imag"), { matrix: toMatrix2D(zi), cmap: "rdbu", min: -2.5, max: 2.5 });
      drawHeatmap(root.querySelector("#pl-hm-diff"), { matrix: toMatrix2D(diff), cmap: "inferno", min: 0 });
    }

    // Collapsible Episode Curves
    if (root.querySelector("#pl-acc-curves")?.open) {
      const xLbls = framesA.map((f, i) => `t=${f.t ?? i}`);
      lastValSpec = {
        title: "Episode Value V(z, z_goal)",
        xLabels: xLbls,
        activeIdx: idx,
        series: [
          { name: labelA, color: pal.real, values: framesA.map((f) => f.value) },
          ...(p.compare && loadedEpB ? [{ name: labelB, color: pal.runs[1], values: loadedEpB.frames.map((f) => f.value) }] : []),
        ],
      };
      lastDriftSpec = {
        title: "Episode Latent Drift ||ẑ − z||",
        xLabels: xLbls,
        yMin: 0,
        activeIdx: idx,
        series: [
          { name: labelA, color: pal.imag, values: framesA.map((f) => f.drift) },
          ...(p.compare && loadedEpB ? [{ name: labelB, color: pal.runs[1], values: loadedEpB.frames.map((f) => f.drift) }] : []),
        ],
      };
      lastDistSpec = {
        title: "Distance to Goal",
        xLabels: xLbls,
        yMin: 0,
        activeIdx: idx,
        series: [
          { name: labelA, color: pal.runs[2] || pal.ok, values: framesA.map((f) => f.dist) },
          ...(p.compare && loadedEpB ? [{ name: labelB, color: pal.runs[1], values: loadedEpB.frames.map((f) => f.dist) }] : []),
        ],
      };
      drawLineChart(root.querySelector("#pl-chart-val"), lastValSpec);
      drawLineChart(root.querySelector("#pl-chart-drift"), lastDriftSpec);
      drawLineChart(root.querySelector("#pl-chart-dist"), lastDistSpec);
    }
  }

  // Selector bindings
  root.querySelector("#pl-task")?.addEventListener("change", (ev) => {
    p.task = ev.target.value;
    p.bench = null;
    p.epIdx = 0;
    p.frameIdx = 0;
    p.selectedCand = null;
    clearWhatIfCache();
    renderPlannerView(root);
  });
  root.querySelector("#pl-bench")?.addEventListener("change", (ev) => {
    p.bench = ev.target.value;
    p.epIdx = 0;
    p.frameIdx = 0;
    p.selectedCand = null;
    clearWhatIfCache();
    renderPlannerView(root);
  });
  root.querySelector("#pl-ep")?.addEventListener("change", (ev) => {
    p.epIdx = Number(ev.target.value);
    p.frameIdx = 0;
    p.selectedCand = null;
    clearWhatIfCache();
    renderPlannerView(root);
  });
  root.querySelector("#pl-a")?.addEventListener("change", (ev) => {
    p.plannerA = ev.target.value;
    p.selectedCand = null;
    clearWhatIfCache();
    renderPlannerView(root);
  });
  root.querySelector("#pl-b")?.addEventListener("change", (ev) => {
    p.plannerB = ev.target.value;
    clearWhatIfCache();
    renderPlannerView(root);
  });
  root.querySelector("#pl-compare-btn")?.addEventListener("click", () => {
    p.compare = !p.compare;
    clearWhatIfCache();
    renderPlannerView(root);
  });

  // Contextual popovers
  const bindPopover = (btnId, popId) => {
    const btn = root.querySelector(`#${btnId}`);
    const pop = root.querySelector(`#${popId}`);
    if (!btn || !pop) return;
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const willOpen = pop.hidden;
      root.querySelectorAll(".popover").forEach((el) => (el.hidden = true));
      pop.hidden = !willOpen;
    });
    pop.addEventListener("click", (ev) => ev.stopPropagation());
  };
  bindPopover("btn-ghost-pop", "pop-ghost");
  bindPopover("btn-layers-pop", "pop-layers");
  bindPopover("btn-gif-pop", "pop-gif");

  root.querySelector("#pl-ghost-chk")?.addEventListener("change", (ev) => {
    p.showGhost = ev.target.checked;
    syncGhostButton();
    drawCurrentFrame();
  });
  root.querySelector("#pl-ghost-mode")?.addEventListener("change", (ev) => {
    p.ghostMode = ev.target.value;
    drawCurrentFrame();
  });
  root.querySelector("#pl-ghost-alpha")?.addEventListener("input", (ev) => {
    p.ghostAlpha = Number(ev.target.value);
    const lbl = root.querySelector("#pl-ghost-alpha-lbl");
    if (lbl) lbl.textContent = `${Math.round(p.ghostAlpha * 100)}%`;
    drawCurrentFrame();
  });
  root.querySelector("#pl-goal-inset-chk")?.addEventListener("change", (ev) => {
    plannerUi.showGoalInset = ev.target.checked;
    syncGoalInset();
  });

  root.querySelector("#pl-bg-op")?.addEventListener("input", (ev) => {
    const pct = Number(ev.target.value);
    p.bgOpacity = pct / 100;
    const lbl = root.querySelector("#pl-bg-op-val");
    if (lbl) lbl.textContent = `${pct}%`;
    viewerInst?.setBgOpacity(p.bgOpacity);
  });

  root.querySelectorAll("[data-pdims]").forEach((btn) => {
    btn.addEventListener("click", () => {
      p.dims = Number(btn.dataset.pdims);
      root.querySelectorAll("[data-pdims]").forEach((b) => b.classList.toggle("active", Number(b.dataset.pdims) === p.dims));
      viewerInst?.setDims(p.dims);
      drawCurrentFrame();
    });
  });

  root.querySelector("#pl-chk-fan")?.addEventListener("change", (ev) => { p.showFan = ev.target.checked; drawCurrentFrame(); });
  root.querySelector("#pl-chk-future")?.addEventListener("change", (ev) => { plannerUi.showFuture = ev.target.checked; drawCurrentFrame(); });
  root.querySelector("#pl-chk-drift")?.addEventListener("change", (ev) => { p.showDrift = ev.target.checked; drawCurrentFrame(); });
  root.querySelector("#pl-chk-goal")?.addEventListener("change", (ev) => { p.showGoal = ev.target.checked; drawCurrentFrame(); });
  root.querySelector("#pl-chk-mode0")?.addEventListener("change", (ev) => { p.showMode0 = ev.target.checked; drawCurrentFrame(); });
  root.querySelector("#btn-pl-reset")?.addEventListener("click", () => viewerInst?.resetCamera());

  // Candidate row selection (left debugger card)
  root.querySelector("#pl-rank-list")?.addEventListener("click", (ev) => {
    const row = ev.target.closest?.("[data-cand-idx]");
    if (!row) return;
    const ci = Number(row.dataset.candIdx);
    const rep = getActiveReplanFrame(p.frameIdx);
    const cands = rep?.cands || [];
    if (!Number.isInteger(ci) || !cands[ci]) return;
    p.selectedCand = ci;
    p.previewCandGhost = true;
    if (!p.showGhost) {
      p.showGhost = true;
      syncGhostButton();
    }
    drawCurrentFrame();
  });

  // Candidate stepper buttons
  const stepCand = (delta) => {
    const rep = getActiveReplanFrame(p.frameIdx);
    const cands = rep?.cands || [];
    if (!cands.length) return;
    const chosenRaw = cands.findIndex((c) => c.chosen);
    const fallback = chosenRaw >= 0 ? chosenRaw : 0;
    const cur = p.selectedCand !== null && cands[p.selectedCand] ? p.selectedCand : fallback;
    p.selectedCand = (cur + delta + cands.length) % cands.length;
    drawCurrentFrame();
  };
  root.querySelector("#btn-cand-prev")?.addEventListener("click", () => stepCand(-1));
  root.querySelector("#btn-cand-next")?.addEventListener("click", () => stepCand(1));
  root.querySelector("#btn-cand-ghost")?.addEventListener("click", () => {
    p.previewCandGhost = !p.previewCandGhost;
    if (p.previewCandGhost && !p.showGhost) {
      p.showGhost = true;
      syncGhostButton();
    }
    drawCurrentFrame();
  });
  root.querySelector("#btn-cand-clear")?.addEventListener("click", () => {
    p.selectedCand = null;
    p.previewCandGhost = false;
    drawCurrentFrame();
  });

  if (plannerKeyHandler) window.removeEventListener("keydown", plannerKeyHandler);
  plannerKeyHandler = (ev) => {
    if (!root.isConnected) return;
    if (ev.key !== "Escape") return;
    const tag = (ev.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if (p.selectedCand === null && !p.previewCandGhost) return;
    p.selectedCand = null;
    p.previewCandGhost = false;
    drawCurrentFrame();
  };
  window.addEventListener("keydown", plannerKeyHandler);

  // Playback controls
  const playBtn = root.querySelector("#btn-pl-play");
  const togglePlay = () => {
    if (p.playing) {
      stopPlannerPlayback();
      if (playBtn) playBtn.textContent = "▶ Play";
      return;
    }
    p.playing = true;
    if (playBtn) playBtn.textContent = "⏸ Pause";
    playTimer = setInterval(() => {
      if (!framesA.length) return;
      p.frameIdx = (p.frameIdx + 1) % framesA.length;
      drawCurrentFrame();
    }, Math.max(80, Math.round(1000 / Math.max(1, p.fps))));
  };
  playBtn?.addEventListener("click", togglePlay);
  root.querySelector("#btn-pl-prev")?.addEventListener("click", () => {
    stopPlannerPlayback();
    if (playBtn) playBtn.textContent = "▶ Play";
    p.frameIdx = Math.max(0, p.frameIdx - 1);
    drawCurrentFrame();
  });
  root.querySelector("#btn-pl-next")?.addEventListener("click", () => {
    stopPlannerPlayback();
    if (playBtn) playBtn.textContent = "▶ Play";
    p.frameIdx = Math.min(Math.max(0, framesA.length - 1), p.frameIdx + 1);
    drawCurrentFrame();
  });
  root.querySelector("#pl-fps")?.addEventListener("change", (ev) => {
    p.fps = Number(ev.target.value) || 4;
    if (p.playing) {
      togglePlay();
      togglePlay();
    }
  });

  // Exports
  root.querySelector("#btn-obs-png")?.addEventListener("click", () => {
    downloadCanvasPNG(root.querySelector("#pl-canvas-a"), `latentlab_obs_ep${p.epIdx}_t${p.frameIdx}.png`);
  });
  root.querySelector("#btn-pl-pca-png")?.addEventListener("click", () => {
    downloadCanvasPNG(root.querySelector("#pl-pca-canvas"), `latentlab_pca_ep${p.epIdx}_t${p.frameIdx}.png`);
  });
  root.querySelector("#btn-pl-val-svg")?.addEventListener("click", () => {
    if (lastValSpec) downloadSVG(buildLineChartSVG(lastValSpec), `latentlab_value_ep${p.epIdx}.svg`);
  });
  root.querySelector("#btn-pl-drift-svg")?.addEventListener("click", () => {
    if (lastDriftSpec) downloadSVG(buildLineChartSVG(lastDriftSpec), `latentlab_drift_ep${p.epIdx}.svg`);
  });
  root.querySelector("#btn-pl-dist-svg")?.addEventListener("click", () => {
    if (lastDistSpec) downloadSVG(buildLineChartSVG(lastDistSpec), `latentlab_dist_ep${p.epIdx}.svg`);
  });

  root.querySelector("#pl-acc-heatmaps")?.addEventListener("toggle", drawCurrentFrame);
  root.querySelector("#pl-acc-curves")?.addEventListener("toggle", drawCurrentFrame);

  // GIF Export (live mode only)
  root.querySelector("#btn-gif-go")?.addEventListener("click", async () => {
    const st = root.querySelector("#gif-status");
    if (st) st.textContent = "Rendering GIF…";
    try {
      const res = await fetch("/api/planning/export_gif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task: p.task,
          bench: p.bench,
          ep_idx: p.epIdx,
          planner_a: p.plannerA,
          planner_b: p.compare ? p.plannerB : null,
          compare: p.compare,
          show_ghost: p.showGhost,
          ghost_mode: p.ghostMode,
          ghost_alpha: p.ghostAlpha,
          pca_dims: Number(root.querySelector("#gif-dims")?.value || 2),
          fps: Number(root.querySelector("#gif-fps")?.value || 3),
        }),
      });
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      const blob = await res.blob();
      downloadBlob(blob, `latentlab_${p.task}_ep${p.epIdx}_${p.plannerA}.gif`);
      if (st) st.textContent = "Downloaded ✓";
    } catch (err) {
      if (st) st.textContent = `Error: ${err.message}`;
    }
  });

  await drawCurrentFrame();
}
