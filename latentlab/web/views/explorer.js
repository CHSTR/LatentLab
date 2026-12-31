/**
 * View: Explorer — flagship ViT Layer & Trajectory Visual Debugger
 * Procrustes-aligned multi-tap 2D/3D embedding explorer across all captured layers
 * (vit.*, pre_proj, post_proj), with a clickable tap rail, episode trajectory player,
 * and a ViT Layer & Attention Inspector (RGB thumbnail, metadata, CLS attention overlay,
 * depth profile chart, kNN neighbors).
 */
import { drawAttentionOverlay } from "../attention.js";
import { createDualManifoldStage } from "../charts/dual_manifold.js";
import { drawLineChart } from "../charts/line_chart.js";
import { getProjection, getStepSummary, postJSON, thumbUrl } from "../core/api.js";
import { getPalette, viridisColor } from "../core/colors.js";
import { downloadCanvasPNG } from "../core/export.js";
import { state } from "../core/store.js";
import { createViewer } from "../viewer.js";
import { renderPredictorExplorer } from "./predictor_explorer.js";

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function shortLayerName(name, allLayers) {
  const s = String(name || "");
  if (!Array.isArray(allLayers) || allLayers.length < 2) return s;
  const partsList = allLayers.map((l) => String(l || "").split("."));
  let shared = 0;
  const minLen = Math.min(...partsList.map((p) => p.length));
  while (shared < minLen - 1 && partsList.every((p) => p[shared] === partsList[0][shared])) {
    shared += 1;
  }
  const trimmed = shared > 0 ? s.split(".").slice(shared).join(".") : s;
  return trimmed.replace(/^encoder\./, "") || s;
}

function fmt(v, d = 3) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function loadImage(url) {
  return new Promise((resolve) => {
    if (!url) return resolve(null);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

let explorerViewer = null;
let dualStage = null;
let trajTimer = null;
let keyAbort = null;
let attnSeq = 0;
let inspectSeq = 0;

function stopTrajTimer() {
  if (trajTimer) {
    clearInterval(trajTimer);
    trajTimer = null;
  }
  state.explorer.playingTraj = false;
}

export function cleanupExplorer() {
  stopTrajTimer();
  if (keyAbort) {
    keyAbort.abort();
    keyAbort = null;
  }
  if (explorerViewer?.dispose) {
    try {
      explorerViewer.dispose();
    } catch {}
  }
  explorerViewer = null;
  try {
    dualStage?.destroy?.();
  } catch {}
  dualStage = null;
}

function clampLayerIdx(value, count) {
  const maxIdx = Math.max(0, count - 1);
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(maxIdx, Math.round(n)));
}

function normalizeCoords(coords, count, dims) {
  const src = Array.isArray(coords) ? coords : [];
  const d = dims === 3 ? 3 : 2;
  const out = [];
  if (src.length && Array.isArray(src[0])) {
    for (let i = 0; i < count; i++) {
      const p = src[i] || [];
      const pt = [];
      for (let k = 0; k < d; k++) pt.push(Number(p[k]) || 0);
      out.push(pt);
    }
    return out;
  }
  for (let i = 0; i < count; i++) {
    const pt = [];
    for (let k = 0; k < d; k++) pt.push(Number(src[i * d + k]) || 0);
    out.push(pt);
  }
  return out;
}

function computeDisplacements(a, b) {
  const out = [];
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const pa = a[i] || [];
    const pb = b[i] || [];
    let sum = 0;
    const d = Math.max(pa.length, pb.length);
    for (let k = 0; k < d; k++) {
      const diff = (Number(pa[k]) || 0) - (Number(pb[k]) || 0);
      sum += diff * diff;
    }
    out.push(Math.sqrt(sum));
  }
  return out;
}

function buildTopMovers(displacements, epVals) {
  const ranked = [];
  for (let i = 0; i < displacements.length; i++) {
    const value = Number(displacements[i]);
    if (!Number.isFinite(value)) continue;
    ranked.push({ row: i, displacement: value });
  }
  ranked.sort((x, y) => y.displacement - x.displacement);
  return ranked.slice(0, 8).map((item) => ({
    row: item.row,
    displacement: Number(item.displacement.toFixed(4)),
    ...(epVals && epVals[item.row] !== undefined ? { episode: epVals[item.row] } : {}),
  }));
}

function sampleMetaRows(meta, sampleIdx) {
  return Object.entries(meta || {})
    .slice(0, 8)
    .map(([k, arr]) => {
      const v = arr?.[sampleIdx];
      const txt = Array.isArray(v)
        ? `[${v.map((x) => fmt(x, 2)).join(", ")}]`
        : typeof v === "number"
        ? fmt(v, 3)
        : String(v ?? "—");
      return `<tr><td class="mono muted">${esc(k)}</td><td class="mono">${esc(txt)}</td></tr>`;
    })
    .join("");
}

async function mountPredictor(root, ex) {
  const host = root.querySelector("#ex-predictor-root");
  if (!host) return;
  try {
    await renderPredictorExplorer(root.querySelector("#ex-predictor-root"), { dims: ex.dims });
  } catch (err) {
    host.innerHTML = `<div class="empty-state">Predictor Latent Explorer unavailable: ${esc(err?.message || err)}</div>`;
  }
}

export async function renderExplorerView(root) {
  cleanupExplorer();

  if (!state.runInfo?.runs?.length) {
    root.innerHTML = `<div class="container"><div class="empty-state">No Encoder RunStore loaded (Explorer requires logged representations).</div><section id="ex-predictor-root"></section></div>`;
    await mountPredictor(root, state.explorer);
    return;
  }

  root.innerHTML = `<div class="container"><div class="empty-state">Computing Procrustes-aligned projections…</div></div>`;
  if (!state.stepSummary || state.stepSummary.step !== state.step) {
    state.stepSummary = await getStepSummary(state.step, state.activeRunId);
  }
  const summary = state.stepSummary;
  const ex = state.explorer;
  const layers = summary.layers || [];
  ex.layerIdx = Math.max(0, Math.min(ex.layerIdx, Math.max(0, layers.length - 1)));

  let proj = null;
  try {
    proj = await getProjection({
      run_id: state.activeRunId,
      step: state.step,
      method: ex.method,
      dims: ex.dims,
      align: ex.align,
    });
    ex.projection = proj;
  } catch (err) {
    root.innerHTML = `<div class="container"><div class="empty-state">Projection failed: ${esc(err.message)}</div><section id="ex-predictor-root"></section></div>`;
    await mountPredictor(root, state.explorer);
    return;
  }

  const metaCols = state.runInfo?.metadata_columns || [];
  const roles = { ...(state.runInfo?.roles || {}), ...(summary.roles || {}) };
  const roleByLayer = {};
  for (const [r, l] of Object.entries(roles)) roleByLayer[l] = r;

  const activeLayer = layers[ex.layerIdx] || summary.ref_layer;

  // Episode / trajectory column (if logged in metadata)
  const metaObj = state.runInfo?.metadata || {};
  const epKey = Object.keys(metaObj).find((k) =>
    ["episode", "episode_id", "traj_id"].includes(String(k).toLowerCase())
  );
  const epVals = epKey
    ? (metaObj[epKey] || []).map((v) => (Array.isArray(v) ? v[0] : v))
    : [];
  const epUniq = [];
  for (const v of epVals) {
    const s = String(v);
    if (!epUniq.includes(s)) epUniq.push(s);
  }
  if (epKey && epUniq.length) {
    if (ex.trajEp === null || ex.trajEp === undefined || !epUniq.includes(String(ex.trajEp))) {
      ex.trajEp = epUniq[0];
    }
  } else {
    ex.trajEp = null;
  }

  if (typeof ex.compareLayers !== "boolean") ex.compareLayers = false;
  if (ex.layerAIdx === null || ex.layerAIdx === undefined) ex.layerAIdx = 0;
  if (ex.layerBIdx === null || ex.layerBIdx === undefined) {
    ex.layerBIdx = Math.max(0, layers.length - 1);
  }
  ex.layerAIdx = clampLayerIdx(ex.layerAIdx, layers.length);
  ex.layerBIdx = clampLayerIdx(ex.layerBIdx, layers.length);

  const compareLayers = ex.compareLayers === true;
  const layerA = layers[ex.layerAIdx] || summary.ref_layer;
  const layerB = layers[ex.layerBIdx] || summary.ref_layer;

  let compareInfo = null;
  if (compareLayers) {
    const n = proj.n || 0;
    const leftCoords = normalizeCoords(proj.projections?.[layerA]?.coords, n, ex.dims);
    const rightCoords = normalizeCoords(proj.projections?.[layerB]?.coords, n, ex.dims);
    const displacements = computeDisplacements(leftCoords, rightCoords);
    const topMovers = buildTopMovers(displacements, epVals);
    const episodeRows = epFrames();

    const geomA = summary.geometry?.[layerA] || {};
    const geomB = summary.geometry?.[layerB] || {};
    const ia = layers.indexOf(layerA);
    const ib = layers.indexOf(layerB);
    let cmp = null;
    if (!state.staticMode) {
      try {
        cmp = await postJSON("/api/compare", {
          run_id: state.activeRunId,
          step: state.step,
          a: layerA,
          b: layerB,
        });
      } catch {}
    }
    const meanShift = displacements.length
      ? displacements.reduce((s, v) => s + v, 0) / displacements.length
      : null;
    const hiddenInA =
      cmp?.directional?.hidden_in_a_from_b ??
      (layerB === summary.ref_layer
        ? summary.directional_vs_ref?.[layerA]?.hidden_variance_fraction ?? null
        : null);
    const r2AToB =
      cmp?.directional?.r2_a_to_b ??
      (layerB === summary.ref_layer
        ? summary.directional_vs_ref?.[layerA]?.r2_layer_to_ref ?? null
        : null);
    const knnOverlap =
      cmp?.neighborhood?.knn_overlap ??
      (layerB === summary.ref_layer
        ? summary.neighborhoods_vs_ref?.[layerA]?.knn_overlap ?? null
        : null);
    const rankA = geomA.effective_rank ?? null;
    const rankB = geomB.effective_rank ?? null;
    const metrics = {
      unbiased_cka: cmp?.unbiased_cka ?? summary.cka_matrix?.[ia]?.[ib] ?? null,
      hidden_in_a_from_b: hiddenInA,
      r2_a_to_b: r2AToB,
      knn_overlap: knnOverlap,
      mean_shift: meanShift,
      rank_a: rankA,
      rank_b: rankB,
      // Aliases consumed by the shared Dual Manifold stage metric chips.
      hidden: hiddenInA,
      norm_shift: meanShift,
      rank: rankA !== null || rankB !== null ? [rankA, rankB] : null,
    };

    compareInfo = {
      leftCoords,
      rightCoords,
      displacements,
      topMovers,
      episodeRows,
      metrics,
    };
  }

  const railHtml = layers
    .map((l, i) => {
      const role = roleByLayer[l] || (l === summary.ref_layer ? "latent" : "");
      const shortLbl = shortLayerName(l, layers);
      return `<button type="button" class="layer-chip ${i === ex.layerIdx ? "active" : ""}" data-ex-layer-idx="${i}" title="${esc(l)}">${esc(shortLbl)} ${
        role ? `<span class="role-tag">${esc(role)}</span>` : ""
      }</button>`;
    })
    .join("");

  const layerSelectorHtml = (id, label, valueIdx) => `
    <label class="field-inline">
      <span class="field-label">${label}</span>
      <select id="${id}" class="select-compact" aria-label="${label}">
        ${layers
          .map((l, i) => {
            const role = roleByLayer[l] || (l === summary.ref_layer ? "latent" : "");
            const lbl = shortLayerName(l, layers);
            return `<option value="${i}" ${i === valueIdx ? "selected" : ""} title="${esc(l)}">${esc(lbl)}${role ? ` · ${esc(role)}` : ""}</option>`;
          })
          .join("")}
      </select>
    </label>`;

  const epToolbar =
    epKey && epUniq.length
      ? `
        <div class="context-divider"></div>
        <label class="field-inline">
          <span class="field-label">Episode</span>
          <select id="ex-ep-select" class="select-compact" aria-label="Episode">
            ${epUniq
              .map(
                (e) =>
                  `<option value="${esc(e)}" ${String(ex.trajEp) === e ? "selected" : ""}>${esc(e)}</option>`
              )
              .join("")}
          </select>
        </label>
        ${compareLayers ? "" : `<button type="button" id="btn-ex-traj" class="btn btn-ghost">▶ Trajectory</button>`}`
      : "";

  const modeToggleHtml = `
    <div class="seg-mini" role="tablist" aria-label="Explorer mode">
      <button type="button" class="seg-mini-btn ${compareLayers ? "" : "active"}" data-ex-compare="0">Single Layer</button>
      <button type="button" class="seg-mini-btn ${compareLayers ? "active" : ""}" data-ex-compare="1">Compare 2 Layers</button>
    </div>`;

  const colorSelectHtml = `
    <label class="field-inline">
      <span class="field-label">Color by</span>
      <select id="ex-color-by" class="select-compact">
        <option value="hidden" ${ex.colorBy === "hidden" ? "selected" : ""}>Hidden error (Z→L)</option>
        <option value="distortion" ${ex.colorBy === "distortion" ? "selected" : ""}>kNN distortion vs Z</option>
        <option value="norm" ${ex.colorBy === "norm" ? "selected" : ""}>True high-D ||z||</option>
        ${compareLayers ? `<option value="shift" ${ex.colorBy === "shift" ? "selected" : ""}>Layer A→B Shift</option>` : ""}
        ${metaCols.map((c) => `<option value="meta:${esc(c)}" ${ex.colorBy === "meta:" + c ? "selected" : ""}>meta: ${esc(c)}</option>`).join("")}
      </select>
    </label>`;

  const tapControlsHtml = compareLayers
    ? `${layerSelectorHtml("ex-layer-a", "Layer A", ex.layerAIdx)}
       ${layerSelectorHtml("ex-layer-b", "Layer B", ex.layerBIdx)}`
    : `
        <div class="context-divider"></div>
        <label class="field-inline" style="flex:1;min-width:170px;max-width:290px;">
          <span class="field-label">Tap</span>
          <input id="ex-layer-slider" type="range" min="0" max="${Math.max(0, layers.length - 1)}" step="1" value="${ex.layerIdx}" style="flex:1;min-width:72px;">
          <span class="mono" id="ex-layer-lbl" title="${esc(activeLayer)}" style="font-weight:650;min-width:68px;max-width:96px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(shortLayerName(activeLayer, layers))}</span>
        </label>`;

  const leftStageHtml = compareLayers
    ? `<div id="ex-dual-host"></div>`
    : `
        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title" id="ex-stage-title">${esc(activeLayer)} ${roleByLayer[activeLayer] ? `<span class="role-tag">${esc(roleByLayer[activeLayer])}</span>` : ""}</h2>
              <p class="card-sub">Procrustes-aligned across taps · Click any point or use [ / ] to scrub ViT layers</p>
            </div>
          </div>
          <div class="layer-rail" id="ex-layer-rail" role="tablist" aria-label="ViT and encoder taps">
            ${railHtml}
          </div>
          <div class="canvas-stage xl" id="ex-viewer-host">
            <canvas id="ex-viewer-canvas"></canvas>
          </div>
        </article>`;

  const inspectorSub = compareLayers
    ? `Sample RGB · metadata · Layer A / Layer B stats · CLS attention · depth profile`
    : `Sample RGB · metadata · CLS attention · depth profile`;
  const inspectorPrompt = compareLayers
    ? `Click any sample point in either Layer A or Layer B (or a Top Mover chip) to inspect its stats, thumbnail, metadata, and CLS attention for both layers.`
    : `Click any sample point in the projection to inspect its thumbnail, metadata, true high-D norm, CLS attention, and kNN neighbors vs Z.`;

  root.innerHTML = `
    <div class="container">
      <div class="card" style="padding:9px 13px;flex-direction:row;align-items:center;flex-wrap:wrap;gap:10px;">
        ${modeToggleHtml}
        <div class="context-divider"></div>
        <div class="seg-mini">
          <button type="button" class="seg-mini-btn ${ex.method === "pca" ? "active" : ""}" data-ex-method="pca">PCA</button>
          <button type="button" class="seg-mini-btn ${ex.method === "umap" ? "active" : ""}" data-ex-method="umap" ${state.staticMode ? "disabled" : ""}>UMAP</button>
        </div>
        <div class="seg-mini">
          <button type="button" class="seg-mini-btn ${ex.dims === 2 ? "active" : ""}" data-ex-dims="2">2D</button>
          <button type="button" class="seg-mini-btn ${ex.dims === 3 ? "active" : ""}" data-ex-dims="3">3D</button>
        </div>
        ${colorSelectHtml}
        ${tapControlsHtml}
        ${epToolbar}
        ${compareLayers ? "" : `<button type="button" id="btn-ex-png" class="btn btn-ghost">⤓ PNG</button>`}
      </div>

      <section class="grid-explorer">
        ${leftStageHtml}

        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">ViT Layer &amp; Attention Inspector</h2>
              <p class="card-sub">${inspectorSub}</p>
            </div>
          </div>
          <div id="ex-sample-panel" class="muted" style="font-size:12px;">
            ${inspectorPrompt}
          </div>
        </article>
      </section>

      <section id="ex-predictor-root"></section>
    </div>
  `;

  const host = root.querySelector("#ex-viewer-host");
  const canvas = root.querySelector("#ex-viewer-canvas");

  const getColorSpec = (layerName) => {
    const n = proj.n || 0;
    const pLayer = proj.projections?.[layerName];
    if (ex.colorBy === "shift") {
      const vals = compareInfo?.displacements || new Array(n).fill(0);
      return { values: vals, categorical: false, label: "Layer A→B Shift" };
    }
    if (ex.colorBy === "hidden") {
      return { values: summary.per_sample_hidden_error?.[layerName] || new Array(n).fill(0), categorical: false, label: "Hidden Error" };
    }
    if (ex.colorBy === "distortion") {
      return { values: summary.per_sample_distortion?.[layerName] || new Array(n).fill(0), categorical: false, label: "kNN Distortion" };
    }
    if (ex.colorBy === "norm") {
      return { values: pLayer?.norms || new Array(n).fill(0), categorical: false, label: "True ||z||" };
    }
    if (ex.colorBy.startsWith("meta:")) {
      const col = ex.colorBy.slice(5);
      const vals = (state.runInfo?.metadata || {})[col] || new Array(n).fill(0);
      const flat = vals.map((v) => (Array.isArray(v) ? v[0] : v));
      const uniq = new Set(flat);
      const isCat = typeof flat[0] === "string" || uniq.size <= 12;
      return { values: flat, categorical: isCat, label: col };
    }
    return { values: new Array(n).fill(0), categorical: false, label: "" };
  };

  const buildColors = (values, categorical) => {
    const pal = getPalette();
    if (!values.length) return [];
    if (categorical) {
      const uniq = [...new Set(values)];
      return values.map((v) => pal.runs[uniq.indexOf(v) % pal.runs.length]);
    }
    const nums = values.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
    const lo = Math.min(...nums);
    const hi = Math.max(...nums);
    const span = Math.max(hi - lo, 1e-8);
    return nums.map((v) => {
      const [r, g, b] = viridisColor((v - lo) / span);
      return `rgb(${r},${g},${b})`;
    });
  };

  function epFrames() {
    if (!epKey) return [];
    const out = [];
    for (let i = 0; i < epVals.length; i++) {
      if (String(epVals[i]) === String(ex.trajEp)) out.push(i);
    }
    return out;
  }

  function drawFallback(layerName) {
    if (!host) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = host.clientWidth || 640;
    canvas.height = host.clientHeight || 420;
    ctx.fillStyle = "#0c1220";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const pts = proj.projections?.[layerName]?.coords || [];
    if (!pts.length) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const pt of pts) {
      minX = Math.min(minX, pt[0] || 0); maxX = Math.max(maxX, pt[0] || 0);
      minY = Math.min(minY, pt[1] || 0); maxY = Math.max(maxY, pt[1] || 0);
    }
    const spanX = Math.max(maxX - minX, 1e-8);
    const spanY = Math.max(maxY - minY, 1e-8);
    ctx.fillStyle = "#38bdf8";
    for (const pt of pts) {
      const x = canvas.width * 0.5 + (((pt[0] || 0) - (minX + maxX) / 2) / spanX) * canvas.width * 0.84;
      const y = canvas.height * 0.5 + (((pt[1] || 0) - (minY + maxY) / 2) / spanY) * canvas.height * 0.84;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function fetchAttentionFor(sampleIdx, layerName, canvasId, statusId, seq, myAttn) {
    postJSON("/api/attention", {
      run_id: state.activeRunId,
      step: state.step,
      layer: layerName,
      row: sampleIdx,
    })
      .then(async (payload) => {
        if (myAttn !== attnSeq || seq !== inspectSeq) return;
        const statusEl = root.querySelector(`#${statusId}`);
        const maps = payload?.maps || payload?.heads || [];
        if (!maps.length) {
          if (statusEl) statusEl.textContent = "No attention maps returned for this sample.";
          return;
        }
        const grid = payload?.grid || payload?.layout?.grid || [4, 4];
        const img = state.runInfo?.has_images
          ? await loadImage(thumbUrl(sampleIdx, state.activeRunId))
          : null;
        if (myAttn !== attnSeq || seq !== inspectSeq) return;
        const liveCanvas = root.querySelector(`#${canvasId}`);
        if (!liveCanvas) return;
        drawAttentionOverlay(liveCanvas, {
          image: img,
          maps,
          grid,
          head: null,
          alpha: 0.62,
        });
        if (statusEl) {
          statusEl.textContent = `${layerName} · ${maps.length} head${maps.length === 1 ? "" : "s"} · mean`;
        }
      })
      .catch((err) => {
        if (myAttn !== attnSeq || seq !== inspectSeq) return;
        const statusEl = root.querySelector(`#${statusId}`);
        if (statusEl) statusEl.textContent = `Attention unavailable: ${err.message}`;
      });
  }

  function inspectSampleCompare(sampleIdx) {
    const panel = root.querySelector("#ex-sample-panel");
    if (!panel || sampleIdx === null || sampleIdx === undefined) return;

    const seq = ++inspectSeq;
    const myAttn = ++attnSeq;
    const row = Number(sampleIdx);
    const pairs = [
      { tag: "Layer A", layerName: layerA },
      { tag: "Layer B", layerName: layerB },
    ];

    const layerBlocks = pairs
      .map(({ tag, layerName }, idx) => {
        const normVal = proj.projections?.[layerName]?.norms?.[row];
        const hidVal = summary.per_sample_hidden_error?.[layerName]?.[row];
        const role = roleByLayer[layerName];
        const hasAttn = Boolean(summary.attention_layers?.[layerName]) && !state.staticMode;
        const attnBlock = hasAttn
          ? `<div style="display:flex;flex-direction:column;gap:4px;">
              <div class="field-label">${tag} · ${esc(shortLayerName(layerName, layers))} CLS Attention</div>
              <div id="ex-attn-status-${idx}" class="muted mono" style="font-size:11px;">Loading attention…</div>
              <canvas id="ex-attn-overlay-${idx}" style="width:100%;height:155px;display:block;border-radius:8px;"></canvas>
            </div>`
          : `<div class="muted mono" style="font-size:11px;">No CLS attention captured for ${esc(layerName)}${state.staticMode ? " (live server required)" : ""}.</div>`;
        return `
          <div style="border:1px solid var(--border);border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:6px;">
            <div class="mono" style="font-weight:700;color:var(--text);font-size:11.5px;">${tag} · ${esc(shortLayerName(layerName, layers))} ${role ? `<span class="role-tag">${esc(role)}</span>` : ""}</div>
            <div class="mono muted" style="font-size:11px;">${esc(layerName)} · ||z|| = ${fmt(normVal, 2)} · Hidden Error = ${fmt(hidVal, 3)}</div>
            ${attnBlock}
            ${state.staticMode ? "" : `<div id="ex-knn-slot-${idx}" class="muted mono" style="font-size:11px;">Loading neighbors…</div>`}
          </div>`;
      })
      .join("");

    const metaRows = sampleMetaRows(state.runInfo?.metadata || {}, row);
    const dispVal = compareInfo?.displacements?.[row];

    panel.innerHTML = `
      <div style="display:flex;flex-direction:column;gap:10px;">
        <div style="display:flex;align-items:center;gap:10px;">
          ${state.runInfo?.has_images ? `<img src="${thumbUrl(row, state.activeRunId)}" style="width:64px;height:64px;border-radius:7px;border:1px solid var(--border-strong);object-fit:cover;">` : ""}
          <div>
            <div class="mono" style="font-weight:700;color:var(--text);">Sample #${row}</div>
            <div class="mono muted" style="font-size:11px;">Shift ||A→B|| = ${fmt(dispVal, 3)} · ${esc(shortLayerName(layerA, layers))} → ${esc(shortLayerName(layerB, layers))}</div>
          </div>
        </div>
        ${layerBlocks}
        <div style="display:flex;flex-direction:column;gap:4px;">
          <div class="field-label">Sample Depth Profile — Hidden Error &amp; kNN Distortion</div>
          <canvas id="ex-depth-chart" style="width:100%;height:125px;display:block;border-radius:8px;"></canvas>
        </div>
        <table class="data-table"><tbody>${metaRows}</tbody></table>
      </div>
    `;

    dualStage?.setSelection?.(row);

    const depthCanvas = panel.querySelector("#ex-depth-chart");
    if (depthCanvas && layers.length) {
      const pal = getPalette();
      drawLineChart(depthCanvas, {
        xLabels: layers.map((l) => shortLayerName(l, layers)),
        series: [
          {
            name: "Hidden Error (Z→L)",
            color: pal.imag,
            values: layers.map((l) => summary.per_sample_hidden_error?.[l]?.[row]),
          },
          {
            name: "kNN Distortion",
            color: pal.mode0,
            values: layers.map((l) => summary.per_sample_distortion?.[l]?.[row]),
          },
        ],
        activeIdx: layers.indexOf(layerB),
      });
    }

    if (!state.staticMode) {
      const fmtNb = (arr) =>
        (arr || [])
          .map((n) => `#${n.index ?? n.idx ?? n}`)
          .join(", ") || "—";
      pairs.forEach(({ layerName }, idx) => {
        postJSON("/api/neighbors", {
          run_id: state.activeRunId,
          step: state.step,
          layer: layerName,
          row,
          k: 5,
        })
          .then((nb) => {
            if (seq !== inspectSeq) return;
            const slot = root.querySelector(`#ex-knn-slot-${idx}`);
            if (!slot) return;
            slot.innerHTML = `Layer kNN: ${fmtNb(nb.layer_neighbors)}<br>Ref Z kNN: ${fmtNb(nb.ref_neighbors)}`;
          })
          .catch(() => {});
      });

      pairs.forEach(({ layerName }, idx) => {
        if (!summary.attention_layers?.[layerName]) return;
        fetchAttentionFor(
          row,
          layerName,
          `ex-attn-overlay-${idx}`,
          `ex-attn-status-${idx}`,
          seq,
          myAttn
        );
      });
    }
  }

  function inspectSample(sampleIdx) {
    ex.selectedSample = sampleIdx;
    if (compareLayers) {
      inspectSampleCompare(sampleIdx);
      return;
    }
    const panel = root.querySelector("#ex-sample-panel");
    if (!panel || sampleIdx === null || sampleIdx === undefined) return;

    const seq = ++inspectSeq;
    const myAttn = ++attnSeq;
    const layerName = layers[ex.layerIdx] || summary.ref_layer;
    const normVal = proj.projections?.[layerName]?.norms?.[sampleIdx];
    const hidVal = summary.per_sample_hidden_error?.[layerName]?.[sampleIdx];
    const meta = state.runInfo?.metadata || {};
    const metaRows = Object.entries(meta)
      .slice(0, 8)
      .map(([k, arr]) => {
        const v = arr?.[sampleIdx];
        const txt = Array.isArray(v) ? `[${v.map((x) => fmt(x, 2)).join(", ")}]` : typeof v === "number" ? fmt(v, 3) : String(v ?? "—");
        return `<tr><td class="mono muted">${esc(k)}</td><td class="mono">${esc(txt)}</td></tr>`;
      })
      .join("");

    const hasAttn = Boolean(summary.attention_layers?.[layerName]) && !state.staticMode;
    const attnBlock = hasAttn
      ? `<div style="display:flex;flex-direction:column;gap:4px;">
          <div class="field-label">ViT CLS Attention</div>
          <div id="ex-attn-status" class="muted mono" style="font-size:11px;">Loading attention…</div>
          <canvas id="ex-attn-overlay" style="width:100%;height:190px;display:block;border-radius:8px;"></canvas>
        </div>`
      : `<div class="muted mono" style="font-size:11px;">No CLS attention captured for ${esc(layerName)}${state.staticMode ? " (live server required)" : ""}.</div>`;

    panel.innerHTML = `
      <div style="display:flex;flex-direction:column;gap:10px;">
        <div style="display:flex;align-items:center;gap:10px;">
          ${state.runInfo?.has_images ? `<img src="${thumbUrl(sampleIdx, state.activeRunId)}" style="width:64px;height:64px;border-radius:7px;border:1px solid var(--border-strong);object-fit:cover;">` : ""}
          <div>
            <div class="mono" style="font-weight:700;color:var(--text);">Sample #${sampleIdx}</div>
            <div class="mono muted" style="font-size:11px;">${esc(layerName)} · ||z|| = ${fmt(normVal, 2)} · Hidden Error = ${fmt(hidVal, 3)}</div>
          </div>
        </div>
        ${attnBlock}
        <div style="display:flex;flex-direction:column;gap:4px;">
          <div class="field-label">Sample Depth Profile — Hidden Error &amp; kNN Distortion</div>
          <canvas id="ex-depth-chart" style="width:100%;height:125px;display:block;border-radius:8px;"></canvas>
        </div>
        <table class="data-table"><tbody>${metaRows}</tbody></table>
        ${state.staticMode ? "" : `<div id="ex-knn-slot" class="muted mono" style="font-size:11px;">Loading neighbors…</div>`}
      </div>
    `;

    explorerViewer?.setCurrent?.(sampleIdx);

    const depthCanvas = panel.querySelector("#ex-depth-chart");
    if (depthCanvas && layers.length) {
      const pal = getPalette();
      drawLineChart(depthCanvas, {
        xLabels: layers.map((l) => shortLayerName(l, layers)),
        series: [
          {
            name: "Hidden Error (Z→L)",
            color: pal.imag,
            values: layers.map((l) => summary.per_sample_hidden_error?.[l]?.[sampleIdx]),
          },
          {
            name: "kNN Distortion",
            color: pal.mode0,
            values: layers.map((l) => summary.per_sample_distortion?.[l]?.[sampleIdx]),
          },
        ],
        activeIdx: layers.indexOf(layerName),
        onClick: (idx) => setLayerIndex(idx),
      });
    }

    if (!state.staticMode) {
      postJSON("/api/neighbors", {
        run_id: state.activeRunId,
        step: state.step,
        layer: layerName,
        row: sampleIdx,
        k: 5,
      })
        .then((nb) => {
          if (seq !== inspectSeq) return;
          const slot = root.querySelector("#ex-knn-slot");
          if (!slot) return;
          const fmtNb = (arr) =>
            (arr || [])
              .map((n) => `#${n.index ?? n.idx ?? n}`)
              .join(", ") || "—";
          slot.innerHTML = `Layer kNN: ${fmtNb(nb.layer_neighbors)}<br>Ref Z kNN: ${fmtNb(nb.ref_neighbors)}`;
        })
        .catch(() => {});
    }

    if (hasAttn) {
      const statusEl = panel.querySelector("#ex-attn-status");
      postJSON("/api/attention", {
        run_id: state.activeRunId,
        step: state.step,
        layer: layerName,
        row: sampleIdx,
      })
        .then(async (payload) => {
          if (myAttn !== attnSeq || seq !== inspectSeq) return;
          const maps = payload?.maps || payload?.heads || [];
          if (!maps.length) {
            if (statusEl) statusEl.textContent = "No attention maps returned for this sample.";
            return;
          }
          const grid = payload?.grid || payload?.layout?.grid || [4, 4];
          const img = state.runInfo?.has_images
            ? await loadImage(thumbUrl(sampleIdx, state.activeRunId))
            : null;
          if (myAttn !== attnSeq || seq !== inspectSeq) return;
          const liveCanvas = root.querySelector("#ex-attn-overlay");
          if (!liveCanvas) return;
          drawAttentionOverlay(liveCanvas, {
            image: img,
            maps,
            grid,
            head: null,
            alpha: 0.62,
          });
          if (statusEl) {
            statusEl.textContent = `${layerName} · ${maps.length} head${maps.length === 1 ? "" : "s"} · mean`;
          }
        })
        .catch((err) => {
          if (myAttn !== attnSeq || seq !== inspectSeq) return;
          if (statusEl) statusEl.textContent = `Attention unavailable: ${err.message}`;
        });
    }
  }

  function updateEpisodeOverlay() {
    if (!epKey || !explorerViewer) return;
    const frames = epFrames();
    const lName = layers[ex.layerIdx] || summary.ref_layer;
    const coords = proj.projections?.[lName]?.coords || [];
    const trajCoords = frames.map((r) => coords[r]).filter(Boolean);
    explorerViewer.setTrajectories?.([{ coords: trajCoords, exact: true }]);
    if (ex.playingTraj && frames.length) {
      explorerViewer.setPath?.({
        rows: frames.slice(0, Math.max(1, ex.trajIdx + 1)),
        trail: frames.length,
        dimOthers: true,
      });
    }
  }

  function updateLayerView() {
    const lName = layers[ex.layerIdx] || summary.ref_layer;
    const pLayer = proj.projections?.[lName];
    const lbl = root.querySelector("#ex-layer-lbl");
    const title = root.querySelector("#ex-stage-title");
    if (lbl) {
      lbl.textContent = shortLayerName(lName, layers);
      lbl.title = lName;
    }
    if (title) {
      title.innerHTML = `${esc(lName)} ${roleByLayer[lName] ? `<span class="role-tag">${esc(roleByLayer[lName])}</span>` : ""}`;
    }
    root.querySelectorAll("#ex-layer-rail .layer-chip").forEach((chip) => {
      chip.classList.toggle("active", Number(chip.dataset.exLayerIdx) === ex.layerIdx);
    });
    const slider = root.querySelector("#ex-layer-slider");
    if (slider && Number(slider.value) !== ex.layerIdx) slider.value = String(ex.layerIdx);
    if (pLayer) {
      if (explorerViewer?.setData) {
        const cs = getColorSpec(lName);
        const rows = Array.from({ length: pLayer.coords.length }, (_, i) => i);
        explorerViewer.setData({
          rows,
          coords: pLayer.coords,
          dims: ex.dims,
          colors: buildColors(cs.values, cs.categorical),
        });
      } else {
        drawFallback(lName);
      }
    }
    updateEpisodeOverlay();
    if (ex.selectedSample !== null && ex.selectedSample !== undefined) {
      inspectSample(ex.selectedSample);
    }
  }

  function setLayerIndex(idx) {
    const next = Math.max(0, Math.min(layers.length - 1, Number(idx) || 0));
    if (next === ex.layerIdx) return;
    ex.layerIdx = next;
    updateLayerView();
  }

  function refreshTrajButton() {
    const btn = root.querySelector("#btn-ex-traj");
    if (!btn) return;
    btn.disabled = epFrames().length < 2;
    btn.textContent = ex.playingTraj ? "⏸ Pause" : "▶ Trajectory";
  }

  function stopTraj() {
    stopTrajTimer();
    refreshTrajButton();
  }

  function startTraj() {
    const frames = epFrames();
    if (frames.length < 2) return;
    ex.playingTraj = true;
    refreshTrajButton();
    if (trajTimer) clearInterval(trajTimer);
    trajTimer = setInterval(() => {
      if (!root.querySelector("#ex-ep-select") || !root.isConnected) {
        stopTraj();
        return;
      }
      const fr = epFrames();
      if (!fr.length) {
        stopTraj();
        return;
      }
      ex.trajIdx = (Math.max(0, ex.trajIdx) + 1) % fr.length;
      const row = fr[ex.trajIdx];
      ex.selectedSample = row;
      explorerViewer?.setCurrent?.(row);
      explorerViewer?.setPath?.({
        rows: fr.slice(0, ex.trajIdx + 1),
        trail: fr.length,
        dimOthers: true,
      });
      inspectSample(row);
    }, 450);
  }

  const dualPayload = () => {
    const cs = getColorSpec(layerB);
    return {
      leftTitle: `${shortLayerName(layerA, layers)}${roleByLayer[layerA] ? ` · ${roleByLayer[layerA]}` : ""}`,
      rightTitle: `${shortLayerName(layerB, layers)}${roleByLayer[layerB] ? ` · ${roleByLayer[layerB]}` : ""}`,
      leftCoords: compareInfo?.leftCoords || [],
      rightCoords: compareInfo?.rightCoords || [],
      colors: buildColors(cs.values, cs.categorical),
      dims: ex.dims,
      displacements: compareInfo?.displacements || [],
      metrics: compareInfo?.metrics || {},
      topMovers: compareInfo?.topMovers || [],
      selectedRow: ex.selectedSample ?? null,
      episodeRows: compareInfo?.episodeRows || [],
    };
  };

  if (compareLayers) {
    const dualHost = root.querySelector("#ex-dual-host");
    if (dualHost) {
      try {
        dualStage = createDualManifoldStage(dualHost, {
          onSelectSample: (row) => {
            const idx = Number(row);
            if (!Number.isFinite(idx) || idx < 0) return;
            inspectSample(idx);
          },
        });
        dualStage.setData(dualPayload());
        if (ex.selectedSample !== null && ex.selectedSample !== undefined) {
          dualStage.setSelection?.(Number(ex.selectedSample));
        }
      } catch (err) {
        dualStage = null;
        dualHost.innerHTML = `<div class="empty-state">Dual manifold stage unavailable: ${esc(err?.message || err)}</div>`;
      }
    }
  } else {
    // Mount Three.js viewer cleanly via createViewer
    try {
      explorerViewer = createViewer(canvas, {
        onPointClick: (rowIdx) => inspectSample(rowIdx),
      });
    } catch (err) {
      explorerViewer = null;
    }
  }

  // Interactive listeners
  root.querySelectorAll("[data-ex-compare]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const want = btn.dataset.exCompare === "1";
      if (want === Boolean(ex.compareLayers)) return;
      ex.compareLayers = want;
      if (!want && ex.colorBy === "shift") ex.colorBy = "hidden";
      renderExplorerView(root);
    });
  });
  root.querySelector("#ex-layer-a")?.addEventListener("change", (ev) => {
    ex.layerAIdx = Number(ev.target.value);
    renderExplorerView(root);
  });
  root.querySelector("#ex-layer-b")?.addEventListener("change", (ev) => {
    ex.layerBIdx = Number(ev.target.value);
    renderExplorerView(root);
  });
  root.querySelectorAll("#ex-layer-rail .layer-chip").forEach((chip) => {
    chip.addEventListener("click", () => setLayerIndex(Number(chip.dataset.exLayerIdx)));
  });
  root.querySelector("#ex-layer-slider")?.addEventListener("input", (ev) => {
    ex.layerIdx = Number(ev.target.value);
    updateLayerView();
  });
  root.querySelector("#ex-color-by")?.addEventListener("change", (ev) => {
    ex.colorBy = ev.target.value;
    if (compareLayers) {
      try {
        dualStage?.setData?.(dualPayload());
        if (ex.selectedSample !== null && ex.selectedSample !== undefined) {
          dualStage?.setSelection?.(Number(ex.selectedSample));
        }
      } catch {}
    } else {
      updateLayerView();
    }
  });
  root.querySelector("#ex-ep-select")?.addEventListener("change", (ev) => {
    stopTraj();
    ex.trajEp = ev.target.value;
    ex.trajIdx = 0;
    const frames = epFrames();
    if (compareLayers) dualStage?.setEpisodeRows?.(frames);
    if (frames.length) {
      const row = frames[0];
      ex.selectedSample = row;
      explorerViewer?.setCurrent?.(row);
      explorerViewer?.setPath?.({ rows: frames.slice(0, 1), trail: frames.length, dimOthers: true });
      inspectSample(row);
    }
    updateEpisodeOverlay();
    refreshTrajButton();
  });
  root.querySelector("#btn-ex-traj")?.addEventListener("click", () => {
    if (ex.playingTraj) stopTraj();
    else startTraj();
  });

  // [ / ] keyboard stepping through layers
  const keyCtrl = new AbortController();
  keyAbort = keyCtrl;
  document.addEventListener(
    "keydown",
    (ev) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (ev.key !== "[" && ev.key !== "]") return;
      if (!root.querySelector("#ex-layer-rail")) {
        keyCtrl.abort();
        if (keyAbort === keyCtrl) keyAbort = null;
        return;
      }
      if (!layers.length) return;
      ev.preventDefault();
      setLayerIndex(ex.layerIdx + (ev.key === "]" ? 1 : -1));
    },
    { signal: keyCtrl.signal }
  );

  root.querySelectorAll("[data-ex-method]").forEach((btn) => {
    btn.addEventListener("click", () => {
      ex.method = btn.dataset.exMethod;
      renderExplorerView(root);
    });
  });
  root.querySelectorAll("[data-ex-dims]").forEach((btn) => {
    btn.addEventListener("click", () => {
      ex.dims = Number(btn.dataset.exDims);
      renderExplorerView(root);
    });
  });
  root.querySelector("#btn-ex-png")?.addEventListener("click", () => {
    downloadCanvasPNG(canvas, `latentlab_explorer_${layers[ex.layerIdx] || "layer"}.png`);
  });

  if (compareLayers) {
    if (ex.selectedSample !== null && ex.selectedSample !== undefined) {
      inspectSample(ex.selectedSample);
    }
  } else {
    refreshTrajButton();
    updateLayerView();
  }

  await mountPredictor(root, ex);
}
