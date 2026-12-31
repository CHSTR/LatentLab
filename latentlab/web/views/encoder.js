/**
 * View 2: Encoder Observatory
 * Unifies Depth Diagnostics (with semantic role tags like pre_proj/post_proj and Advanced Presets),
 * Architecture & Gradient Flow DAG, Attention Workspace (with monotonic seq & no stale image commits),
 * and Training Step x Depth Evolution under one clean top-level tab.
 */
import { drawAttentionOverlay, drawHeadGrid } from "../attention.js";
import { buildHeatmapSVG, drawHeatmap } from "../charts/heatmap.js";
import { buildLineChartSVG, drawLineChart } from "../charts/line_chart.js";
import { getEvolution, getStepSummary, postJSON, thumbUrl } from "../core/api.js";
import { getPalette } from "../core/colors.js";
import { downloadCanvasPNG, downloadSVG } from "../core/export.js";
import { state, syncHash } from "../core/store.js";
import { renderFlowGraph } from "../flow.js";

function fmt(v, d = 2) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

let flowGraphInst = null;

function loadAttentionImage(url) {
  return new Promise((resolve) => {
    if (!url) return resolve(null);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

async function drawAttentionPayload(root, payload, seq) {
  const overlayCanvas = root.querySelector("#chart-attention-overlay");
  const gridCanvas = root.querySelector("#chart-attention-heads");
  const blockCanvas = root.querySelector("#chart-attention-blocks");
  const tableEl = root.querySelector("#attention-head-table");
  const tabsEl = root.querySelector("#attention-head-tabs");
  const emptyEl = root.querySelector("#attention-empty");

  if (!payload || !payload.heads?.length) {
    if (emptyEl) emptyEl.hidden = false;
    return;
  }
  if (emptyEl) emptyEl.hidden = true;

  const img = payload.has_image ? await loadAttentionImage(thumbUrl(payload.row, state.activeRunId)) : null;
  if (seq !== state.attention.seq) return; // stale response guard

  const nHeads = payload.heads.length;
  if (tabsEl) {
    tabsEl.innerHTML =
      `<button type="button" class="seg-mini-btn ${state.attention.head === "mean" ? "active" : ""}" data-ahead="mean">Mean</button>` +
      payload.heads
        .map(
          (_, hi) =>
            `<button type="button" class="seg-mini-btn ${state.attention.head === hi ? "active" : ""}" data-ahead="${hi}">H${hi}</button>`
        )
        .join("");
    tabsEl.querySelectorAll("[data-ahead]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.attention.head = btn.dataset.ahead === "mean" ? "mean" : Number(btn.dataset.ahead);
        drawAttentionPayload(root, payload, state.attention.seq);
      });
    });
  }

  const maps = payload.maps || payload.heads || [];
  if (overlayCanvas && maps.length) {
    drawAttentionOverlay(overlayCanvas, {
      image: img,
      maps,
      grid: payload.grid || [4, 4],
      head: state.attention.head === "mean" ? null : Number(state.attention.head),
      alpha: 0.62,
    });
  }
  if (gridCanvas && maps.length) {
    drawHeadGrid(gridCanvas, {
      maps,
      grid: payload.grid || [4, 4],
      selected: state.attention.head === "mean" ? null : Number(state.attention.head),
    });
  }
  if (blockCanvas && payload.block_summary?.length) {
    const pal = getPalette();
    drawLineChart(blockCanvas, {
      title: "Attention Entropy & Sink Mass Across Blocks",
      xLabels: payload.block_summary.map((b) => b.layer),
      series: [
        { name: "Entropy", color: pal.real, values: payload.block_summary.map((b) => b.entropy) },
        { name: "Prefix / Sink Mass", color: pal.alert, values: payload.block_summary.map((b) => b.prefix_mass) },
      ],
      yMin: 0,
      yMax: 1,
    });
  }
  if (tableEl && payload.head_stats?.length) {
    tableEl.innerHTML = payload.head_stats
      .map(
        (hs, i) => `
        <tr>
          <td class="mono">H${i}</td>
          <td class="num">${fmt(hs.entropy, 3)}</td>
          <td class="num">${fmt(hs.prefix_mass, 3)}</td>
          <td class="num">${fmt(hs.attended_distance, 2)}</td>
        </tr>`
      )
      .join("");
  }
}

export async function renderAttentionView(root, { forceFetch = false } = {}) {
  state.attention.seq += 1;
  const seq = state.attention.seq;
  const summary = state.stepSummary;
  const attnLayers = Object.keys(summary?.attention_layers || {});
  const emptyEl = root.querySelector("#attention-empty");
  const layerSel = root.querySelector("#attention-layer");
  const rowInput = root.querySelector("#attention-row");

  if (!attnLayers.length || state.staticMode) {
    state.attention.seq += 1;
    if (emptyEl) {
      emptyEl.hidden = false;
      emptyEl.textContent = state.staticMode
        ? "Per-head interactive attention requires live `latentlab serve`."
        : "No attention maps captured for this run (enable `capture_attention=True` in LatentProbe).";
    }
    return;
  }

  if (!state.attention.layer || !attnLayers.includes(state.attention.layer)) {
    state.attention.layer = attnLayers[attnLayers.length - 1];
  }
  if (layerSel) {
    layerSel.innerHTML = attnLayers
      .map((l) => `<option value="${esc(l)}" ${l === state.attention.layer ? "selected" : ""}>${esc(l)}</option>`)
      .join("");
  }
  const maxRow = Math.max(0, (summary?.num_samples || 1) - 1);
  if (rowInput) {
    rowInput.max = String(maxRow);
    rowInput.value = String(Math.min(state.attention.row, maxRow));
  }

  if (!forceFetch && state.attention.payload && state.attention.payload.layer === state.attention.layer && state.attention.payload.row === state.attention.row) {
    await drawAttentionPayload(root, state.attention.payload, seq);
    return;
  }

  try {
    const payload = await postJSON("/api/attention", {
      run_id: state.activeRunId,
      step: state.step,
      layer: state.attention.layer,
      row: state.attention.row,
    });
    if (seq !== state.attention.seq) return;
    state.attention.payload = payload;
    await drawAttentionPayload(root, payload, seq);
  } catch (err) {
    if (seq !== state.attention.seq) return;
    if (emptyEl) {
      emptyEl.hidden = false;
      emptyEl.textContent = `Attention unavailable: ${err.message}`;
    }
  }
}

function buildLensSpec(summary, lens) {
  const pal = getPalette();
  const layers = summary.layers || [];
  const geom = summary.geometry || {};
  const dire = summary.directional_vs_ref || {};
  const grads = summary.gradients || {};
  const activeIdx = layers.indexOf(state.selectedLayer);

  if (lens === "hidden") {
    return {
      title: "Asymmetric Information Loss (Z ↔ L)",
      subtitle: "Variance in each internal layer invisible from the final projection (Z)",
      xLabels: layers,
      xTitle: "Encoder depth / tap",
      yTitle: "Fraction / R²",
      yMin: 0,
      yMax: 1.05,
      activeIdx,
      series: [
        { name: "Hidden in L from Z (1 − R²)", color: pal.alert, values: layers.map((l) => dire[l]?.hidden_variance_fraction ?? null) },
        { name: "Predictability R²(L → Z)", color: pal.real, values: layers.map((l) => dire[l]?.r2_layer_to_ref ?? dire[l]?.r2_a_to_b ?? null) },
        { name: "Unbiased CKA to Z", color: pal.ok, dashed: true, values: summary.cka_to_ref || [] },
      ],
    };
  }

  if (lens === "geometry") {
    return {
      title: "Representation Geometry by Depth",
      subtitle: "Normalized effective rank, centered anisotropy (cone effect), and off-diagonal redundancy",
      xLabels: layers,
      xTitle: "Encoder depth / tap",
      yTitle: "Normalized scale [0, 1]",
      yMin: 0,
      yMax: 1.05,
      activeIdx,
      series: [
        { name: "Eff. Rank Ratio", color: pal.real, values: layers.map((l) => geom[l]?.effective_rank_ratio ?? null) },
        { name: "Raw Anisotropy (Cone)", color: pal.warn, values: layers.map((l) => geom[l]?.anisotropy_raw ?? geom[l]?.anisotropy_centered ?? null) },
        { name: "Off-diag Corr RMS", color: pal.mode0, dashed: true, values: layers.map((l) => geom[l]?.offdiag_corr_rms ?? null) },
      ],
    };
  }

  if (lens === "gradients") {
    return {
      title: "Task vs Regularizer Gradient Conflict",
      subtitle: "Cosine alignment cos(∇L_task, ∇L_reg) across depth (negative = active gradient war)",
      xLabels: layers,
      xTitle: "Encoder depth / tap",
      yTitle: "Cosine similarity",
      yMin: -1.05,
      yMax: 1.05,
      activeIdx,
      hLines: [{ y: 0, color: pal.muted, label: "Orthogonal (0)" }],
      series: [
        { name: "cos(∇Task, ∇Reg)", color: pal.alert, values: layers.map((l) => grads[l]?.cosine ?? null) },
      ],
    };
  }

  if (lens === "probe" && state.probeData) {
    const p = state.probeData;
    return {
      title: `Depth Probe: ${p.target} (${p.task})`,
      subtitle: "Episode-grouped cross-validated linear Ridge vs kNN decodability with 95% bootstrap CIs",
      xLabels: p.layers || layers,
      xTitle: "Encoder depth / tap",
      yTitle: p.task === "classification" ? "Balanced Accuracy" : "R²",
      yMin: p.task === "classification" ? 0 : null,
      yMax: 1.05,
      activeIdx,
      hLines: p.chance != null ? [{ y: p.chance, color: pal.muted, label: `Chance (${fmt(p.chance, 2)})` }] : [],
      series: [
        {
          name: "Linear Ridge",
          color: pal.real,
          values: p.linear_scores || [],
          ciLow: p.linear_ci_low,
          ciHigh: p.linear_ci_high,
        },
        {
          name: "kNN",
          color: pal.imag,
          dashed: true,
          values: p.knn_scores || [],
          ciLow: p.knn_ci_low,
          ciHigh: p.knn_ci_high,
        },
      ],
    };
  }

  if (lens === "sigreg") {
    return {
      title: "SIGReg Characteristic-Function Discrepancy (R_N)",
      subtitle: "Gaussianity diagnostic compared against same-(N, D) isotropic Gaussian reference",
      xLabels: layers,
      xTitle: "Encoder depth / tap",
      yTitle: "R_N discrepancy",
      yMin: 0,
      activeIdx,
      series: [
        { name: "SIGReg R_N (raw)", color: pal.mode0, values: layers.map((l) => geom[l]?.sigreg_rn_raw ?? geom[l]?.sigreg_rn ?? null) },
        { name: "Centered R_N", color: pal.real, dashed: true, values: layers.map((l) => geom[l]?.sigreg_rn ?? null) },
      ],
    };
  }

  if (lens === "spectrum") {
    const sel = geom[state.selectedLayer] || geom[layers[layers.length - 1]] || {};
    const eig = sel.eigenspectrum || [];
    return {
      title: `Log-Log Eigenspectrum (${state.selectedLayer || summary.ref_layer})`,
      subtitle: `Power-law decay α-ReQ = ${fmt(sel.alpha_req, 2)} · Effective Rank = ${fmt(sel.effective_rank, 1)}`,
      xLabels: eig.map((_, i) => `λ${i + 1}`),
      xTitle: "Principal component index",
      yTitle: "log10(λ_i / λ_1)",
      series: [
        {
          name: state.selectedLayer || "Active layer",
          color: pal.real,
          hideDots: eig.length > 20,
          values: eig.map((v) => (v > 1e-12 ? Math.log10(v / Math.max(eig[0], 1e-12)) : null)),
        },
      ],
    };
  }

  if (lens === "robust" && state.robustData) {
    return {
      title: `Readout Noise Robustness (σ₅₀) — ${state.probeTarget || ""}`,
      subtitle: "Isotropic Gaussian noise std σ that degrades readout by 50% (low σ₅₀ = fragile encoding)",
      xLabels: state.robustData.layers || layers,
      xTitle: "Encoder depth / tap",
      yTitle: "σ₅₀ (higher is more robust)",
      yMin: 0,
      activeIdx,
      series: [{ name: "σ₅₀", color: pal.ok, values: state.robustData.sigma_50 || [] }],
    };
  }

  if (lens === "factors" && state.factorData) {
    return {
      title: `Factor Variance Decomposition: ${state.factorA} vs ${state.factorB}`,
      subtitle: "Chen (2026) h-fraction E[Var(Z | Bg A)] vs background-explained variance",
      xLabels: state.factorData.layers || layers,
      xTitle: "Encoder depth / tap",
      yTitle: "Variance fraction",
      yMin: 0,
      yMax: 1.05,
      activeIdx,
      series: [
        { name: `Bg (${state.factorA})`, color: pal.alert, values: state.factorData.bg_var_fraction || [] },
        { name: `Task (${state.factorB})`, color: pal.ok, values: state.factorData.task_var_fraction || [] },
      ],
    };
  }

  return buildLensSpec(summary, "hidden");
}

export async function renderEncoderView(root) {
  if (!state.runInfo?.runs?.length) {
    root.innerHTML = `<div class="container"><div class="empty-state">No Encoder RunStore loaded (this session is planning-only).</div></div>`;
    return;
  }

  if (!state.stepSummary || state.stepSummary.step !== state.step) {
    state.stepSummary = await getStepSummary(state.step, state.activeRunId);
  }
  const summary = state.stepSummary;
  const layers = summary.layers || [];
  if (!state.selectedLayer || !layers.includes(state.selectedLayer)) {
    state.selectedLayer = summary.ref_layer || layers[layers.length - 1];
  }
  const roles = { ...(state.runInfo?.roles || {}), ...(summary.roles || {}) };
  const roleByLayer = {};
  for (const [r, l] of Object.entries(roles)) {
    roleByLayer[l] = roleByLayer[l] ? `${roleByLayer[l]}, ${r}` : r;
  }

  const metaCols = (state.runInfo?.metadata_columns || []).filter(
    (c) => !["episode", "episode_id", "traj_id", "t", "step"].includes(c.toLowerCase())
  );
  if (!state.probeTarget && metaCols.length) state.probeTarget = metaCols[0];
  if (!state.factorA && metaCols.length) state.factorA = metaCols[0];
  if (!state.factorB && metaCols.length > 1) state.factorB = metaCols[1];

  const hasGrads = Object.keys(summary.gradients || {}).length > 0;
  const hasAttn = Object.keys(summary.attention_layers || {}).length > 0;
  const hasTrain = (state.runInfo?.steps || []).length > 1;

  const selGeom = (summary.geometry || {})[state.selectedLayer] || {};
  const selDir = (summary.directional_vs_ref || {})[state.selectedLayer] || {};
  const selNb = (summary.neighborhoods_vs_ref || {})[state.selectedLayer] || {};

  const railHtml = layers
    .map((l) => {
      const rtag = roleByLayer[l] ? `<span class="role-tag">${esc(roleByLayer[l])}</span>` : l === summary.ref_layer ? '<span class="role-tag">Z ref</span>' : "";
      return `<button type="button" class="layer-chip ${l === state.selectedLayer ? "active" : ""}" data-layer="${esc(l)}">${esc(l)} ${rtag}</button>`;
    })
    .join("");

  const sub = state.encoderSub || "depth";
  const isPreset = ["sigreg", "factors", "robust", "spectrum"].includes(state.encoderLens);

  root.innerHTML = `
    <div class="container">
      <!-- Inner Encoder sub-navigation -->
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
        <div class="seg-mini" role="tablist" aria-label="Encoder sub-views">
          <button type="button" class="seg-mini-btn ${sub === "depth" ? "active" : ""}" data-enc-sub="depth">Depth &amp; Probes</button>
          <button type="button" class="seg-mini-btn ${sub === "flow" ? "active" : ""}" data-enc-sub="flow">Flow DAG</button>
          <button type="button" id="tab-attention" class="seg-mini-btn ${sub === "attention" ? "active" : ""}" data-enc-sub="attention">Attention ${hasAttn ? "" : '<span class="muted">(none)</span>'}</button>
          <button type="button" class="seg-mini-btn ${sub === "training" ? "active" : ""}" data-enc-sub="training">Training ${hasTrain ? "" : '<span class="muted">(1 step)</span>'}</button>
        </div>
        <div class="muted mono" style="font-size:11.5px;">
          ${layers.length} taps · N=${summary.num_samples} · ref=${esc(summary.ref_layer)}
        </div>
      </div>

      <!-- SUB-VIEW A: DEPTH & PROBES -->
      <div id="enc-sub-depth" ${sub !== "depth" ? "hidden" : ""} style="display:flex;flex-direction:column;gap:14px;">
        <div class="layer-rail" id="enc-layer-rail">${railHtml}</div>

        <section class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-head">
              <span class="kpi-label">Hidden from Z</span>
              <span class="help-tip" data-tip="1 − R²(Z → L): fraction of this layer's variance that cannot be linearly reconstructed from final projection Z.">?</span>
            </div>
            <div class="kpi-val">${selDir.hidden_variance_fraction != null ? (selDir.hidden_variance_fraction * 100).toFixed(1) + "%" : "—"}</div>
            <div class="kpi-sub">R²(L→Z) = ${fmt(selDir.r2_layer_to_ref ?? selDir.r2_a_to_b, 2)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-head">
              <span class="kpi-label">Effective Rank</span>
              <span class="help-tip" data-tip="Entropy-based spectral rank of centered activations. Higher ratio means fuller use of embedding dimensions.">?</span>
            </div>
            <div class="kpi-val">${fmt(selGeom.effective_rank, 1)}</div>
            <div class="kpi-sub">${selGeom.effective_rank_ratio != null ? (selGeom.effective_rank_ratio * 100).toFixed(0) + "% of max · TwoNN " + fmt(selGeom.intrinsic_dim_twonn, 1) : "—"}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-head">
              <span class="kpi-label">Anisotropy (Cone)</span>
              <span class="help-tip" data-tip="Mean pairwise cosine similarity (raw cone effect / centered). Values near 1 indicate narrow-cone collapse.">?</span>
            </div>
            <div class="kpi-val">${fmt(selGeom.anisotropy_raw ?? selGeom.anisotropy_centered, 2)}</div>
            <div class="kpi-sub">Centered ${fmt(selGeom.anisotropy_centered, 2)} · Off-diag ${fmt(selGeom.offdiag_corr_rms, 2)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-head">
              <span class="kpi-label">kNN Preservation</span>
              <span class="help-tip" data-tip="Overlap of k-nearest centered cosine neighbors between this layer and final projection Z.">?</span>
            </div>
            <div class="kpi-val">${selNb.knn_overlap != null ? (selNb.knn_overlap * 100).toFixed(0) + "%" : "—"}</div>
            <div class="kpi-sub">Trust ${fmt(selNb.trustworthiness, 2)} · Cont ${fmt(selNb.continuity, 2)}</div>
          </div>
        </section>

        <section class="grid-2-weighted">
          <article class="card">
            <div class="card-header">
              <div class="card-title-group">
                <h2 class="card-title" id="enc-lens-title">Asymmetric Information Loss (Z ↔ L)</h2>
                <p class="card-sub" id="enc-lens-sub">Variance in each internal layer invisible from the final projection (Z)</p>
              </div>
              <div class="card-controls">
                <div class="seg-mini" role="tablist">
                  <button type="button" class="seg-mini-btn ${state.encoderLens === "hidden" ? "active" : ""}" data-lens="hidden">Hidden</button>
                  <button type="button" class="seg-mini-btn ${state.encoderLens === "probe" ? "active" : ""}" data-lens="probe" ${!metaCols.length || state.staticMode ? "disabled" : ""}>Probes</button>
                  <button type="button" class="seg-mini-btn ${state.encoderLens === "geometry" ? "active" : ""}" data-lens="geometry">Geometry</button>
                  ${hasGrads ? `<button type="button" class="seg-mini-btn ${state.encoderLens === "gradients" ? "active" : ""}" data-lens="gradients">Gradients</button>` : ""}
                </div>
                <select id="enc-preset-sel" class="select-compact" aria-label="Advanced paper lenses">
                  <option value="" ${!isPreset ? "selected" : ""}>Advanced lenses…</option>
                  <option value="spectrum" ${state.encoderLens === "spectrum" ? "selected" : ""}>Log-Log Spectrum</option>
                  <option value="sigreg" ${state.encoderLens === "sigreg" ? "selected" : ""}>SIGReg CF (R_N)</option>
                  ${metaCols.length && !state.staticMode ? `<option value="robust" ${state.encoderLens === "robust" ? "selected" : ""}>Readout Noise σ₅₀</option>` : ""}
                  ${metaCols.length >= 2 && !state.staticMode ? `<option value="factors" ${state.encoderLens === "factors" ? "selected" : ""}>Chen 2026 Factors</option>` : ""}
                </select>
                ${
                  (state.encoderLens === "probe" || state.encoderLens === "robust") && metaCols.length
                    ? `<select id="enc-probe-target" class="select-compact">${metaCols.map((c) => `<option value="${esc(c)}" ${c === state.probeTarget ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`
                    : ""
                }
                <button type="button" class="btn btn-ghost" id="btn-enc-lens-svg" title="Export vector SVG">⤓ SVG</button>
                <button type="button" class="btn btn-ghost" id="btn-enc-lens-png" title="Export PNG">⤓ PNG</button>
              </div>
            </div>
            <div class="chart-legend" id="enc-lens-legend"></div>
            <div class="canvas-stage tall">
              <canvas id="chart-enc-lens"></canvas>
            </div>
          </article>

          <article class="card">
            <div class="card-header">
              <div class="card-title-group">
                <h2 class="card-title">Unbiased Linear CKA <span class="help-tip" data-tip="Song et al. unbiased HSIC estimator, invariant to orthogonal rotations and immune to small-N large-D inflation. Click any cell to compare layers.">?</span></h2>
                <p class="card-sub">Click any cell to inspect directional retention between two taps</p>
              </div>
              <div class="card-controls">
                <button type="button" class="btn btn-ghost" id="btn-enc-cka-svg">⤓ SVG</button>
              </div>
            </div>
            <div class="canvas-stage tall">
              <canvas id="chart-enc-cka"></canvas>
            </div>
            <div id="enc-cka-pair-info" class="muted mono" style="font-size:11.5px;">Click a cell to inspect directional R² &amp; kNN overlap.</div>
          </article>
        </section>

        <details class="card accordion">
          <summary>
            <span class="card-title">Block &amp; Token Health — <span class="mono muted">${esc(state.selectedLayer)}</span></span>
            <span class="chev">▾</span>
          </summary>
          <div class="data-table-wrap" style="margin-top:8px;">
            <table class="data-table">
              <tbody>
                ${Object.entries((summary.hook_stats || {})[state.selectedLayer] || {})
                  .map(([k, v]) => `<tr><td class="mono muted">${esc(k)}</td><td class="mono">${esc(typeof v === "number" ? fmt(v, 4) : JSON.stringify(v))}</td></tr>`)
                  .join("") || '<tr><td class="muted">No hook telemetry recorded for this tap.</td></tr>'}
              </tbody>
            </table>
          </div>
        </details>
      </div>

      <!-- SUB-VIEW B: FLOW DAG -->
      <div id="enc-sub-flow" ${sub !== "flow" ? "hidden" : ""}>
        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">Architecture &amp; Gradient Flow DAG</h2>
              <p class="card-sub">Auto-discovered PyTorch compute graph overlaid with gradient conflict, rank, or hidden variance</p>
            </div>
            <div class="card-controls">
              <div class="seg-mini">
                <button type="button" class="seg-mini-btn ${state.flowLens === "gradients" ? "active" : ""}" data-flens="gradients">Gradients</button>
                <button type="button" class="seg-mini-btn ${state.flowLens === "geometry" ? "active" : ""}" data-flens="geometry">Geometry</button>
                <button type="button" class="seg-mini-btn ${state.flowLens === "information" ? "active" : ""}" data-flens="information">Information</button>
              </div>
            </div>
          </div>
          <div class="canvas-stage" style="height:auto;min-height:220px;padding:18px;overflow:auto;display:flex;align-items:center;justify-content:center;">
            <svg id="chart-enc-flow" style="max-width:100%;height:auto;"></svg>
          </div>
        </article>
      </div>

      <!-- SUB-VIEW C: ATTENTION WORKSPACE (exact DOM contract preserved) -->
      <div id="view-attention" ${sub !== "attention" ? "hidden" : ""}>
        <div class="attention-layout">
          <article class="card attention-stage">
            <div class="card-header">
              <div class="card-title-group">
                <h2 class="card-title">Per-Head CLS Attention Overlay</h2>
                <p class="card-sub">Inspect spatial focus, prefix/sink mass, and head specialization</p>
              </div>
              <div class="card-controls">
                <select id="attention-layer" class="select-compact" aria-label="Attention block"></select>
                <button type="button" id="btn-attn-prev" class="btn">←</button>
                <input id="attention-row" type="number" min="0" value="0" class="select-compact mono" style="width:68px;" aria-label="Sample index">
                <button type="button" id="btn-attn-next" class="btn">→</button>
              </div>
            </div>
            <div id="attention-empty" class="empty-state" hidden></div>
            <div id="attention-head-tabs" class="attention-head-tabs"></div>
            <div class="canvas-stage tall">
              <canvas id="chart-attention-overlay"></canvas>
            </div>
            <div class="canvas-stage">
              <canvas id="chart-attention-heads"></canvas>
            </div>
          </article>

          <div style="display:flex;flex-direction:column;gap:14px;">
            <article class="card">
              <div class="card-header">
                <h2 class="card-title">Attention Health Across Blocks</h2>
              </div>
              <div class="canvas-stage">
                <canvas id="chart-attention-blocks"></canvas>
              </div>
            </article>
            <article class="card">
              <div class="card-header">
                <h2 class="card-title">Head Statistics</h2>
              </div>
              <div class="data-table-wrap">
                <table class="data-table">
                  <thead><tr><th>Head</th><th class="num">Entropy</th><th class="num">Prefix Mass</th><th class="num">Distance</th></tr></thead>
                  <tbody id="attention-head-table"></tbody>
                </table>
              </div>
            </article>
          </div>
        </div>
      </div>

      <!-- SUB-VIEW D: TRAINING EVOLUTION -->
      <div id="enc-sub-training" ${sub !== "training" ? "hidden" : ""} style="display:flex;flex-direction:column;gap:14px;">
        <section class="grid-2">
          <article class="card">
            <div class="card-header">
              <div class="card-title-group">
                <h2 class="card-title">Step × Depth Evolution</h2>
                <p class="card-sub">Track effective rank or hidden variance across training checkpoints</p>
              </div>
              <div class="card-controls">
                <select id="train-metric-sel" class="select-compact">
                  <option value="effective_rank">Effective Rank</option>
                  <option value="effective_rank_ratio">Rank Ratio</option>
                  <option value="hidden_variance_fraction">Hidden Variance (Z→L)</option>
                  <option value="anisotropy">Anisotropy</option>
                </select>
              </div>
            </div>
            <div class="canvas-stage tall">
              <canvas id="chart-train-heatmap"></canvas>
            </div>
          </article>
          <article class="card">
            <div class="card-header">
              <div class="card-title-group">
                <h2 class="card-title">Logged Training Scalars</h2>
                <p class="card-sub">Loss and auxiliary scalars recorded alongside representation snapshots</p>
              </div>
            </div>
            <div class="canvas-stage tall">
              <canvas id="chart-train-scalars"></canvas>
            </div>
          </article>
        </section>
      </div>
    </div>
  `;

  // Sub-tab switching
  root.querySelectorAll("[data-enc-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.encoderSub = btn.dataset.encSub;
      syncHash();
      renderEncoderView(root);
    });
  });

  // Render active sub-view
  if (sub === "depth") {
    // Layer rail click
    root.querySelectorAll("[data-layer]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedLayer = btn.dataset.layer;
        renderEncoderView(root);
      });
    });

    const loadLensDataAndDraw = async () => {
      if (state.encoderLens === "probe" && state.probeTarget && !state.staticMode) {
        try {
          state.probeData = await postJSON("/api/probe", {
            run_id: state.activeRunId,
            step: state.step,
            target: state.probeTarget,
          });
        } catch {}
      } else if (state.encoderLens === "robust" && state.probeTarget && !state.staticMode) {
        try {
          state.robustData = await postJSON("/api/robustness", {
            run_id: state.activeRunId,
            step: state.step,
            target: state.probeTarget,
          });
        } catch {}
      } else if (state.encoderLens === "factors" && state.factorA && state.factorB && !state.staticMode) {
        try {
          state.factorData = await postJSON("/api/factors", {
            run_id: state.activeRunId,
            step: state.step,
            factor_a: state.factorA,
            factor_b: state.factorB,
          });
        } catch {}
      }

      const spec = buildLensSpec(summary, state.encoderLens);
      spec.onClick = (idx) => {
        if (layers[idx]) {
          state.selectedLayer = layers[idx];
          renderEncoderView(root);
        }
      };
      const titleEl = root.querySelector("#enc-lens-title");
      const subEl = root.querySelector("#enc-lens-sub");
      const legEl = root.querySelector("#enc-lens-legend");
      if (titleEl) titleEl.textContent = spec.title;
      if (subEl) subEl.textContent = spec.subtitle || "";
      if (legEl) {
        legEl.innerHTML = (spec.series || [])
          .map(
            (s) =>
              `<span class="leg-item"><span class="leg-swatch ${s.dashed ? "dashed" : ""}" style="background:${s.color};color:${s.color};"></span>${esc(s.name)}</span>`
          )
          .join("");
      }
      const canvas = root.querySelector("#chart-enc-lens");
      drawLineChart(canvas, spec);

      root.querySelector("#btn-enc-lens-svg")?.addEventListener("click", () => {
        downloadSVG(buildLineChartSVG(spec), `latentlab_encoder_${state.encoderLens}.svg`);
      });
      root.querySelector("#btn-enc-lens-png")?.addEventListener("click", () => {
        downloadCanvasPNG(canvas, `latentlab_encoder_${state.encoderLens}.png`);
      });
    };

    root.querySelectorAll("[data-lens]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.encoderLens = btn.dataset.lens;
        renderEncoderView(root);
      });
    });
    root.querySelector("#enc-preset-sel")?.addEventListener("change", (ev) => {
      if (ev.target.value) {
        state.encoderLens = ev.target.value;
        renderEncoderView(root);
      }
    });
    root.querySelector("#enc-probe-target")?.addEventListener("change", (ev) => {
      state.probeTarget = ev.target.value;
      renderEncoderView(root);
    });

    await loadLensDataAndDraw();

    // CKA Matrix
    const ckaSpec = {
      title: "Unbiased Linear CKA",
      matrix: summary.cka_matrix || [],
      rowLabels: layers,
      colLabels: layers,
      min: 0,
      max: 1,
      cmap: "viridis",
      showValues: layers.length <= 8,
      onCellClick: async (_r, _c, lA, lB, val) => {
        const infoEl = root.querySelector("#enc-cka-pair-info");
        if (!lA || !lB || !infoEl) return;
        infoEl.textContent = `${lA} ↔ ${lB} · Unbiased CKA = ${fmt(val, 3)}`;
        if (!state.staticMode && lA !== lB) {
          try {
            const cmp = await postJSON("/api/compare", {
              run_id: state.activeRunId,
              step: state.step,
              a: lA,
              b: lB,
            });
            infoEl.textContent = `${lA} → ${lB} · CKA=${fmt(cmp.unbiased_cka, 3)} · Hidden(A|B)=${((cmp.directional?.hidden_in_a_from_b || 0) * 100).toFixed(1)}% · kNN=${((cmp.neighborhood?.knn_overlap || 0) * 100).toFixed(0)}%`;
          } catch {}
        }
      },
    };
    drawHeatmap(root.querySelector("#chart-enc-cka"), ckaSpec);
    root.querySelector("#btn-enc-cka-svg")?.addEventListener("click", () => {
      downloadSVG(buildHeatmapSVG(ckaSpec), "latentlab_cka_matrix.svg");
    });
  } else if (sub === "flow") {
    root.querySelectorAll("[data-flens]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.flowLens = btn.dataset.flens;
        renderEncoderView(root);
      });
    });
    const flowSvg = root.querySelector("#chart-enc-flow");
    if (flowSvg && summary.graph) {
      renderFlowGraph(flowSvg, {
        summary,
        lens: state.flowLens,
        activeLayer: state.selectedLayer,
        onSelectLayer: (l) => {
          state.selectedLayer = l;
          renderEncoderView(root);
        },
      });
    }
  } else if (sub === "attention") {
    root.querySelector("#attention-layer")?.addEventListener("change", (ev) => {
      state.attention.layer = ev.target.value;
      renderAttentionView(root, { forceFetch: true });
    });
    root.querySelector("#attention-row")?.addEventListener("change", (ev) => {
      state.attention.row = Math.max(0, Number(ev.target.value) || 0);
      renderAttentionView(root, { forceFetch: true });
    });
    root.querySelector("#btn-attn-prev")?.addEventListener("click", () => {
      state.attention.row = Math.max(0, state.attention.row - 1);
      renderAttentionView(root, { forceFetch: true });
    });
    root.querySelector("#btn-attn-next")?.addEventListener("click", () => {
      const maxR = Math.max(0, (summary?.num_samples || 1) - 1);
      state.attention.row = Math.min(maxR, state.attention.row + 1);
      renderAttentionView(root, { forceFetch: true });
    });
    await renderAttentionView(root);
  } else if (sub === "training") {
    const evo = await getEvolution(state.activeRunId).catch(() => null);
    state.evolution = evo;
    const drawTrain = () => {
      if (!evo || !evo.steps?.length) return;
      const metricSel = root.querySelector("#train-metric-sel")?.value || "effective_rank";
      const mat = evo.metrics?.[metricSel] || [];
      drawHeatmap(root.querySelector("#chart-train-heatmap"), {
        title: `Step × Depth: ${metricSel}`,
        matrix: mat,
        rowLabels: evo.steps.map((s) => `step ${s}`),
        colLabels: evo.layers || [],
        cmap: "viridis",
        showValues: evo.steps.length <= 8 && (evo.layers || []).length <= 8,
      });
      const pal = getPalette();
      const scalarKeys = Object.keys(evo.scalars || {});
      drawLineChart(root.querySelector("#chart-train-scalars"), {
        title: "Training Scalars",
        xLabels: evo.steps.map((s) => String(s)),
        xTitle: "Training step",
        series: scalarKeys.map((k, idx) => ({
          name: k,
          color: pal.runs[idx % pal.runs.length],
          values: evo.scalars[k],
        })),
        emptyText: "No scalars logged across steps",
      });
    };
    root.querySelector("#train-metric-sel")?.addEventListener("change", drawTrain);
    drawTrain();
  }
}
