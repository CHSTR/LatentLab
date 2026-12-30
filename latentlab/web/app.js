import {
  drawHeatmap,
  drawLogLogSpectrum,
  drawMultiLineChart,
  drawMultiLogLogSpectrum,
  drawTokenMap,
  fmt,
} from "./charts.js";
import { classifyGradientNode, renderFlowGraph, renderVectorDial } from "./flow.js";
import { createViewer } from "./viewer.js";
import { drawAttentionOverlay, drawHeadGrid } from "./attention.js";
import { createPlanningController } from "./planning.js";

const planningCtrl = createPlanningController();

const CAT_PALETTE = [
  "#60a5fa",
  "#f97316",
  "#34d399",
  "#f43f5e",
  "#a78bfa",
  "#facc15",
  "#2dd4bf",
  "#fb7185",
  "#38bdf8",
  "#c084fc",
];

// Distinct, colorblind-friendly palette for multi-run regularizer comparison
const RUN_COLORS = [
  "#94a3b8", // Run 0 (e.g. Baseline) — crisp slate dashed
  "#34d399", // Run 1 (e.g. SIGReg) — emerald
  "#60a5fa", // Run 2 (e.g. SVReg) — sky blue
  "#f97316", // Run 3 (e.g. VICReg) — amber orange
  "#a78bfa", // Run 4 — violet
  "#f43f5e", // Run 5 — rose
  "#2dd4bf", // Run 6 — teal
  "#facc15", // Run 7 — gold
];

const byId = (id) => document.getElementById(id);
const tooltipEl = byId("tooltip");

const state = {
  activeRunId: null,
  run: null,
  evolution: null,
  step: null,
  summary: null,
  activeLayer: null,
  mode: "hidden",
  lens: "hidden", // "hidden" | "probe" | "geometry" | "spectrum"
  findingsOpen: false,
  comparePair: { a: "", b: "" },
  probeTarget: "",
  probeResult: null,
  robustResult: null,
  factorA: "",
  factorB: "",
  factorResult: null,
  proj: { method: "pca", dims: 2, standardize: false, align: true },
  projData: null,
  colorBy: "hidden_error",
  selectedRow: null,
  traj: {
    active: false,
    key: null,        // run_id:n the index was built for
    groupCol: null,   // detected episode column (null -> one sequence in row order)
    timeCol: null,    // optional within-episode order column
    sequences: [],    // [{ id, label, rows: [ordered row ids] }]
    seqIdx: 0,
    pos: 0,           // index of the current frame inside the sequence
    trail: 20,        // 0 = whole visited path
    fps: 8,
    dimOthers: true,
    timer: null,
    inspectTimer: null,
  },
  playTimer: null,
  pollTimer: null,
  chartHandlers: new WeakMap(),
  projSeq: 0,
  probeSeq: 0,
  cmpSeq: 0,
  compare: {
    steps: {},       // { run_id: step }
    labels: {},      // { run_id: display_label }
    hidden: new Set(),
    pairA: null,
    pairB: null,
    data: null,
    lens: "rank",
    probeTarget: "",
    probeData: null,
    robustData: null,
    factorA: "",
    factorB: "",
    factorData: null,
    title: "",
    seq: 0,
  },
  flow: {
    lens: "gradients", // "gradients" | "geometry" | "information"
    split: false,
    runBId: null,
    summaryB: null,
    playTimer: null,
    seqB: 0,
  },
  attention: {
    layer: null,
    layerOptions: [],
    row: 0,
    head: null,
    data: null,
    seq: 0,
    image: null,
    imageKey: null,
    thumbCache: {},
    headHits: [],
  },
};

function fmtParams(n) {
  if (!n || !Number.isFinite(n)) return "";
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B params`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M params`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K params`;
  return `${n} params`;
}

function runQuery(path) {
  if (!state.activeRunId) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}run_id=${encodeURIComponent(state.activeRunId)}`;
}

function compareStorageKey() {
  const roots = (state.run?.runs || []).map((r) => r.root).join("|");
  return `latentlab_multi_cmp_${roots}`;
}

function saveComparePrefs() {
  try {
    localStorage.setItem(
      compareStorageKey(),
      JSON.stringify({
        title: state.compare.title,
        labels: state.compare.labels,
      })
    );
  } catch (ignored) {}
}

function loadComparePrefs(defaultTitle, runs) {
  let saved = null;
  try {
    const raw = localStorage.getItem(compareStorageKey());
    if (raw) saved = JSON.parse(raw);
  } catch (ignored) {}
  runs.forEach((r) => {
    if (!state.compare.labels[r.id]) {
      state.compare.labels[r.id] = saved?.labels?.[r.id] || r.label || r.name || r.id;
    }
  });
  if (!state.compare.title) {
    state.compare.title = saved?.title || defaultTitle || runs.map((r) => state.compare.labels[r.id]).join(" vs ");
  }
}

function runLabel(runId, fallback = "") {
  return state.compare.labels[runId] || fallback || runId;
}

function runColor(idx) {
  return RUN_COLORS[idx % RUN_COLORS.length];
}

let viewer = null;

async function api(path, { method = "GET", body = null } = {}) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.body = JSON.stringify(body);
    opts.headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, opts);
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(payload.error || `${res.status} ${res.statusText}`);
  return payload;
}

function showTooltip(evt, html) {
  if (!html) {
    tooltipEl.hidden = true;
    return;
  }
  tooltipEl.innerHTML = html;
  tooltipEl.hidden = false;
  const x = Math.min(window.innerWidth - 290, evt.clientX + 14);
  const y = Math.min(window.innerHeight - 120, evt.clientY + 14);
  tooltipEl.style.left = `${x}px`;
  tooltipEl.style.top = `${y}px`;
}

function bindCanvasInteraction(canvas, hitFn, onClick) {
  if (!state.chartHandlers.has(canvas)) {
    const handlers = { hitFn, onClick };
    state.chartHandlers.set(canvas, handlers);
    canvas.addEventListener("mousemove", (evt) => {
      const h = state.chartHandlers.get(canvas);
      const rect = canvas.getBoundingClientRect();
      const hit = h.hitFn ? h.hitFn(evt.clientX - rect.left, evt.clientY - rect.top) : null;
      canvas.style.cursor = hit ? "pointer" : "default";
      showTooltip(evt, hit?.html || "");
    });
    canvas.addEventListener("mouseleave", () => {
      tooltipEl.hidden = true;
    });
    canvas.addEventListener("click", (evt) => {
      const h = state.chartHandlers.get(canvas);
      if (!h.hitFn || !h.onClick) return;
      const rect = canvas.getBoundingClientRect();
      const hit = h.hitFn(evt.clientX - rect.left, evt.clientY - rect.top);
      if (hit) h.onClick(hit);
    });
  } else {
    const h = state.chartHandlers.get(canvas);
    h.hitFn = hitFn;
    h.onClick = onClick;
  }
}

function rampColor(t) {
  const v = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  const r = Math.round(48 + 202 * v);
  const g = Math.round(125 + 75 * Math.sin(v * Math.PI) - 45 * v);
  const b = Math.round(225 - 165 * v);
  return `rgb(${r},${g},${b})`;
}

/* ==================== OVERVIEW: DIAGNOSIS, RAIL, KPIS ==================== */

function renderDiagnosis() {
  const banner = byId("diagnosis-banner");
  const drawer = byId("findings-drawer");
  const toggleBtn = byId("btn-toggle-findings");
  const list = state.summary?.anomalies || [];

  if (!list.length) {
    banner.hidden = true;
    drawer.hidden = true;
    return;
  }
  const rank = { alert: 0, warn: 1, info: 2 };
  const sorted = [...list].sort((a, b) => (rank[a.severity] ?? 2) - (rank[b.severity] ?? 2));
  const top = sorted[0];

  banner.hidden = false;
  banner.className = `diagnosis-banner severity-${top.severity || "info"}`;
  byId("diagnosis-badge").textContent =
    top.severity === "alert" ? "Alert" : top.severity === "warn" ? "Notice" : "Info";
  const second = sorted[1] ? `  ·  ${sorted[1].title}` : "";
  byId("diagnosis-summary").textContent = `${top.title}${second}`;

  if (sorted.length > 1) {
    toggleBtn.hidden = false;
    toggleBtn.textContent = state.findingsOpen
      ? "Hide findings"
      : `All findings (${sorted.length})`;
  } else {
    toggleBtn.hidden = true;
    state.findingsOpen = false;
  }

  drawer.hidden = !state.findingsOpen;
  drawer.innerHTML = "";
  if (state.findingsOpen) {
    sorted.forEach((item) => {
      const card = document.createElement("div");
      card.className = `finding-item ${item.severity || "info"}`;
      card.innerHTML = `<div class="finding-title">${item.title}</div><div class="finding-detail">${item.detail || ""}</div>`;
      card.addEventListener("click", () => {
        const layer = item.layers?.[0];
        if (layer && state.summary?.layers?.includes(layer)) selectLayer(layer);
      });
      drawer.appendChild(card);
    });
  }
}

function renderLayerRail() {
  const rail = byId("layer-rail");
  const layers = state.summary?.layers || [];
  const ref = state.summary?.ref_layer;
  rail.innerHTML = "";
  layers.forEach((layer) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "layer-chip";
    if (layer === state.activeLayer) btn.classList.add("active");
    if (layer === ref) btn.classList.add("ref");
    btn.textContent = layer === ref ? `${layer} (Z)` : layer;
    btn.addEventListener("click", () => selectLayer(layer));
    rail.appendChild(btn);
  });
}

function renderKPIs() {
  const container = byId("layer-kpis");
  container.innerHTML = "";
  const s = state.summary;
  if (!s || !state.activeLayer) return;
  const g = s.geometry?.[state.activeLayer] || {};
  const d = s.directional_vs_ref?.[state.activeLayer] || {};
  const nb = s.neighborhoods_vs_ref?.[state.activeLayer] || {};
  const idx = s.layers.indexOf(state.activeLayer);
  const ckaRef = idx >= 0 ? s.cka_to_ref?.[idx] : null;

  const cards = [
    {
      label: `Hidden in ${state.activeLayer}`,
      value:
        d.hidden_variance_fraction != null
          ? `${(d.hidden_variance_fraction * 100).toFixed(1)}%`
          : "—",
      sub: `R²(L→Z) ${fmt(d.r2_layer_to_ref, 2)} · R²(Z→L) ${fmt(d.r2_ref_to_layer, 2)}`,
    },
    {
      label: "Effective Rank / TwoNN ID",
      value: `${fmt(g.effective_rank, 1)} / ${fmt(g.intrinsic_dim_twonn, 1)}`,
      sub: `${(100 * (g.effective_rank_ratio || 0)).toFixed(0)}% of max obs ${g.max_observable_rank}${g.folding_ratio != null ? ` · ${fmt(g.folding_ratio, 1)}× folding` : ""}`,
    },
    {
      label: "Anisotropy (Cone)",
      value: fmt(g.anisotropy_raw, 3),
      sub: `centered energy ${fmt(g.centered_energy_fraction, 2)} · α-ReQ ${fmt(g.alpha_req, 2)}`,
    },
    {
      label: `Unbiased CKA vs ${s.ref_layer}`,
      value: fmt(ckaRef, 3),
      sub: `kNN overlap ${fmt(nb.knn_overlap, 2)} · trust ${fmt(nb.trustworthiness, 2)}`,
    },
  ];
  cards.forEach((c) => {
    const el = document.createElement("div");
    el.className = "kpi-card";
    el.innerHTML = `<div class="kpi-label">${c.label}</div><div class="kpi-value">${c.value}</div><div class="kpi-sub">${c.sub}</div>`;
    container.appendChild(el);
  });
}

function renderHookHealth() {
  const layer = state.activeLayer;
  byId("health-layer-name").textContent = layer || "—";
  const box = byId("hook-health");
  box.innerHTML = "";
  const hs = state.summary?.hook_stats?.[layer] || {};
  const g = state.summary?.geometry?.[layer] || {};
  const gr = g.gaussian_ref || null;
  const rows = [
    ["Module", hs.module_type || "array"],
    ["Shape", Array.isArray(hs.raw_shape) ? `[${hs.raw_shape.join("×")}]` : `[${g.dim ?? "?"}]`],
    ["Centered Energy (CEF)", g.zero_variance ? "0 (constant)" : fmt(g.centered_energy_fraction, 3)],
    [
      "Pre-BN std (med / min)",
      hs.pre_bn_std_median != null
        ? `${fmt(hs.pre_bn_std_median, 3)} / ${fmt(hs.pre_bn_std_min, 3)}`
        : "—",
    ],
    ["Residual ||Δ||/||x||", fmt(hs.residual_update_ratio, 3)],
    ["Input-Output cos", fmt(hs.io_cosine, 3)],
    ["Token outlier", hs.token_norm_max_ratio != null ? `${fmt(hs.token_norm_max_ratio, 1)}×` : "—"],
    ["Token smooth cos", fmt(hs.token_cosine_mean, 3)],
    ["Dead / zero %", hs.zero_activation_fraction != null ? `${(hs.zero_activation_fraction * 100).toFixed(1)}%` : "—"],
    ["BN var drift", hs.bn_var_ratio != null ? `${fmt(hs.bn_var_ratio, 2)}×` : "—"],
    ["Off-diag corr RMS", fmt(g.offdiag_corr_rms, 3)],
    ["|Excess kurtosis|", fmt(g.mean_abs_excess_kurtosis, 2)],
    [
      "SIGReg R_N (Eq. 4, diag. SIGReg)",
      g.sigreg_rn != null
        ? `${fmt(g.sigreg_rn, 2)} (Ref. Gauss ${gr?.sigreg_rn != null ? fmt(gr.sigreg_rn, 2) : "—"})`
        : "—",
    ],
    [
      "Gauss Ref (N,D) Rank",
      gr?.effective_rank != null
        ? `${fmt(gr.effective_rank, 1)} (vs ${fmt(g.effective_rank, 1)})`
        : "—",
    ],
    ["Intrinsic Dim (TwoNN)", fmt(g.intrinsic_dim_twonn, 2)],
    ["Manifold Folding (Rank/ID)", g.folding_ratio != null ? `${fmt(g.folding_ratio, 2)}×` : "—"],
  ];
  rows.forEach(([label, value]) => {
    const div = document.createElement("div");
    div.className = "health-row";
    div.innerHTML = `<span class="muted">${label}</span><span class="mono">${value}</span>`;
    box.appendChild(div);
  });
}

/* ==================== OVERVIEW: UNIFIED LENS CHART & CKA ==================== */

function setLegend(items) {
  const el = byId("lens-legend");
  el.innerHTML = items
    .map(([color, label]) => `<span class="leg-item"><i class="swatch" style="background:${color}"></i>${label}</span>`)
    .join("");
}

function renderOverviewCharts() {
  const s = state.summary;
  if (!s || state.mode !== "hidden") return;
  const layers = s.layers || [];
  const activeIdx = layers.indexOf(state.activeLayer);
  const canvas = byId("chart-lens");
  const titleEl = byId("lens-title");
  const subEl = byId("lens-sub");
  const footEl = byId("lens-footnote");
  const probeSel = byId("probe-target");
  const factorBox = byId("factor-selects");

  probeSel.hidden = state.lens !== "probe" && state.lens !== "robust";
  factorBox.hidden = state.lens !== "factors";
  const hasGrads = Object.keys(s.gradients || {}).length > 0;
  const gradLensBtn = byId("btn-lens-gradients");
  if (gradLensBtn) gradLensBtn.hidden = !hasGrads;
  if (state.lens === "gradients" && !hasGrads) {
    state.lens = "hidden";
  }

  if (state.lens === "hidden") {
    titleEl.textContent = `Hidden Signal vs Final (${s.ref_layer})`;
    subEl.textContent = "Variance in each internal layer invisible from the final projection";
    setLegend([
      ["#f97316", "Hidden variance 1 − R²(Z→L)"],
      ["#38bdf8", "Predictability R²(L→Z)"],
    ]);
    const h = drawMultiLineChart(canvas, {
      labels: layers,
      series: [
        {
          label: "Hidden variance (1 − R²(Z→L))",
          color: "#f97316",
          values: layers.map((l) => s.directional_vs_ref?.[l]?.hidden_variance_fraction ?? null),
        },
        {
          label: "Predictability R²(L→Z)",
          color: "#38bdf8",
          values: layers.map((l) => s.directional_vs_ref?.[l]?.r2_layer_to_ref ?? null),
        },
      ],
      activeIndex: activeIdx,
      yMin: 0,
      yMax: 1,
    });
    bindCanvasInteraction(canvas, h.hitTest, (hit) => selectLayer(layers[hit.index]));
    footEl.textContent = "High orange + high blue = one-way bottleneck (the encoder knew it, then Z discarded it).";
  } else if (state.lens === "geometry") {
    titleEl.textContent = "Rank & Geometry Across Depth";
    subEl.textContent = "Dimension-invariant rank ratio, centered energy, and cone anisotropy";
    setLegend([
      ["#60a5fa", "Effective rank ratio"],
      ["#34d399", "Centered energy"],
      ["#f43f5e", "Anisotropy (cone)"],
    ]);
    const h = drawMultiLineChart(canvas, {
      labels: layers,
      series: [
        {
          label: "Effective rank ratio",
          color: "#60a5fa",
          values: layers.map((l) => s.geometry?.[l]?.effective_rank_ratio ?? null),
        },
        {
          label: "Centered energy fraction",
          color: "#34d399",
          values: layers.map((l) => s.geometry?.[l]?.centered_energy_fraction ?? null),
        },
        {
          label: "Anisotropy (raw cosine)",
          color: "#f43f5e",
          values: layers.map((l) => s.geometry?.[l]?.anisotropy_raw ?? null),
        },
      ],
      activeIndex: activeIdx,
      yMin: 0,
      yMax: 1,
    });
    bindCanvasInteraction(canvas, h.hitTest, (hit) => selectLayer(layers[hit.index]));
    footEl.textContent = "Click any layer point to inspect its spectrum and internal block health.";
  } else if (state.lens === "gradients") {
    const gm = s.grad_meta || {};
    titleEl.textContent = `Gradient Conflict: ${gm.task_label || "L_task"} vs ${gm.reg_label || "L_reg"}`;
    subEl.textContent = "Directional cosine (-1 = active war, 0 = orthogonal, +1 = aligned) & destructive cancellation";
    setLegend([
      ["#f43f5e", "Grad cosine cos(∇Task, ∇Reg)"],
      ["#f97316", "Cancel ratio (energy destroyed)"],
      ["#64748b", "Orthogonal (0.0)"],
    ]);
    const h = drawMultiLineChart(canvas, {
      labels: layers,
      series: [
        {
          label: "Orthogonal (0)",
          color: "#64748b",
          dashed: true,
          width: 1.2,
          values: layers.map(() => 0),
        },
        {
          label: "Grad cosine",
          color: "#f43f5e",
          values: layers.map((l) => s.gradients?.[l]?.grad_cosine ?? null),
        },
        {
          label: "Cancel ratio",
          color: "#f97316",
          values: layers.map((l) => s.gradients?.[l]?.cancel_ratio ?? null),
        },
      ],
      activeIndex: activeIdx,
      yMin: -1,
      yMax: 1,
    });
    bindCanvasInteraction(canvas, h.hitTest, (hit) => selectLayer(layers[hit.index]));
    const ag = s.gradients?.[state.activeLayer] || {};
    footEl.textContent = `Active ${state.activeLayer}: cos=${fmt(ag.grad_cosine, 3)} · reg/task=${ag.reg_to_task_ratio != null ? fmt(ag.reg_to_task_ratio, 2) + "×" : "—"} · Open the Flow tab to inspect backward penetration across the full DAG.`;
  } else if (state.lens === "spectrum") {
    titleEl.textContent = "Log-Log Eigenspectrum Overlay";
    subEl.textContent = "All layers overlaid (active layer highlighted in gold) — reveals spectral collapse tails";
    setLegend([
      ["#f5c451", `Active: ${state.activeLayer}`],
      ["rgba(120,175,235,0.65)", "Other layers (early → late)"],
    ]);
    drawLogLogSpectrum(canvas, {
      layers,
      geometry: s.geometry || {},
      activeLayer: state.activeLayer,
    });
    bindCanvasInteraction(canvas, () => null, null);
    const ag = s.geometry?.[state.activeLayer];
    footEl.textContent = ag
      ? `Active layer ${state.activeLayer}: α-ReQ = ${fmt(ag.alpha_req, 2)}, stable rank = ${fmt(ag.stable_rank, 2)}.`
      : "";
  } else if (state.lens === "probe") {
    titleEl.textContent = "Probe Decodability by Depth";
    subEl.textContent = "5-fold CV linear & kNN probe — proves what factors exist internally vs in Z";
    renderProbeIntoLens();
  } else if (state.lens === "robust") {
    titleEl.textContent = "Readout Noise Robustness (Chen 2026 · Thm 3 / Fig. 2B)";
    subEl.textContent = "Score vs additive Gaussian readout noise σ — exposes microscopic fragile encoding hidden by 99% clean probes";
    renderRobustnessIntoLens();
  } else if (state.lens === "factors") {
    titleEl.textContent = "Background (A) vs Task (B) Variance Decomposition (Lemma 1)";
    subEl.textContent = "Tracks h-fraction E[Var(Z | A)] across depth — catches background hijacking even at full rank";
    renderFactorsIntoLens();
  } else if (state.lens === "sigreg") {
    const ref = s.ref_layer;
    const gAct = s.geometry?.[state.activeLayer] || {};
    const gRef = s.geometry?.[ref] || {};
    const cfAct = gAct.sigreg_cf || {};
    const cfRef = gRef.sigreg_cf || {};
    const tLabels = (cfAct.t || cfRef.t || []).map((t) => Number(t).toFixed(2));
    titleEl.textContent = "Empirical SIGReg Characteristic Function |φ̂(t)| (Eq. 4)";
    subEl.textContent = "Compares empirical characteristic function on LeJEPA grid t ∈ [0, 5] against target Gaussian exp(−t²/2)";
    const leg = [
      ["#e2e8f0", "Target Gaussian exp(−t²/2)"],
      ["#f5c451", `Active: ${state.activeLayer} (R_N=${fmt(gAct.sigreg_rn, 2)})`],
    ];
    const series = [
      { label: "Target exp(−t²/2)", color: "#e2e8f0", dashed: true, values: cfAct.target || cfRef.target || [] },
      { label: `${state.activeLayer} |φ̂(t)|`, color: "#f5c451", values: cfAct.empirical || [] },
    ];
    if (state.activeLayer !== ref) {
      leg.push(["#38bdf8", `Final: ${ref} (R_N=${fmt(gRef.sigreg_rn, 2)})`]);
      series.push({ label: `${ref} |φ̂(t)|`, color: "#38bdf8", values: cfRef.empirical || [] });
    }
    setLegend(leg);
    const h = drawMultiLineChart(canvas, { labels: tLabels, series, yMin: 0, yMax: 1.05 });
    bindCanvasInteraction(canvas, h.hitTest, null);
    const gaussRn = gRef?.gaussian_ref?.sigreg_rn;
    footEl.textContent = `Diagnóstico SIGReg (no ordena regularizadores): Active R_N = ${fmt(gAct.sigreg_rn, 2)}, Final R_N = ${fmt(gRef.sigreg_rn, 2)}${gaussRn != null ? ` · Ref. Gaussiana mismo N,D = ${fmt(gaussRn, 2)}` : ""}.`;
  }

  // Always render Unbiased CKA matrix on the right
  const cCka = byId("chart-cka");
  const hCka = drawHeatmap(cCka, {
    rowLabels: layers,
    colLabels: layers,
    matrix: s.cka_matrix || [],
    minVal: 0,
    maxVal: 1,
    activeRow: activeIdx,
  });
  bindCanvasInteraction(cCka, hCka.hitTest, (hit) => {
    setComparePair(hit.rowLabel, hit.colLabel);
  });
}

function renderProbeIntoLens() {
  const canvas = byId("chart-lens");
  const footEl = byId("lens-footnote");
  const res = state.probeResult;
  if (!res || !res.layers?.length) {
    setLegend([]);
    drawMultiLineChart(canvas, { labels: [], series: [] });
    footEl.textContent = "Attach metadata columns (labels or continuous factors) to run depth probes.";
    return;
  }
  const activeIdx = res.layers.indexOf(state.activeLayer);
  const series = [
    { label: `Linear CV (${res.metric})`, color: "#34d399", values: res.linear_scores },
  ];
  const leg = [["#34d399", `Linear CV (${res.metric})`]];
  if (res.knn_scores?.some((v) => v !== null && v !== undefined)) {
    series.push({ label: `kNN CV (${res.metric})`, color: "#a78bfa", values: res.knn_scores });
    leg.push(["#a78bfa", `kNN CV (${res.metric})`]);
  }
  setLegend(leg);
  const h = drawMultiLineChart(canvas, {
    labels: res.layers,
    series,
    activeIndex: activeIdx,
    yMin: 0,
    yMax: 1,
    autoScale: res.task === "regression",
  });
  bindCanvasInteraction(canvas, h.hitTest, (hit) => selectLayer(res.layers[hit.index]));

  const gap = res.final_folding_gap;
  const foldMsg =
    res.folded_final && gap != null
      ? ` <span style="color:#a78bfa">· Folded info: kNN (${fmt(res.final_knn_score, 3)}) beats Linear (${fmt(res.final_score, 3)}) by +${fmt(gap, 3)}.</span>`
      : "";
  const splitNote = res.grouped
    ? ` <span class="muted">· CV grouped by episode (${res.n_groups} groups), nested α.</span>`
    : ` <span class="muted">· CV per sample (no episode column: neighbouring frames can leak into kNN).</span>`;
  if (res.ill_posed) {
    footEl.innerHTML = `<span style="color:#f97316">Ill-posed probe:</span> the classes of <strong>${res.target}</strong> never appear in the training folds (e.g. the episode id itself under an episode-grouped split). Probe a state variable instead.`;
    return;
  }
  if (res.peak_layer && res.drop_to_final !== null && res.drop_to_final > 0.08) {
    footEl.innerHTML = `<span style="color:#f97316">Hidden factor detected:</span> <strong>${res.target}</strong> peaks at <span class="mono">${res.peak_layer}</span> (${fmt(res.peak_score, 3)}) and drops by <strong>${fmt(res.drop_to_final, 3)}</strong> in final layer (${fmt(res.final_score, 3)}).${foldMsg}${splitNote}`;
  } else if (res.peak_layer) {
    footEl.innerHTML = `Peak decodability for <strong>${res.target}</strong> at <span class="mono">${res.peak_layer}</span> (${fmt(res.peak_score, 3)}) vs final ${fmt(res.final_score, 3)}${res.final_knn_score != null ? ` (kNN ${fmt(res.final_knn_score, 3)})` : ""}.${foldMsg}${splitNote}`;
  } else {
    footEl.textContent = "";
  }
}

function renderRobustnessIntoLens() {
  const canvas = byId("chart-lens");
  const footEl = byId("lens-footnote");
  const res = state.robustResult;
  const ref = state.summary?.ref_layer;
  if (!res || !res.sigmas?.length) {
    setLegend([]);
    drawMultiLineChart(canvas, { labels: [], series: [] });
    footEl.textContent = "Select a target column to sweep readout noise σ.";
    return;
  }
  const labels = res.sigmas.map((s) => (s === 0 ? "0" : String(s)));
  const act = res.per_layer?.[state.activeLayer] || {};
  const fin = res.per_layer?.[ref] || {};
  const series = [
    { label: `${state.activeLayer} (${res.metric})`, color: "#f5c451", values: act.scores || [] },
  ];
  const leg = [["#f5c451", `${state.activeLayer} (σ₅₀=${fmt(act.sigma_50, 2)})`]];
  if (state.activeLayer !== ref) {
    series.push({ label: `${ref} (${res.metric})`, color: "#38bdf8", values: fin.scores || [] });
    leg.push(["#38bdf8", `Final ${ref} (σ₅₀=${fmt(fin.sigma_50, 2)})`]);
  }
  series.push({
    label: "Chance level",
    color: "#64748b",
    dashed: true,
    width: 1.3,
    values: labels.map(() => res.chance_level ?? 0),
  });
  leg.push(["#64748b", `Chance (${fmt(res.chance_level, 2)})`]);
  setLegend(leg);
  const h = drawMultiLineChart(canvas, {
    labels,
    series,
    yMin: 0,
    yMax: 1,
    autoScale: res.task === "regression",
  });
  bindCanvasInteraction(canvas, h.hitTest, null);

  if (fin.fragile || act.fragile) {
    footEl.innerHTML = `<span style="color:#f43f5e">Fragile microscopic encoding (Thm 2/3):</span> clean score looks high (${fmt(fin.clean_score, 2)}) but drops quickly under readout noise (σ₅₀=${fmt(fin.sigma_50, 3)}).`;
  } else {
    footEl.textContent = `Critical noise σ₅₀ — ${state.activeLayer}: ${fmt(act.sigma_50, 2)} · final ${ref}: ${fmt(fin.sigma_50, 2)} (higher = stronger usable signal amplitude).`;
  }
}

function renderFactorsIntoLens() {
  const canvas = byId("chart-lens");
  const footEl = byId("lens-footnote");
  const res = state.factorResult;
  if (!res || !res.layers?.length) {
    setLegend([]);
    drawMultiLineChart(canvas, { labels: [], series: [] });
    footEl.textContent = "Select Background A and Task B columns to decompose variance across depth.";
    return;
  }
  const activeIdx = res.layers.indexOf(state.activeLayer);
  const series = [
    { label: `Var by Bg A (${res.factor_a})`, color: "#f43f5e", values: res.var_a },
    { label: "h-fraction E[Var(Z|A)]", color: "#34d399", values: res.h_fraction },
  ];
  const leg = [
    ["#f43f5e", `Background A (${res.factor_a})`],
    ["#34d399", "h-fraction E[Var(Z|A)]"],
  ];
  if (res.factor_b) {
    series.push({ label: `Unique Task B (${res.factor_b})`, color: "#38bdf8", values: res.unique_b });
    leg.push(["#38bdf8", `Unique Task B (${res.factor_b})`]);
  }
  setLegend(leg);
  const h = drawMultiLineChart(canvas, {
    labels: res.layers,
    series,
    activeIndex: activeIdx,
    yMin: 0,
    yMax: 1,
  });
  bindCanvasInteraction(canvas, h.hitTest, (hit) => selectLayer(res.layers[hit.index]));

  const lastIdx = res.layers.length - 1;
  const hFin = res.h_fraction?.[lastIdx];
  const aFin = res.var_a?.[lastIdx];
  const bFin = res.unique_b?.[lastIdx];
  if (res.hijacking_detected) {
    footEl.innerHTML = `<span style="color:#f43f5e">Background hijacking detected (Thm 1/10):</span> final layer has ${fmt((aFin || 0) * 100, 1)}% variance from <strong>${res.factor_a}</strong>, h-fraction=${fmt((hFin || 0) * 100, 1)}%${res.factor_b ? `, unique ${res.factor_b}=${fmt((bFin || 0) * 100, 1)}%` : ""}.`;
  } else {
    footEl.textContent = `Final layer: ${fmt((aFin || 0) * 100, 1)}% by ${res.factor_a} · h-fraction=${fmt((hFin || 0) * 100, 1)}%${res.factor_b ? ` · unique ${res.factor_b}=${fmt((bFin || 0) * 100, 1)}%` : ""}.`;
  }
}

async function runRobustness(targetCol) {
  if (!targetCol || state.step === null) {
    state.robustResult = null;
    if (state.lens === "robust") renderRobustnessIntoLens();
    return;
  }
  state.probeTarget = targetCol;
  const seq = ++state.probeSeq;
  if (state.lens === "robust") {
    byId("lens-loader-text").textContent = `Sweeping readout noise σ on '${targetCol}'…`;
    byId("lens-loader").hidden = false;
  }
  try {
    const res = await api("/api/robustness", {
      method: "POST",
      body: { run_id: state.activeRunId, step: state.step, target: targetCol },
    });
    if (seq !== state.probeSeq) return;
    state.robustResult = res;
    if (state.lens === "robust" && state.mode === "hidden") renderRobustnessIntoLens();
  } catch (err) {
    if (seq === state.probeSeq && state.lens === "robust") {
      byId("lens-footnote").textContent = `Robustness error: ${err.message}`;
    }
  } finally {
    if (seq === state.probeSeq) byId("lens-loader").hidden = true;
  }
}

async function runFactors(colA, colB) {
  if (!colA || state.step === null) {
    state.factorResult = null;
    if (state.lens === "factors") renderFactorsIntoLens();
    return;
  }
  state.factorA = colA;
  state.factorB = colB || "";
  const seq = ++state.probeSeq;
  if (state.lens === "factors") {
    byId("lens-loader-text").textContent = `Decomposing variance (${colA} vs ${colB || "residual"})…`;
    byId("lens-loader").hidden = false;
  }
  try {
    const res = await api("/api/factors", {
      method: "POST",
      body: { run_id: state.activeRunId, step: state.step, factor_a: colA, factor_b: colB || null },
    });
    if (seq !== state.probeSeq) return;
    state.factorResult = res;
    if (state.lens === "factors" && state.mode === "hidden") renderFactorsIntoLens();
  } catch (err) {
    if (seq === state.probeSeq && state.lens === "factors") {
      byId("lens-footnote").textContent = `Factor decomposition error: ${err.message}`;
    }
  } finally {
    if (seq === state.probeSeq) byId("lens-loader").hidden = true;
  }
}

async function runProbe(targetCol) {
  if (!targetCol || state.step === null) {
    state.probeResult = null;
    if (state.lens === "probe") renderProbeIntoLens();
    return;
  }
  state.probeTarget = targetCol;
  const seq = ++state.probeSeq;
  if (state.lens === "probe") {
    byId("lens-loader-text").textContent = `Running 5-fold CV probe on '${targetCol}'…`;
    byId("lens-loader").hidden = false;
  }
  try {
    const res = await api("/api/probe", {
      method: "POST",
      body: { run_id: state.activeRunId, step: state.step, target: targetCol },
    });
    if (seq !== state.probeSeq) return;
    state.probeResult = res;
    if (state.lens === "probe" && state.mode === "hidden") renderProbeIntoLens();
  } catch (err) {
    if (seq === state.probeSeq && state.lens === "probe") {
      byId("lens-footnote").textContent = `Probe error: ${err.message}`;
    }
  } finally {
    if (seq === state.probeSeq) byId("lens-loader").hidden = true;
  }
}

async function setComparePair(a, b) {
  state.comparePair = { a, b };
  byId("cmp-a").value = a;
  byId("cmp-b").value = b;
  if (!a || !b || state.step === null) return;
  const seq = ++state.cmpSeq;
  byId("pair-loader").hidden = false;
  try {
    const res = await api("/api/compare", {
      method: "POST",
      body: { run_id: state.activeRunId, step: state.step, a, b },
    });
    if (seq !== state.cmpSeq) return;
    const tiles = byId("pair-tiles");
    tiles.innerHTML = "";
    const items = [
      ["Unbiased CKA", fmt(res.unbiased_cka, 3)],
      [`R² (${a} → ${b})`, fmt(res.directional?.r2_a_to_b, 3)],
      [`R² (${b} → ${a})`, fmt(res.directional?.r2_b_to_a, 3)],
      [
        `Hidden in ${a}`,
        res.directional?.hidden_in_a_from_b != null
          ? `${(res.directional.hidden_in_a_from_b * 100).toFixed(1)}%`
          : "—",
      ],
      [`kNN overlap@${res.neighborhood?.k ?? 0}`, fmt(res.neighborhood?.knn_overlap, 3)],
      [
        "Trust / Cont",
        `${fmt(res.neighborhood?.trustworthiness, 2)} / ${fmt(res.neighborhood?.continuity, 2)}`,
      ],
    ];
    items.forEach(([label, value]) => {
      const el = document.createElement("div");
      el.className = "tile";
      el.innerHTML = `<div class="tile-label">${label}</div><div class="tile-value">${value}</div>`;
      tiles.appendChild(el);
    });
  } catch (err) {
    console.error(err);
  } finally {
    if (seq === state.cmpSeq) byId("pair-loader").hidden = true;
  }
}

function selectLayer(layer) {
  state.activeLayer = layer;
  renderLayerRail();
  renderKPIs();
  renderHookHealth();
  if (state.mode === "hidden") renderOverviewCharts();
  if (state.mode === "flow") renderFlowView();

  const layers = state.summary?.layers || [];
  const idx = layers.indexOf(layer);
  if (idx >= 0) {
    byId("depth-slider").value = String(idx);
    byId("depth-label").textContent = layer;
    byId("depth-count").textContent = `${idx + 1}/${layers.length}`;
  }
  if (state.mode === "explore") {
    renderScatterForActiveLayer();
    if (state.selectedRow !== null) inspectSample(state.selectedRow);
  }
}

/* ==================== EXPLORE & DEPTH SCRUBBER ==================== */

function computeScatterColors(layer) {
  const n = state.projData?.n || 0;
  const legendEl = byId("scatter-legend");
  legendEl.innerHTML = "";
  legendEl.hidden = false;
  const mode = state.colorBy;

  if (mode === "hidden_error") {
    const vals = state.summary?.per_sample_hidden_error?.[layer] || [];
    const mx = Math.max(...vals, 1e-6);
    legendEl.innerHTML = `<span>Hidden error reconstructing <strong>${layer}</strong> from <strong>${state.summary?.ref_layer}</strong> · 0 → ${fmt(mx, 2)}</span>`;
    return Array.from({ length: n }, (_, i) => rampColor((vals[i] || 0) / mx));
  }
  if (mode === "distortion") {
    const vals = state.summary?.per_sample_distortion?.[layer] || [];
    legendEl.innerHTML = `<span>kNN neighborhood distortion vs <strong>${state.summary?.ref_layer}</strong> · 0 preserved → 1 scrambled</span>`;
    return Array.from({ length: n }, (_, i) => rampColor(vals[i] || 0));
  }
  if (mode === "norm") {
    const vals = state.projData?.projections?.[layer]?.norms || [];
    const lo = Math.min(...vals, 0);
    const hi = Math.max(...vals, lo + 1e-6);
    legendEl.innerHTML = `<span>True high-D ||x||₂ · ${fmt(lo, 2)} → ${fmt(hi, 2)}</span>`;
    return Array.from({ length: n }, (_, i) => rampColor(((vals[i] ?? lo) - lo) / (hi - lo)));
  }

  const metaVals = state.run?.metadata?.[mode] || [];
  let scalarVals = metaVals;
  let labelName = mode;
  if (mode.includes("::")) {
    const [baseCol, idxStr] = mode.split("::");
    const compIdx = parseInt(idxStr, 10);
    const vecVals = state.run?.metadata?.[baseCol] || [];
    scalarVals = vecVals.map((v) =>
      Array.isArray(v) && Number.isFinite(Number(v[compIdx])) ? Number(v[compIdx]) : NaN
    );
    labelName = `${baseCol}[${compIdx}]`;
  } else if (metaVals.length && Array.isArray(metaVals[0])) {
    scalarVals = metaVals.map((v) =>
      Array.isArray(v) && Number.isFinite(Number(v[0])) ? Number(v[0]) : NaN
    );
    labelName = `${mode}[0]`;
  }

  const allNumeric = scalarVals.every((v) => typeof v === "number" && Number.isFinite(v));
  const uniq = [...new Set(scalarVals)];
  if (!allNumeric || uniq.length <= 12) {
    const map = new Map(uniq.map((u, i) => [u, CAT_PALETTE[i % CAT_PALETTE.length]]));
    legendEl.innerHTML = uniq
      .slice(0, 10)
      .map((u) => `<span class="leg-item"><i class="swatch" style="background:${map.get(u)}"></i>${u}</span>`)
      .join("");
    return Array.from({ length: n }, (_, i) => map.get(scalarVals[i]) || "#60a5fa");
  }
  const lo = Math.min(...scalarVals);
  const hi = Math.max(...scalarVals);
  const span = hi - lo || 1;
  legendEl.innerHTML = `<span>${labelName} · ${fmt(lo, 2)} → ${fmt(hi, 2)}</span>`;
  return Array.from({ length: n }, (_, i) => rampColor((scalarVals[i] - lo) / span));
}

function renderScatterForActiveLayer() {
  if (!viewer || !state.projData || !state.activeLayer) return;
  const layer = state.activeLayer;
  const p = state.projData.projections?.[layer];
  if (!p) return;
  const rows = Array.from({ length: state.projData.n }, (_, i) => i);
  const colors = computeScatterColors(layer);
  viewer.resize();
  viewer.setData({ rows, coords: p.coords, dims: p.dims, colors });
  viewer.setCurrent(state.selectedRow);

  const evr = p.explained_variance_ratio || [];
  const evrText =
    state.proj.method === "pca"
      ? ` · ${(100 * evr.reduce((a, b) => a + b, 0)).toFixed(0)}% var`
      : "";
  byId("scatter-status").textContent =
    `${state.proj.method.toUpperCase()} ${p.dims}D${state.proj.align ? " · aligned" : ""}${evrText}`;
  if (state.traj.active) renderTrajectory({ inspect: false });
}

/* ==================== TEMPORAL TRAJECTORY PLAYER ==================== */

const TRAJ_GROUP_COLS = [
  "episode", "episode_id", "episode_idx", "ep", "ep_id", "traj", "traj_id", "trajectory",
  "trajectory_id", "sequence", "sequence_id", "seq_id", "video", "video_id", "clip_id",
];
const TRAJ_TIME_COLS = [
  "t", "timestep", "time_step", "time", "frame", "frame_idx", "frame_id", "frame_index",
  "step_in_episode", "t_idx",
];

function findMetaColumn(meta, candidates, n) {
  const lower = new Map(Object.keys(meta || {}).map((k) => [k.toLowerCase(), k]));
  for (const cand of candidates) {
    const key = lower.get(cand);
    if (key && Array.isArray(meta[key]) && meta[key].length === n) return key;
  }
  return null;
}

function ensureTrajectoryIndex() {
  const n = state.projData?.n || state.run?.num_samples || 0;
  const key = `${state.activeRunId}:${n}`;
  if (state.traj.key === key && state.traj.sequences.length) return;
  const meta = state.run?.metadata || {};
  const groupCol = findMetaColumn(meta, TRAJ_GROUP_COLS, n);
  const timeCol = findMetaColumn(meta, TRAJ_TIME_COLS, n);
  const timeVals = timeCol ? meta[timeCol].map(Number) : null;
  const useTime = timeVals && timeVals.every((v) => Number.isFinite(v));
  const order = (rows) =>
    useTime ? rows.slice().sort((a, b) => timeVals[a] - timeVals[b] || a - b) : rows;

  let sequences;
  if (groupCol) {
    const byGroup = new Map();
    meta[groupCol].forEach((g, row) => {
      const k = String(g);
      if (!byGroup.has(k)) byGroup.set(k, []);
      byGroup.get(k).push(row);
    });
    sequences = [...byGroup.entries()].map(([id, rows]) => ({
      id,
      label: `${id} · ${rows.length} frames`,
      rows: order(rows),
    }));
  } else {
    sequences = [{ id: "all", label: `All rows (row order) · ${n}`, rows: Array.from({ length: n }, (_, i) => i) }];
  }
  Object.assign(state.traj, { key, groupCol, timeCol: useTime ? timeCol : null, sequences, seqIdx: 0, pos: 0 });

  const sel = byId("traj-episode");
  sel.innerHTML = "";
  sequences.forEach((seq, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = seq.label;
    sel.appendChild(opt);
  });
  byId("traj-group-label").textContent = groupCol || "Sequence";
}

function currentTrajSequence() {
  return state.traj.sequences[state.traj.seqIdx] || { rows: [] };
}

function renderTrajectory({ inspect = true } = {}) {
  if (!viewer) return;
  if (!state.traj.active) {
    viewer.clearPath();
    return;
  }
  ensureTrajectoryIndex(); // no-op unless the run / sample count changed
  const seq = currentTrajSequence();
  const last = Math.max(0, seq.rows.length - 1);
  state.traj.pos = Math.min(Math.max(0, state.traj.pos), last);
  const slider = byId("traj-slider");
  slider.max = String(last);
  slider.value = String(state.traj.pos);
  byId("traj-episode").value = String(state.traj.seqIdx);
  const row = seq.rows[state.traj.pos];
  viewer.setCurrent(null);
  viewer.setPath({
    rows: seq.rows.slice(0, state.traj.pos + 1),
    trail: state.traj.trail,
    dimOthers: state.traj.dimOthers,
  });
  byId("traj-label").textContent = row === undefined
    ? "—"
    : `frame ${state.traj.pos + 1}/${seq.rows.length} · #${row}`;

  const legend = byId("scatter-legend");
  let note = legend.querySelector(".traj-note");
  if (!note) {
    note = document.createElement("span");
    note.className = "traj-note";
    legend.appendChild(note);
  }
  const trailTxt = state.traj.trail > 0 ? `last ${state.traj.trail} frames` : "whole path";
  note.innerHTML = `<i class="traj-legend-bar"></i> older → current (${trailTxt}${state.traj.timeCol ? `, ordered by ${state.traj.timeCol}` : ""})`;

  if (inspect && row !== undefined) {
    // Light preview while playing (thumbnail + metadata); full inspector once it settles.
    inspectSample(row, { light: true });
    clearTimeout(state.traj.inspectTimer);
    if (!state.traj.timer) {
      state.traj.inspectTimer = setTimeout(() => inspectSample(row), 250);
    }
  }
}

function stopTrajectoryPlayback() {
  if (state.traj.timer) clearInterval(state.traj.timer);
  state.traj.timer = null;
  byId("btn-play-traj").textContent = "▶";
}

function startTrajectoryPlayback() {
  const seq = currentTrajSequence();
  if (seq.rows.length < 2) return;
  if (state.traj.pos >= seq.rows.length - 1) state.traj.pos = 0;
  byId("btn-play-traj").textContent = "❚❚";
  renderTrajectory();
  state.traj.timer = setInterval(() => {
    const rows = currentTrajSequence().rows;
    if (state.traj.pos >= rows.length - 1) {
      stopTrajectoryPlayback();
      renderTrajectory();
      return;
    }
    state.traj.pos += 1;
    renderTrajectory();
  }, 1000 / Math.max(1, state.traj.fps));
}

function setTrajectoryActive(active) {
  state.traj.active = !!active;
  byId("traj-dock").hidden = !state.traj.active;
  byId("btn-traj").setAttribute("aria-pressed", state.traj.active ? "true" : "false");
  if (!state.traj.active) {
    stopTrajectoryPlayback();
    byId("scatter-legend").querySelector(".traj-note")?.remove();
    renderTrajectory();
    if (viewer) viewer.setCurrent(state.selectedRow);
    return;
  }
  ensureTrajectoryIndex();
  // Start on the episode of the selected sample, if any.
  if (state.selectedRow !== null) jumpTrajectoryToRow(state.selectedRow, { inspect: false });
  renderTrajectory();
}

function jumpTrajectoryToRow(row, { inspect = true } = {}) {
  const seqIdx = state.traj.sequences.findIndex((s) => s.rows.includes(row));
  if (seqIdx < 0) return false;
  state.traj.seqIdx = seqIdx;
  state.traj.pos = state.traj.sequences[seqIdx].rows.indexOf(row);
  if (inspect) renderTrajectory();
  return true;
}

async function fetchProjections() {
  if (state.step === null) return;
  const seq = ++state.projSeq;
  const loader = byId("scatter-loader");
  byId("scatter-loader-title").textContent =
    `Computing ${state.proj.method.toUpperCase()} ${state.proj.dims}D projection…`;
  loader.hidden = false;
  byId("scatter-status").textContent = "Projecting…";

  try {
    const data = await api("/api/projection", {
      method: "POST",
      body: { run_id: state.activeRunId, step: state.step, ...state.proj },
    });
    if (seq !== state.projSeq) return;
    state.projData = data;
    if (state.mode === "explore") {
      requestAnimationFrame(() => {
        renderScatterForActiveLayer();
        if (state.selectedRow !== null && state.selectedRow < data.n) {
          inspectSample(state.selectedRow);
        }
      });
    }
  } catch (err) {
    if (seq === state.projSeq) {
      byId("scatter-status").textContent = `Error: ${err.message}`;
    }
  } finally {
    if (seq === state.projSeq) loader.hidden = true;
  }
}

async function inspectSample(row, { light = false } = {}) {
  state.selectedRow = row;
  if (viewer) viewer.setCurrent(state.traj.active ? null : row);
  byId("sample-empty").hidden = true;
  byId("sample-content").hidden = false;
  let title = `Sample #${row}`;
  if (state.traj.active) {
    const seq = currentTrajSequence();
    const k = seq.rows.indexOf(row);
    if (k >= 0) {
      const grp = state.traj.groupCol ? `${state.traj.groupCol} ${seq.id} · ` : "";
      title += ` · ${grp}frame ${k + 1}/${seq.rows.length}`;
    }
  }
  byId("sample-title").textContent = title;

  const preview = byId("sample-preview");
  // Reuse the thumbnail element so playback does not flicker between frames.
  const oldImg = preview.querySelector("img.sample-thumb");
  preview.innerHTML = "";
  if (state.run?.has_images) {
    const img = oldImg || document.createElement("img");
    img.className = "sample-thumb";
    img.src = runQuery(`/api/thumb/${row}`);
    img.alt = `Sample ${row}`;
    preview.appendChild(img);
  }
  if (state.run?.has_texts && state.run.texts?.[row]) {
    const txt = document.createElement("div");
    txt.className = "sample-text";
    txt.textContent = state.run.texts[row];
    preview.appendChild(txt);
  }

  const metaBox = document.createElement("div");
  metaBox.className = "meta-table";
  const layer = state.activeLayer;
  const sysRows = [
    ["Hidden error (Z→L)", fmt(state.summary?.per_sample_hidden_error?.[layer]?.[row], 3)],
    ["kNN distortion vs Z", fmt(state.summary?.per_sample_distortion?.[layer]?.[row], 3)],
    ["High-D ||x||₂", fmt(state.projData?.projections?.[layer]?.norms?.[row], 3)],
  ];
  for (const col of state.run?.metadata_columns || []) {
    const rawVal = state.run.metadata?.[col]?.[row];
    const dispVal = Array.isArray(rawVal)
      ? `[${rawVal.map((v) => fmt(v, 2)).join(", ")}]`
      : fmt(rawVal, 3);
    sysRows.push([col, dispVal]);
  }
  sysRows.forEach(([k, v]) => {
    const div = document.createElement("div");
    div.className = "meta-row";
    div.innerHTML = `<span class="muted">${k}</span><span class="mono">${v}</span>`;
    metaBox.appendChild(div);
  });
  preview.appendChild(metaBox);

  if (light) {
    byId("sample-neighbors-wrap").hidden = true;
    byId("sample-token-wrap").hidden = true;
    return;
  }
  if (state.selectedRow !== row) return;
  byId("sample-neighbors-wrap").hidden = false;
  byId("nb-loader").hidden = false;
  try {
    const nb = await api("/api/neighbors", {
      method: "POST",
      body: { run_id: state.activeRunId, step: state.step, layer: state.activeLayer, row, k: 8 },
    });
    const tokWrap = byId("sample-token-wrap");
    if (Array.isArray(nb.token_norms) && nb.token_norms.length) {
      tokWrap.hidden = false;
      requestAnimationFrame(() =>
        drawTokenMap(byId("chart-token-map"), nb.token_norms, nb.spatial_grid)
      );
    } else {
      tokWrap.hidden = true;
    }

    byId("nb-layer-label").textContent = nb.layer;
    byId("nb-ref-label").textContent = nb.ref_layer;
    const renderList = (el, items) => {
      el.innerHTML = "";
      items.forEach((item) => {
        const div = document.createElement("div");
        div.className = `nb-item ${item.status}`;
        const badge =
          item.status === "shared" ? "kept" : item.status === "lost_in_ref" ? "lost" : "new";
        div.innerHTML = `<span class="mono">#${item.index}</span><span class="nb-badge ${item.status}">${badge}</span>`;
        div.addEventListener("click", () => inspectSample(item.index));
        el.appendChild(div);
      });
    };
    renderList(byId("nb-layer-list"), nb.layer_neighbors || []);
    renderList(byId("nb-ref-list"), nb.ref_neighbors || []);
  } catch (err) {
    console.error(err);
  } finally {
    byId("nb-loader").hidden = true;
  }
}

/* ==================== TRAINING EVOLUTION ==================== */

function renderTrainingView() {
  const evo = state.evolution;
  const steps = evo?.steps || [];
  const hasMultiple = steps.length >= 2;
  byId("training-empty").hidden = hasMultiple;
  byId("training-content").hidden = !hasMultiple;
  if (!hasMultiple || state.mode !== "training") return;

  const metricKey = byId("evo-metric").value;
  byId("training-subtitle").textContent = `${steps.length} steps × ${evo.layers.length} layers`;
  const rowLabels = steps.map((s) => `step ${s}`);
  const activeRow = steps.indexOf(state.step);
  const autoRange =
    metricKey === "alpha_req" ||
    metricKey === "residual_update_ratio" ||
    metricKey === "intrinsic_dim_twonn" ||
    metricKey === "folding_ratio";
  const isGradCos = metricKey === "grad_cosine";
  const isLogRatio = metricKey === "log10_reg_to_task_ratio";

  const cEvo = byId("chart-evolution");
  const hEvo = drawHeatmap(cEvo, {
    rowLabels,
    colLabels: evo.layers,
    matrix: evo.metrics?.[metricKey] || [],
    minVal: isGradCos ? -1 : isLogRatio ? -2 : 0,
    maxVal: isGradCos ? 1 : isLogRatio ? 2 : 1,
    autoRange,
    colormap: isGradCos || isLogRatio ? "diverging" : "sequential",
    activeRow,
  });
  bindCanvasInteraction(cEvo, hEvo.hitTest, (hit) => {
    const targetStep = steps[hit.row];
    if (targetStep !== undefined) {
      loadStep(targetStep).then(() => {
        if (evo.layers[hit.col]) selectLayer(evo.layers[hit.col]);
        setMode("hidden");
      });
    }
  });

  const scalarSel = byId("evo-scalar");
  const scalarKeys = Object.keys(evo.scalars || {});
  const prev = scalarSel.value;
  scalarSel.innerHTML = "";
  scalarKeys.forEach((k) => {
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = k;
    scalarSel.appendChild(opt);
  });
  if (scalarKeys.includes(prev)) scalarSel.value = prev;
  const activeScalar = scalarSel.value;
  const cScalars = byId("chart-scalars");
  if (activeScalar) {
    const hS = drawMultiLineChart(cScalars, {
      labels: steps.map(String),
      series: [{ label: activeScalar, color: "#60a5fa", values: evo.scalars[activeScalar] }],
      activeIndex: activeRow,
      autoScale: true,
    });
    bindCanvasInteraction(cScalars, hS.hitTest, (hit) => loadStep(steps[hit.index]));
  } else {
    drawMultiLineChart(cScalars, { labels: [], series: [] });
  }

  const table = byId("step-table");
  table.innerHTML = "";
  steps.forEach((stepId, idx) => {
    const row = document.createElement("div");
    row.className = `step-row${stepId === state.step ? " active" : ""}`;
    const sText = activeScalar ? `${activeScalar} ${fmt(evo.scalars[activeScalar]?.[idx], 3)}` : "";
    const aCnt = evo.anomaly_counts?.[idx] ?? 0;
    row.innerHTML = `<span class="mono">step ${stepId}</span><span class="muted">${sText}</span><span class="muted">${aCnt} finding${aCnt === 1 ? "" : "s"}</span>`;
    row.addEventListener("click", () => {
      loadStep(stepId);
      setMode("hidden");
    });
    table.appendChild(row);
  });
}

/* ==================== MULTI-RUN REGULARIZER COMPARISON ==================== */

async function fetchCompareRuns() {
  if (!state.run?.has_compare) return;
  const seq = ++state.compare.seq;
  byId("cmp-loader-text").textContent = "Computing multi-run regularizer comparison…";
  byId("cmp-loader").hidden = false;
  try {
    const data = await api("/api/compare_multi", {
      method: "POST",
      body: {
        steps: state.compare.steps,
        pair_a: state.compare.pairA,
        pair_b: state.compare.pairB,
      },
    });
    if (seq !== state.compare.seq) return;
    state.compare.data = data;
    state.compare.probeData = null;
    state.compare.robustData = null;
    state.compare.factorData = null;
    loadComparePrefs(data.title || state.run?.title, data.runs || []);
    if (state.compare.lens === "probes" && state.compare.probeTarget) {
      fetchCompareProbe(state.compare.probeTarget);
    } else if (state.compare.lens === "robust" && state.compare.probeTarget) {
      fetchCompareRobustness(state.compare.probeTarget);
    } else if (state.compare.lens === "factors" && state.compare.factorA) {
      fetchCompareFactors(state.compare.factorA, state.compare.factorB);
    }
    requestAnimationFrame(() => renderCompareView());
  } catch (err) {
    if (seq === state.compare.seq) {
      byId("cmp-footnote").textContent = `Compare error: ${err.message}`;
    }
  } finally {
    if (seq === state.compare.seq) byId("cmp-loader").hidden = true;
  }
}

async function fetchCompareProbe(target) {
  if (!target || !state.run?.has_compare) return;
  state.compare.probeTarget = target;
  byId("cmp-loader-text").textContent = `Probing '${target}' across all runs…`;
  byId("cmp-loader").hidden = false;
  try {
    state.compare.probeData = await api("/api/compare_multi_probe", {
      method: "POST",
      body: { steps: state.compare.steps, target },
    });
    if (state.mode === "compare") renderCompareCharts();
  } catch (err) {
    byId("cmp-footnote").textContent = `Probe error: ${err.message}`;
  } finally {
    byId("cmp-loader").hidden = true;
  }
}

async function fetchCompareRobustness(target) {
  if (!target || !state.run?.has_compare) return;
  state.compare.probeTarget = target;
  byId("cmp-loader-text").textContent = `Sweeping readout noise σ on '${target}' across all runs…`;
  byId("cmp-loader").hidden = false;
  try {
    state.compare.robustData = await api("/api/compare_multi_robustness", {
      method: "POST",
      body: { steps: state.compare.steps, target },
    });
    if (state.mode === "compare") renderCompareCharts();
  } catch (err) {
    byId("cmp-footnote").textContent = `Robustness error: ${err.message}`;
  } finally {
    byId("cmp-loader").hidden = true;
  }
}

async function fetchCompareFactors(colA, colB) {
  if (!colA || !state.run?.has_compare) return;
  state.compare.factorA = colA;
  state.compare.factorB = colB || "";
  byId("cmp-loader-text").textContent = `Decomposing ${colA} vs ${colB || "residual"} across all runs…`;
  byId("cmp-loader").hidden = false;
  try {
    state.compare.factorData = await api("/api/compare_multi_factors", {
      method: "POST",
      body: { steps: state.compare.steps, factor_a: colA, factor_b: colB || null },
    });
    if (state.mode === "compare") renderCompareCharts();
  } catch (err) {
    byId("cmp-footnote").textContent = `Factors error: ${err.message}`;
  } finally {
    byId("cmp-loader").hidden = true;
  }
}

function renderCompareHeader(d) {
  const runs = d.runs || [];
  const titleInput = byId("cmp-title-input");
  if (document.activeElement !== titleInput) titleInput.value = state.compare.title;
  byId("cmp-samples-meta").textContent = `${runs.length} runs · ${d.num_samples} aligned samples`;

  const strip = byId("cmp-runs-strip");
  strip.innerHTML = "";
  runs.forEach((r, idx) => {
    const color = runColor(idx);
    const isHidden = state.compare.hidden.has(r.id);
    const card = document.createElement("div");
    card.className = `run-pill-card${isHidden ? " is-hidden" : ""}`;
    card.style.borderLeft = `3px ${idx === 0 ? "dashed" : "solid"} ${color}`;

    const top = document.createElement("div");
    top.className = "run-pill-top";

    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = !isHidden;
    chk.title = "Show/hide in overlay charts";
    chk.addEventListener("change", () => {
      if (chk.checked) state.compare.hidden.delete(r.id);
      else state.compare.hidden.add(r.id);
      card.classList.toggle("is-hidden", !chk.checked);
      renderCompareCharts();
    });

    const dot = document.createElement("span");
    dot.className = "run-color-dot";
    dot.style.background = color;

    const lblInput = document.createElement("input");
    lblInput.type = "text";
    lblInput.className = "run-label-input";
    lblInput.value = runLabel(r.id, r.label);
    lblInput.setAttribute("aria-label", `Name for ${r.id}`);
    lblInput.addEventListener("input", () => {
      state.compare.labels[r.id] = lblInput.value.trim() || r.label;
      saveComparePrefs();
      renderCompareLeaderboard(d);
      renderComparePairSelectors(d);
      renderCompareCharts();
    });

    const stepSel = document.createElement("select");
    stepSel.className = "select-compact";
    (r.steps || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = String(s);
      opt.textContent = `s${s}`;
      stepSel.appendChild(opt);
    });
    stepSel.value = String(r.step);
    stepSel.addEventListener("change", () => {
      state.compare.steps[r.id] = Number(stepSel.value);
      fetchCompareRuns();
    });

    top.append(chk, dot, lblInput, stepSel);

    const meta = document.createElement("div");
    meta.className = "run-id-meta mono muted";
    const mParts = [r.model?.class || "arrays"];
    if (r.model?.total_params) mParts.push(fmtParams(r.model.total_params));
    mParts.push(`${r.layers.length} layers`);
    meta.textContent = mParts.join(" · ");

    card.append(top, meta);
    strip.appendChild(card);
  });
}

function renderCompareLeaderboard(d) {
  const runs = d.runs || [];
  const tbody = byId("cmp-leaderboard-body");
  tbody.innerHTML = "";

  const bestOf = (getter, mode = "max") => {
    const vals = runs.map((r) => getter(r)).filter((v) => typeof v === "number" && Number.isFinite(v));
    if (!vals.length) return null;
    return mode === "max" ? Math.max(...vals) : Math.min(...vals);
  };
  const bRank = bestOf((r) => r.final_summary?.effective_rank, "max");
  const bId = bestOf((r) => r.final_summary?.intrinsic_dim_twonn, "max");
  const bIntRank = bestOf((r) => r.final_summary?.internal_avg_rank_ratio, "max");
  const bCorr = bestOf((r) => r.final_summary?.offdiag_corr_rms, "min");
  const bSigreg = bestOf((r) => r.final_summary?.sigreg_rn, "min");
  const bKurt = bestOf((r) => r.final_summary?.mean_abs_excess_kurtosis, "min");
  const bAniso = bestOf((r) => r.final_summary?.anisotropy_raw, "min");
  const hasGrads = Boolean(d.has_gradients);
  document.querySelectorAll(".col-grad").forEach((el) => {
    el.hidden = !hasGrads;
  });
  const cmpGradBtn = byId("btn-cmp-lens-gradients");
  if (cmpGradBtn) cmpGradBtn.hidden = !hasGrads;
  const bGradCos = hasGrads ? bestOf((r) => r.final_summary?.min_grad_cosine, "max") : null;
  const bPen = hasGrads ? bestOf((r) => r.final_summary?.reg_penetration, "max") : null;
  const isBest = (v, best) =>
    v !== null && v !== undefined && best !== null && Math.abs(v - best) <= 1e-6;

  runs.forEach((r, idx) => {
    const f = r.final_summary || {};
    const tr = document.createElement("tr");
    const color = runColor(idx);
    const cell = (val, text, best) =>
      `<td class="num mono${isBest(val, best) ? " lb-best" : ""}">${text}</td>`;
    const gradCols = hasGrads
      ? `${cell(f.min_grad_cosine, fmt(f.min_grad_cosine, 2), bGradCos)}${cell(
          f.reg_penetration,
          f.reg_penetration != null ? `${(f.reg_penetration * 100).toFixed(0)}%` : "—",
          bPen
        )}`
      : "";
    tr.innerHTML = `
      <td><span class="lb-run-cell"><i class="run-color-dot" style="background:${color}"></i>${runLabel(r.id, r.label)}</span></td>
      <td class="mono muted">${r.model?.class || "arrays"} · s${r.step}</td>
      ${cell(f.effective_rank, fmt(f.effective_rank, 2), bRank)}
      ${cell(f.intrinsic_dim_twonn, fmt(f.intrinsic_dim_twonn, 2), bId)}
      ${cell(f.internal_avg_rank_ratio, f.internal_avg_rank_ratio != null ? `${(f.internal_avg_rank_ratio * 100).toFixed(1)}%` : "—", bIntRank)}
      ${cell(f.offdiag_corr_rms, fmt(f.offdiag_corr_rms, 3), bCorr)}
      ${cell(f.sigreg_rn, fmt(f.sigreg_rn, 2), bSigreg)}
      ${cell(f.mean_abs_excess_kurtosis, fmt(f.mean_abs_excess_kurtosis, 2), bKurt)}
      ${cell(f.anisotropy_raw, fmt(f.anisotropy_raw, 3), bAniso)}
      <td class="num mono">${fmt(f.alpha_req, 2)}</td>
      <td class="num mono">${f.max_hidden_variance != null ? `${(f.max_hidden_variance * 100).toFixed(1)}%` : "—"}</td>
      ${gradCols}
    `;
    tbody.appendChild(tr);
  });
}

function renderComparePairSelectors(d) {
  const runs = d.runs || [];
  const selA = byId("cmp-pair-a");
  const selB = byId("cmp-pair-b");
  const curA = state.compare.pairA || d.pair?.run_a?.id || runs[0]?.id;
  const curB = state.compare.pairB || d.pair?.run_b?.id || runs[1]?.id;
  for (const [sel, cur] of [[selA, curA], [selB, curB]]) {
    sel.innerHTML = "";
    runs.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = runLabel(r.id, r.label);
      sel.appendChild(opt);
    });
    if (cur) sel.value = cur;
  }
}

function renderCompareView() {
  const d = state.compare.data;
  if (!d || state.mode !== "compare") return;
  renderCompareHeader(d);
  renderCompareLeaderboard(d);
  renderComparePairSelectors(d);
  renderCompareCharts();
}

function renderCompareCharts() {
  const d = state.compare.data;
  if (!d || state.mode !== "compare") return;
  const runs = d.runs || [];
  const visible = runs
    .map((r, idx) => ({ r, idx, color: runColor(idx), label: runLabel(r.id, r.label) }))
    .filter(({ r }) => !state.compare.hidden.has(r.id));

  const canvas = byId("chart-cmp-lens");
  const titleEl = byId("cmp-lens-title");
  const subEl = byId("cmp-lens-sub");
  const legEl = byId("cmp-legend");
  const footEl = byId("cmp-footnote");
  const probeSel = byId("cmp-probe-target");
  const factorBox = byId("cmp-factor-selects");
  const lens = state.compare.lens;
  probeSel.hidden = lens !== "probes" && lens !== "robust";
  factorBox.hidden = lens !== "factors";

  legEl.innerHTML = visible
    .map(
      ({ color, label, idx }) =>
        `<span class="leg-item"><i class="swatch" style="${idx === 0 ? `border-top:2px dashed ${color};background:transparent;` : `background:${color};`}"></i>${label}</span>`
    )
    .join("");

  // Use primary visible run's layer names as x-axis labels (or proportional depth indices if different)
  const baseLayers = visible[0]?.r?.layers || runs[0]?.layers || [];
  const alignedValues = (r, getter) =>
    baseLayers.map((layer, i) => {
      const targetLayer = r.layers.includes(layer)
        ? layer
        : r.layers[Math.min(r.layers.length - 1, Math.round((i / Math.max(1, baseLayers.length - 1)) * (r.layers.length - 1)))];
      return getter(r, targetLayer);
    });

  if (lens === "rank") {
    titleEl.textContent = "Effective Rank Ratio Across Depth";
    subEl.textContent = "Higher = richer subspace; shows whether each regularizer improved internal blocks or only Z";
    const h = drawMultiLineChart(canvas, {
      labels: baseLayers,
      series: visible.map(({ r, idx, color, label }) => ({
        label,
        color,
        dashed: idx === 0,
        values: alignedValues(r, (run, l) => run.geometry?.[l]?.effective_rank_ratio ?? null),
      })),
      yMin: 0,
      yMax: 1,
    });
    bindCanvasInteraction(canvas, h.hitTest, null);
    footEl.textContent = "Uncheck any run card above to isolate a specific pair (e.g. SIGReg vs SVReg).";
  } else if (lens === "twonn") {
    titleEl.textContent = "Non-Linear Intrinsic Dimension (TwoNN, Facco et al.)";
    subEl.textContent = "True local manifold dimension vs linear Effective Rank — catches curled/folded manifolds";
    const h = drawMultiLineChart(canvas, {
      labels: baseLayers,
      series: visible.map(({ r, idx, color, label }) => ({
        label: `${label} (ID)`,
        color,
        dashed: idx === 0,
        values: alignedValues(r, (run, l) => run.geometry?.[l]?.intrinsic_dim_twonn ?? null),
      })),
      autoScale: true,
    });
    bindCanvasInteraction(canvas, h.hitTest, null);
    const folds = visible.map(({ r, label }) => {
      const f = r.final_summary || {};
      return `${label}: Rank ${fmt(f.effective_rank, 1)} / ID ${fmt(f.intrinsic_dim_twonn, 1)} (${fmt(f.folding_ratio, 1)}×)`;
    });
    footEl.textContent = `Final Rank / TwoNN ID (folding ratio) — ${folds.join(" · ")}`;
  } else if (lens === "corr") {
    titleEl.textContent = "Off-Diagonal Correlation RMS (Decorrelation)";
    subEl.textContent = "Lower = less redundant feature dimensions (VICReg / Barlow Twins / SVReg target)";
    const h = drawMultiLineChart(canvas, {
      labels: baseLayers,
      series: visible.map(({ r, idx, color, label }) => ({
        label,
        color,
        dashed: idx === 0,
        values: alignedValues(r, (run, l) => run.geometry?.[l]?.offdiag_corr_rms ?? null),
      })),
      autoScale: true,
    });
    bindCanvasInteraction(canvas, h.hitTest, null);
    footEl.textContent = "0.0 indicates perfectly orthogonal / decorrelated feature channels.";
  } else if (lens === "sigreg") {
    titleEl.textContent = "Empirical SIGReg Characteristic Function |φ̂(t)| (Chen 2026 Eq. 4)";
    subEl.textContent = "Final-layer empirical |φ̂(t)| on LeJEPA grid t ∈ [0, 5] vs target Gaussian exp(−t²/2)";
    const firstCf = visible[0]?.r?.geometry?.[visible[0]?.r?.ref_layer]?.sigreg_cf || {};
    const tLabels = (firstCf.t || []).map((t) => Number(t).toFixed(2));
    const series = [
      { label: "Target exp(−t²/2)", color: "#e2e8f0", dashed: true, width: 1.6, values: firstCf.target || [] },
      ...visible.map(({ r, idx, color, label }) => {
        const g = r.geometry?.[r.ref_layer] || {};
        return {
          label: `${label} (R_N=${fmt(g.sigreg_rn, 2)})`,
          color,
          dashed: idx === 0,
          values: g.sigreg_cf?.empirical || [],
        };
      }),
    ];
    legEl.innerHTML =
      `<span class="leg-item"><i class="swatch" style="border-top:2px dashed #e2e8f0;background:transparent;"></i>Target Gaussian</span>` +
      legEl.innerHTML;
    const h = drawMultiLineChart(canvas, { labels: tLabels, series, yMin: 0, yMax: 1.05 });
    bindCanvasInteraction(canvas, h.hitTest, null);
    const rnParts = visible.map(({ r, label }) => `${label}: ${fmt(r.geometry?.[r.ref_layer]?.sigreg_rn, 2)}`);
    footEl.textContent = `R_N es un diagnóstico específico de SIGReg; compara solo contra la referencia Gaussiana del mismo N,D. ${rnParts.join(" · ")}`;
  } else if (lens === "robust") {
    titleEl.textContent = "Readout Noise Robustness: Score vs σ (Chen 2026 Thm 3 / Fig. 2B)";
    subEl.textContent = "Final-layer readout score under additive noise σ — distinguishes real task signal from fragile microscopic codes";
    const rd = state.compare.robustData;
    if (!rd || !rd.results) {
      drawMultiLineChart(canvas, { labels: [], series: [] });
      footEl.textContent = "Select a target column to sweep readout noise σ across all runs.";
    } else {
      const first = Object.values(rd.results)[0] || {};
      const sigmaLabels = (first.sigmas || []).map((s) => (s === 0 ? "0" : String(s)));
      const series = [
        ...visible.map(({ r, idx, color, label }) => {
          const item = rd.results[r.id] || {};
          return {
            label: `${label} (σ₅₀=${fmt(item.sigma_50, 2)})`,
            color,
            dashed: idx === 0,
            values: item.scores || [],
          };
        }),
        {
          label: "Chance",
          color: "#64748b",
          dashed: true,
          width: 1.2,
          values: sigmaLabels.map(() => first.chance_level ?? 0),
        },
      ];
      const h = drawMultiLineChart(canvas, {
        labels: sigmaLabels,
        series,
        yMin: 0,
        yMax: 1,
        autoScale: first.task === "regression",
      });
      bindCanvasInteraction(canvas, h.hitTest, null);
      const s50 = visible.map(({ r, label }) => {
        const it = rd.results[r.id];
        return `${label} σ₅₀=${fmt(it?.sigma_50, 2)}${it?.fragile ? " (fragile!)" : ""}`;
      });
      footEl.textContent = `Target '${rd.target}' robustness — ${s50.join(" · ")}`;
    }
  } else if (lens === "factors") {
    titleEl.textContent = "Non-Background Variance h-fraction = E[Var(Z | A)] (Lemma 1)";
    subEl.textContent = "Higher h-fraction = less background hijacking by slow factor A across encoder depth";
    const fd = state.compare.factorData;
    if (!fd || !fd.results) {
      drawMultiLineChart(canvas, { labels: [], series: [] });
      footEl.textContent = "Select Background A and Task B columns to compare background hijacking across runs.";
    } else {
      const h = drawMultiLineChart(canvas, {
        labels: baseLayers,
        series: visible.map(({ r, idx, color, label }) => {
          const fr = fd.results[r.id];
          const map = new Map((fr?.layers || []).map((l, i) => [l, fr.h_fraction?.[i] ?? null]));
          return {
            label: `${label} h-frac`,
            color,
            dashed: idx === 0,
            values: baseLayers.map((l) => map.get(l) ?? null),
          };
        }),
        yMin: 0,
        yMax: 1,
      });
      bindCanvasInteraction(canvas, h.hitTest, null);
      const parts = visible.map(({ r, label }) => {
        const fr = fd.results[r.id];
        const last = (fr?.layers?.length || 1) - 1;
        const hf = fr?.h_fraction?.[last];
        const ub = fr?.unique_b?.[last];
        return `${label}: h=${hf != null ? (hf * 100).toFixed(0) + "%" : "—"}${ub != null ? ` (task=${(ub * 100).toFixed(0)}%)` : ""}`;
      });
      footEl.textContent = `Final layer (${fd.factor_a} vs ${fd.factor_b || "residual"}): ${parts.join(" · ")}`;
    }
  } else if (lens === "probes") {
    titleEl.textContent = "Linear Probe Decodability Across All Runs";
    subEl.textContent = "Compares whether each regularizer preserves or improves downstream factor decodability";
    const pd = state.compare.probeData;
    if (!pd || !pd.results) {
      drawMultiLineChart(canvas, { labels: [], series: [] });
      footEl.textContent = "Select a metadata target to compare CV linear probes across all runs.";
    } else {
      const firstProbe = Object.values(pd.results)[0];
      const h = drawMultiLineChart(canvas, {
        labels: baseLayers,
        series: visible.map(({ r, idx, color, label }) => {
          const pr = pd.results[r.id];
          const map = new Map((pr?.layers || []).map((l, i) => [l, pr.linear_scores?.[i] ?? null]));
          return {
            label: `${label} (${pr?.metric || ""})`,
            color,
            dashed: idx === 0,
            values: baseLayers.map((l) => map.get(l) ?? null),
          };
        }),
        yMin: 0,
        yMax: 1,
        autoScale: firstProbe?.task === "regression",
      });
      bindCanvasInteraction(canvas, h.hitTest, null);
      const summaryParts = visible.map(({ r, label }) => `${label}: ${fmt(pd.results[r.id]?.final_score, 3)}`);
      footEl.textContent = `Target '${pd.target}' final score — ${summaryParts.join(" · ")}`;
    }
  } else if (lens === "gradients") {
    titleEl.textContent = "Task vs Regularizer Gradient Conflict Across Depth";
    subEl.textContent = "cos(∇Task, ∇Reg): values below −0.25 signal active war; near 0 is orthogonal (healthy)";
    const series = [
      {
        label: "Orthogonal (0)",
        color: "#64748b",
        dashed: true,
        width: 1.2,
        values: baseLayers.map(() => 0),
      },
      ...visible.map(({ r, idx, color, label }) => ({
        label,
        color,
        dashed: idx === 0,
        values: alignedValues(r, (run, l) => run.gradients?.[l]?.grad_cosine ?? null),
      })),
    ];
    const h = drawMultiLineChart(canvas, {
      labels: baseLayers,
      series,
      yMin: -1,
      yMax: 1,
    });
    bindCanvasInteraction(canvas, h.hitTest, null);
    const parts = visible.map(({ r, label }) => {
      const f = r.final_summary || {};
      const pen = f.reg_penetration != null ? `${(f.reg_penetration * 100).toFixed(0)}% pen` : "no reg";
      return `${label}: min cos ${fmt(f.min_grad_cosine, 2)} (${pen})`;
    });
    footEl.textContent = `Gradient summary — ${parts.join(" · ")} · Open the Flow tab to compare DAGs directly.`;
  } else if (lens === "spectrum") {
    titleEl.textContent = "Final Log-Log Eigenspectrum Overlay";
    subEl.textContent = "Flatter tail = higher spectral capacity & less dimensional collapse (SVReg / SIGReg)";
    drawMultiLogLogSpectrum(canvas, {
      curves: visible.map(({ r, idx, color, label }) => {
        const g = r.geometry?.[r.ref_layer] || {};
        return {
          label,
          color,
          dashed: idx === 0,
          ranks: g.spectrum_ranks || [],
          values: g.spectrum_values || [],
        };
      }),
    });
    bindCanvasInteraction(canvas, () => null, null);
    const alphas = visible.map(({ r, label }) => `${label} α=${fmt(r.geometry?.[r.ref_layer]?.alpha_req, 2)}`);
    footEl.textContent = `Power-law decay: ${alphas.join(" · ")}`;
  }

  // Right card: Head-to-Head Pair Cross-CKA & directional strip
  const pair = d.pair;
  if (pair) {
    const nameX = runLabel(pair.run_a?.id, pair.run_a?.label);
    const nameY = runLabel(pair.run_b?.id, pair.run_b?.label);
    byId("cmp-cka-sub").textContent = `Rows = ${nameX} · Columns = ${nameY}`;
    const cCka = byId("chart-cmp-cka");
    const hCka = drawHeatmap(cCka, {
      rowLabels: pair.layers_a || [],
      colLabels: pair.layers_b || [],
      matrix: pair.cross_cka_matrix || [],
      minVal: 0,
      maxVal: 1,
    });
    bindCanvasInteraction(cCka, hCka.hitTest, null);

    const fin = pair.matched?.[pair.matched.length - 1];
    const strip = byId("cmp-pair-strip");
    strip.innerHTML = "";
    const al = pair.alignment || {};
    const chance1 = al.chance?.top1;
    const tiles = [
      ["Final Cross-CKA", fmt(fin?.cross?.unbiased_cka, 3)],
      [`R² (${nameX}→${nameY})`, fmt(fin?.cross?.r2_a_to_b, 2)],
      [`R² (${nameY}→${nameX})`, fmt(fin?.cross?.r2_b_to_a, 2)],
      ["kNN overlap", fmt(fin?.cross?.knn_overlap, 2)],
      [
        `Procrustes top-1, held-out${al.grouped ? " episodes" : ""}${chance1 != null ? ` (chance ${fmt(chance1, 3)})` : ""}`,
        fmt(al.top1, 2),
      ],
      ["Isometry gap (ridge − rotation)", fmt(al.isometry_gap_top1, 2)],
    ];
    if (al.state_err_top1 != null) tiles.push(["State error @top-1 (0 best · 1 random)", fmt(al.state_err_top1, 2)]);
    tiles.forEach(([k, v]) => {
      const el = document.createElement("div");
      el.className = "pair-mini";
      el.innerHTML = `<div class="pair-mini-label">${k}</div><div class="pair-mini-val mono">${v}</div>`;
      strip.appendChild(el);
    });
    const verdicts = pair.verdicts || [];
    byId("cmp-pair-verdict").textContent = verdicts.length
      ? verdicts.map((v) => v.title).join(" · ")
      : `${nameX} vs ${nameY}: compare any pair using the dropdowns above.`;
  }
}

/* ==================== FLOW GRAPH WORKSPACE ==================== */

function summarizeFlowChips(summary) {
  if (!summary) return [];
  const chips = [];
  const grads = summary.gradients || {};
  const layers = summary.layers || [];
  const cosVals = layers
    .map((l) => grads[l]?.grad_cosine)
    .filter((v) => typeof v === "number" && Number.isFinite(v));

  if (cosVals.length) {
    const minCos = Math.min(...cosVals);
    const cls = minCos <= -0.45 ? "alert" : minCos <= -0.25 ? "warn" : "ok";
    chips.push({ text: `min cos ${fmt(minCos, 2)}`, cls });
  }

  // Backbone regularizer penetration
  const regActive = layers
    .map((l) => [l, grads[l]?.reg_grad_norm ?? 0])
    .filter(([, n]) => n > 1e-9);
  if (regActive.length >= 2) {
    const [headName, headNorm] = regActive[regActive.length - 1];
    const headIdx = layers.indexOf(headName);
    const earlier = regActive
      .slice(0, -1)
      .filter(([l]) => layers.indexOf(l) < headIdx && (grads[l]?.task_grad_norm ?? 0) > 1e-9)
      .map(([, n]) => n);
    if (earlier.length && headNorm > 1e-9) {
      const sorted = [...earlier].sort((a, b) => a - b);
      const med = sorted[Math.floor(sorted.length / 2)];
      const pen = med / headNorm;
      const cls = pen < 0.06 ? "warn" : "ok";
      chips.push({ text: `penetration ${(pen * 100).toFixed(0)}%`, cls });
    }
  } else if (Object.keys(grads).length) {
    chips.push({ text: "no reg grad", cls: "" });
  }

  const gAnoms = (summary.anomalies || []).filter((a) =>
    ["grad_conflict", "cosmetic_regularizer", "task_drowning"].includes(a.kind)
  );
  if (gAnoms.length) {
    chips.push({
      text: `${gAnoms.length} grad finding${gAnoms.length === 1 ? "" : "s"}`,
      cls: gAnoms.some((a) => a.severity === "alert") ? "alert" : "warn",
    });
  }
  return chips;
}

function renderFlowChips(el, chips) {
  el.innerHTML = "";
  chips.forEach((c) => {
    const span = document.createElement("span");
    span.className = `flow-chip${c.cls ? " " + c.cls : ""}`;
    span.textContent = c.text;
    el.appendChild(span);
  });
}

async function loadFlowRunB() {
  const allRuns = state.run?.runs || [];
  if (!state.flow.split || allRuns.length < 2) {
    state.flow.summaryB = null;
    return;
  }
  const runId = state.flow.runBId || allRuns.find((r) => r.id !== state.activeRunId)?.id || allRuns[1]?.id;
  if (!runId) return;
  state.flow.runBId = runId;
  const entry = allRuns.find((r) => r.id === runId);
  const avail = entry?.steps || [];
  if (!avail.length) return;
  const targetStep = avail.includes(state.step) ? state.step : avail[avail.length - 1];
  const seq = ++state.flow.seqB;
  try {
    const sum = await api(`/api/step/${targetStep}?run_id=${encodeURIComponent(runId)}`);
    if (seq !== state.flow.seqB) return;
    state.flow.summaryB = sum;
    if (state.mode === "flow") renderFlowView();
  } catch (err) {
    console.error(err);
  }
}

function renderFlowInspector() {
  const s = state.summary;
  const layer = state.activeLayer;
  if (!s || !layer) return;

  const hs = s.hook_stats?.[layer] || {};
  const gm = s.geometry?.[layer] || {};
  const dir = s.directional_vs_ref?.[layer] || {};
  const gs = s.gradients?.[layer] || null;
  const gMeta = s.grad_meta || {};
  const hasAnyGrad = Object.keys(s.gradients || {}).length > 0;

  byId("flow-node-title").textContent = layer;
  const shapeTxt = Array.isArray(hs.raw_shape) ? `[${hs.raw_shape.join("×")}]` : `[${gm.dim ?? "?"}]`;
  const pTxt = hs.params ? ` · ${fmtParams(hs.params)}` : "";
  byId("flow-node-meta").textContent = `${hs.module_type || "layer"} · ${shapeTxt}${pTxt}`;

  const gradSec = byId("flow-grad-section");
  const noGradHint = byId("flow-no-grad-hint");
  if (hasAnyGrad && gs) {
    gradSec.hidden = false;
    noGradHint.hidden = true;
    const cls = classifyGradientNode(gs);
    const pill = byId("flow-verdict-pill");
    pill.textContent = cls.label;
    pill.style.color = cls.color;
    pill.style.borderColor = cls.color;
    renderVectorDial(byId("flow-vector-dial"), gs, gMeta);

    const rows = [
      ["Cosine cos(∇T, ∇R)", fmt(gs.grad_cosine, 3)],
      ["Reg / Task ratio (ρ)", gs.reg_to_task_ratio != null ? `${fmt(gs.reg_to_task_ratio, 3)}×` : "—"],
      ["Energy cancelled", gs.cancel_ratio != null ? `${(gs.cancel_ratio * 100).toFixed(1)}%` : "—"],
      ["Conflicting samples", gs.conflict_fraction != null ? `${(gs.conflict_fraction * 100).toFixed(0)}%` : "—"],
      [`||∇ ${gMeta.task_label || "Task"}||₂`, fmt(gs.task_grad_norm, 4)],
      [`||∇ ${gMeta.reg_label || "Reg"}||₂`, fmt(gs.reg_grad_norm, 4)],
    ];
    const box = byId("flow-grad-rows");
    box.innerHTML = "";
    rows.forEach(([k, v]) => {
      const div = document.createElement("div");
      div.className = "meta-row";
      div.innerHTML = `<span class="muted">${k}</span><span class="mono">${v}</span>`;
      box.appendChild(div);
    });
  } else {
    gradSec.hidden = true;
    noGradHint.hidden = false;
  }

  // Mini step-evolution sparkline for the selected block
  const evo = state.evolution;
  const evoSec = byId("flow-evo-section");
  const steps = evo?.steps || [];
  const layerIdx = (evo?.layers || []).indexOf(layer);
  if (steps.length >= 2 && layerIdx >= 0) {
    evoSec.hidden = false;
    const lens = state.flow.lens === "gradients" && !hasAnyGrad ? "geometry" : state.flow.lens;
    let series = [];
    let yMin = 0;
    let yMax = 1;
    let autoScale = false;
    if (lens === "gradients") {
      byId("flow-spark-label").textContent = `Grad Cosine Across Steps (${layer})`;
      series = [
        { label: "0.0", color: "#64748b", dashed: true, width: 1, values: steps.map(() => 0) },
        {
          label: "cos",
          color: "#f43f5e",
          values: (evo.metrics?.grad_cosine || []).map((row) => row?.[layerIdx] ?? null),
        },
      ];
      yMin = -1;
      yMax = 1;
    } else if (lens === "geometry") {
      byId("flow-spark-label").textContent = `Rank Ratio Across Steps (${layer})`;
      series = [
        {
          label: "rank ratio",
          color: "#60a5fa",
          values: (evo.metrics?.effective_rank_ratio || []).map((row) => row?.[layerIdx] ?? null),
        },
      ];
    } else {
      byId("flow-spark-label").textContent = `Hidden Variance Across Steps (${layer})`;
      series = [
        {
          label: "hidden %",
          color: "#f97316",
          values: (evo.metrics?.hidden_variance_fraction || []).map((row) => row?.[layerIdx] ?? null),
        },
      ];
    }
    const activeRow = steps.indexOf(state.step);
    requestAnimationFrame(() =>
      drawMultiLineChart(byId("chart-flow-spark"), {
        labels: steps.map(String),
        series,
        activeIndex: activeRow,
        yMin,
        yMax,
        autoScale,
      })
    );
  } else {
    evoSec.hidden = true;
  }

  // Block geometry snapshot
  const geomBox = byId("flow-geom-rows");
  geomBox.innerHTML = "";
  const geomRows = [
    ["Effective Rank", `${fmt(gm.effective_rank, 1)} (${Math.round((gm.effective_rank_ratio || 0) * 100)}%)`],
    ["Centered Energy (CEF)", gm.zero_variance ? "0 (constant)" : fmt(gm.centered_energy_fraction, 3)],
    [
      "Pre-BN std (med / min)",
      hs.pre_bn_std_median != null
        ? `${fmt(hs.pre_bn_std_median, 3)} / ${fmt(hs.pre_bn_std_min, 3)}`
        : "—",
    ],
    ["TwoNN Intrinsic Dim", fmt(gm.intrinsic_dim_twonn, 2)],
    ["Manifold Folding", gm.folding_ratio != null ? `${fmt(gm.folding_ratio, 2)}×` : "—"],
    ["Hidden vs Final", dir.hidden_variance_fraction != null ? `${(dir.hidden_variance_fraction * 100).toFixed(1)}%` : "—"],
    ["Residual ||Δ||/||x||", fmt(hs.residual_update_ratio, 3)],
  ];
  geomRows.forEach(([k, v]) => {
    const div = document.createElement("div");
    div.className = "meta-row";
    div.innerHTML = `<span class="muted">${k}</span><span class="mono">${v}</span>`;
    geomBox.appendChild(div);
  });

  // Findings touching this block
  const anoms = (s.anomalies || []).filter((a) => (a.layers || []).includes(layer));
  const aWrap = byId("flow-anoms-wrap");
  const aList = byId("flow-anoms-list");
  if (anoms.length) {
    aWrap.hidden = false;
    aList.innerHTML = "";
    anoms.forEach((a) => {
      const div = document.createElement("div");
      div.className = `flow-anom-pill ${a.severity || ""}`;
      div.textContent = a.title;
      aList.appendChild(div);
    });
  } else {
    aWrap.hidden = true;
  }
}

function renderFlowView() {
  if (state.mode !== "flow" || !state.summary) return;
  const s = state.summary;
  const allRuns = state.run?.runs || [];
  const hasGrads = Object.keys(s.gradients || {}).length > 0;
  const effectiveLens = state.flow.lens === "gradients" && !hasGrads ? "geometry" : state.flow.lens;

  // Legend
  const legEl = byId("flow-legend");
  if (effectiveLens === "gradients") {
    legEl.innerHTML = [
      `<span class="leg-item"><i class="swatch" style="background:#38bdf8;height:4px"></i>∇Task</span>`,
      `<span class="leg-item"><i class="swatch" style="background:#f97316;height:4px"></i>∇Reg (width = norm)</span>`,
      `<span class="leg-item"><i class="swatch" style="background:#f43f5e;height:4px"></i>Conflict (cos &lt; −0.25)</span>`,
      `<span class="leg-item"><i class="swatch" style="border-top:2px dashed #64748b;background:transparent"></i>Skip</span>`,
    ].join("");
  } else if (effectiveLens === "geometry") {
    legEl.innerHTML = [
      `<span class="leg-item"><i class="swatch" style="background:#34d399;height:4px"></i>High Rank %</span>`,
      `<span class="leg-item"><i class="swatch" style="background:#f97316;height:4px"></i>Manifold Folding</span>`,
      `<span class="leg-item"><i class="swatch" style="background:#f43f5e;height:4px"></i>Collapse / Sink</span>`,
    ].join("");
  } else {
    legEl.innerHTML = [
      `<span class="leg-item"><i class="swatch" style="background:#f97316;height:4px"></i>High Hidden % vs Z</span>`,
      `<span class="leg-item"><i class="swatch" style="background:#34d399;height:4px"></i>Retained in Z</span>`,
    ].join("");
  }

  // Primary panel A
  const idxA = Math.max(0, allRuns.findIndex((r) => r.id === state.activeRunId));
  byId("flow-dot-a").style.background = allRuns.length >= 2 ? runColor(idxA) : "#38bdf8";
  byId("flow-title-a").textContent = `${runLabel(state.activeRunId, state.run?.label || state.run?.name)} · step ${state.step}`;
  renderFlowChips(byId("flow-chips-a"), summarizeFlowChips(s));

  renderFlowGraph(byId("flow-svg-a"), {
    summary: s,
    lens: state.flow.lens,
    activeLayer: state.activeLayer,
    compact: state.flow.split,
    onSelectLayer: (ln) => selectLayer(ln),
    onHover: (evt, html) => showTooltip(evt, html),
  });

  // Secondary panel B (Split 2 mode)
  const panelB = byId("flow-panel-b");
  const runBSel = byId("flow-run-b");
  runBSel.hidden = !state.flow.split || allRuns.length < 2;
  if (state.flow.split && allRuns.length >= 2) {
    panelB.hidden = false;
    if (state.flow.summaryB) {
      const idxB = Math.max(0, allRuns.findIndex((r) => r.id === state.flow.runBId));
      const entryB = allRuns[idxB];
      byId("flow-dot-b").style.background = runColor(idxB);
      byId("flow-title-b").textContent = `${runLabel(state.flow.runBId, entryB?.label || state.flow.runBId)} · step ${state.flow.summaryB.step}`;
      renderFlowChips(byId("flow-chips-b"), summarizeFlowChips(state.flow.summaryB));
      renderFlowGraph(byId("flow-svg-b"), {
        summary: state.flow.summaryB,
        lens: state.flow.lens,
        activeLayer: state.activeLayer,
        compact: true,
        onSelectLayer: (ln) => {
          if ((s.layers || []).includes(ln)) selectLayer(ln);
        },
        onHover: (evt, html) => showTooltip(evt, html),
      });
    } else {
      loadFlowRunB();
    }
  } else {
    panelB.hidden = true;
  }

  // Training Step Scrubber dock
  const steps = state.run?.steps || [];
  const dock = byId("flow-step-dock");
  if (steps.length >= 2) {
    dock.hidden = false;
    const sIdx = Math.max(0, steps.indexOf(state.step));
    const slider = byId("flow-step-slider");
    slider.max = String(steps.length - 1);
    slider.value = String(sIdx);
    byId("flow-step-label").textContent = `step ${state.step}`;
    byId("flow-step-count").textContent = `${sIdx + 1}/${steps.length}`;
  } else {
    dock.hidden = true;
  }

  renderFlowInspector();
}

/* ==================== ATTENTION WORKSPACE ==================== */

const ATTENTION_HEAD_COLORS = ["#f97316", "#38bdf8", "#a78bfa", "#34d399", "#f43f5e"];

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function attentionAvailableLayers() {
  return Object.keys(state.summary?.attention_layers || {});
}

function attentionHeadLabel(head) {
  return head === null || head === undefined ? "Todas" : `h${head}`;
}

function renderAttentionHeadTabs(heads) {
  const box = byId("attention-head-tabs");
  if (!box) return;
  if (state.attention.head !== null && state.attention.head >= heads) {
    state.attention.head = null;
  }
  box.innerHTML = "";
  const add = (val, label) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "attention-head-btn";
    btn.dataset.head = val === null ? "" : String(val);
    btn.textContent = label;
    btn.classList.toggle("active", state.attention.head === val);
    btn.addEventListener("click", () => {
      state.attention.head = val;
      renderAttentionHeadTabs(heads);
      drawAttentionPayload();
    });
    box.appendChild(btn);
  };
  add(null, "Todas");
  for (let h = 0; h < heads; h += 1) add(h, `h${h}`);
}

function renderAttentionTables(data, layer) {
  const hs = data.head_stats || {};
  const heads = Math.max(1, Number(data.heads) || 0);
  const arrVal = (arr, h) => (Array.isArray(arr) && arr[h] != null ? fmt(arr[h], 3) : "—");
  const entropy = hs.entropy_norm || [];
  const q0 = hs.query0_entropy_norm || [];
  const prefix = hs.prefix_mass || [];
  const dist = hs.distance_norm || [];
  let html = `<div class="attention-section-label">Bloque ${escapeHtml(layer)} · medias del canary</div>`;
  if (!Object.keys(hs).length) {
    html += `<div class="attention-empty-inline">Sin estadísticas agregadas guardadas para este bloque.</div>`;
  } else {
    html += `<table class="attention-table"><thead><tr><th>Cabeza</th><th>Entropía</th><th>Entropía CLS</th><th>Prefijo</th><th>Distancia</th></tr></thead><tbody>`;
    for (let h = 0; h < heads; h += 1) {
      html += `<tr><td>h${h}</td><td>${arrVal(entropy, h)}</td><td>${arrVal(q0, h)}</td><td>${arrVal(prefix, h)}</td><td>${arrVal(dist, h)}</td></tr>`;
    }
    html += `</tbody></table>`;
    html += `<div class="meta-row"><span class="muted">Redundancia entre cabezas</span><span class="mono">${fmt(hs.redundancy, 3)}</span></div>`;
  }
  byId("attention-head-table").innerHTML = html;

  const objs = data.mask_enrichment?.objects || {};
  let maskHtml = `<div class="attention-section-label">Atención del CLS sobre objetos</div>`;
  if (!Object.keys(objs).length) {
    maskHtml += `<div class="attention-empty-inline">Sin máscaras de objeto en este run (no se calcula enriquecimiento).</div>`;
  } else {
    maskHtml += `<table class="attention-table"><thead><tr><th>Objeto</th><th>Mejor cabeza</th><th>Enriquecimiento [95% CI]</th><th>Media</th></tr></thead><tbody>`;
    for (const [name, info] of Object.entries(objs)) {
      if (info?.best_head == null) continue;
      const b = info.best_head;
      const lo = info.enrichment_ci_low?.[b];
      const hi = info.enrichment_ci_high?.[b];
      maskHtml += `<tr><td>${escapeHtml(name)}</td><td>h${b}</td><td>${fmt(info.best_enrichment, 2)} [${fmt(lo, 2)}, ${fmt(hi, 2)}]</td><td>${fmt(info.mean_enrichment, 2)}</td></tr>`;
    }
    maskHtml += `</tbody></table>`;
  }
  byId("attention-masks-table").innerHTML = maskHtml;
}

function drawAttentionBlockChart() {
  const canvas = byId("chart-attention-blocks");
  if (!canvas) return;
  const att = state.summary?.attention_layers || {};
  const layers = attentionAvailableLayers();
  const labels = layers.map((l) => l.split(".").slice(-2).join("."));
  let maxHeads = 0;
  for (const l of layers) {
    maxHeads = Math.max(maxHeads, Number(att[l]?.head_stats?.num_heads || 0));
  }
  const series = [];
  for (let h = 0; h < maxHeads; h += 1) {
    const values = layers.map((l) => {
      const hs = att[l]?.head_stats || {};
      const valuesH = hs.query0_entropy_norm || hs.entropy_norm || [];
      return valuesH[h] ?? null;
    });
    if (values.some((v) => v != null)) {
      series.push({
        label: `h${h} · entropía CLS`,
        color: ATTENTION_HEAD_COLORS[h % ATTENTION_HEAD_COLORS.length],
        values,
      });
    }
  }
  if (!labels.length || !series.length) {
    drawMultiLineChart(canvas, { labels: [], series: [] });
    return;
  }
  const h = drawMultiLineChart(canvas, {
    labels,
    series,
    activeIndex: layers.indexOf(state.attention.layer),
    yMin: 0,
    yMax: 1,
  });
  bindCanvasInteraction(canvas, h.hitTest, (hit) => {
    if (!hit) return;
    const layer = layers[hit.index];
    if (layer && layer !== state.attention.layer) {
      state.attention.layer = layer;
      byId("attention-layer").value = layer;
      state.attention.data = null;
      renderAttentionView();
    }
  });
}

function redrawAttentionOverlay() {
  const data = state.attention.data;
  if (!data) return;
  drawAttentionOverlay(byId("chart-attention-overlay"), {
    image: state.attention.image,
    maps: data.maps || [],
    grid: data.layout?.grid || [16, 16],
    head: state.attention.head,
    alpha: Number(byId("attention-alpha")?.value || 0.6),
  });
}

function loadAttentionImage(row) {
  if (!state.run?.has_images) return Promise.resolve({ image: null, key: null });
  const key = `${state.activeRunId}:${row}`;
  const cache = state.attention.thumbCache || (state.attention.thumbCache = {});
  const entry = cache[key];
  if (entry?.promise) return entry.promise;
  if (entry) return Promise.resolve(entry);
  const promise = new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const result = { image: img, key };
      cache[key] = result;
      resolve(result);
    };
    img.onerror = () => resolve({ image: null, key });
    img.src = runQuery(`/api/thumb/${row}`);
  });
  cache[key] = { promise };
  return promise;
}

async function drawAttentionPayload() {
  const data = state.attention.data;
  if (!data) return;
  const seq = state.attention.seq;
  const heads = Math.max(1, Number(data.heads) || 0);
  renderAttentionHeadTabs(heads);
  renderAttentionTables(data, data.layer);
  drawAttentionBlockChart();
  const grid = data.layout?.grid || [16, 16];
  const expectedKey = `${state.activeRunId}:${data.row}`;
  const loaded = await loadAttentionImage(data.row);
  if (seq !== state.attention.seq || state.attention.data !== data) return;
  if (loaded.key !== expectedKey) return;
  state.attention.image = loaded.image;
  state.attention.imageKey = loaded.key;
  redrawAttentionOverlay();
  state.attention.headHits = drawHeadGrid(byId("chart-attention-heads"), {
    maps: data.maps || [],
    grid,
    selected: state.attention.head,
  });
  byId("attention-overlay-sub").textContent =
    `Mapa ${grid[0]}×${grid[1]} de atención a patches (${attentionHeadLabel(state.attention.head)})`;
  const pref = (data.prefix_mass || []).map((v, h) => `h${h} ${fmt(v, 2)}`).join(" · ") || "—";
  byId("attention-overlay-foot").textContent =
    `Muestra ${data.row} · ${attentionHeadLabel(state.attention.head)} · prefijo (${data.layout?.num_prefix ?? 0}) + ${grid[0]}×${grid[1]} patches · masa en prefijo CLS: ${pref}`;
}

async function renderAttentionView({ forceFetch = false } = {}) {
  if (state.mode !== "attention") return;
  const layers = attentionAvailableLayers();
  const empty = byId("attention-empty");
  const content = byId("attention-content");
  if (!empty || !content) return;
  if (!layers.length) {
    state.attention.seq += 1;
    content.hidden = true;
    empty.hidden = false;
    byId("attention-empty-text").textContent =
      "Este step no tiene mapas de atención guardados. Usa LatentProbe(capture_attention=True) y cambia a un step con captura.";
    byId("attention-meta").textContent = "";
    byId("attention-head-table").innerHTML = "";
    byId("attention-masks-table").innerHTML = "";
    drawMultiLineChart(byId("chart-attention-blocks"), { labels: [], series: [] });
    return;
  }
  const layerSel = byId("attention-layer");
  if ((state.attention.layerOptions || []).join("|") !== layers.join("|")) {
    layerSel.innerHTML = "";
    layers.forEach((layer) => {
      const opt = document.createElement("option");
      opt.value = layer;
      opt.textContent = layer;
      layerSel.appendChild(opt);
    });
    state.attention.layerOptions = layers.slice();
  }
  if (!state.attention.layer || !layers.includes(state.attention.layer)) {
    state.attention.layer = layers[layers.length - 1];
  }
  layerSel.value = state.attention.layer;
  const n = Number(state.summary?.num_samples || state.run?.num_samples || 0);
  if (n <= 0) {
    state.attention.seq += 1;
    content.hidden = true;
    empty.hidden = false;
    byId("attention-empty-text").textContent = "El RunStore no reporta muestras para este step.";
    return;
  }
  state.attention.row = Math.max(0, Math.min(n - 1, Number(state.attention.row) || 0));
  state.selectedRow = state.attention.row;
  const rowInput = byId("attention-row");
  rowInput.max = String(n - 1);
  rowInput.value = String(state.attention.row);
  byId("attention-row-total").textContent = `/ ${n - 1}`;
  byId("btn-attn-prev").disabled = state.attention.row <= 0;
  byId("btn-attn-next").disabled = state.attention.row >= n - 1;
  byId("attention-meta").textContent =
    `Run ${state.run?.label || state.run?.name || "—"} · step ${state.step} · bloque ${state.attention.layer} · ${layers.length} bloques con atención`;
  empty.hidden = true;
  content.hidden = false;

  const cur = state.attention.data;
  const needFetch =
    forceFetch || !cur || cur.run_id !== state.activeRunId || cur.step !== state.step ||
    cur.layer !== state.attention.layer || cur.row !== state.attention.row;
  if (!needFetch) {
    await drawAttentionPayload();
    return;
  }
  state.attention.image = null;
  state.attention.imageKey = null;
  const seq = ++state.attention.seq;
  const loader = byId("attention-loader");
  if (loader) loader.hidden = false;
  try {
    const data = await api("/api/attention", {
      method: "POST",
      body: {
        run_id: state.activeRunId,
        step: state.step,
        layer: state.attention.layer,
        row: state.attention.row,
      },
    });
    if (seq !== state.attention.seq || state.mode !== "attention") return;
    state.attention.data = data;
    await drawAttentionPayload();
  } catch (err) {
    if (seq !== state.attention.seq || state.mode !== "attention") return;
    content.hidden = true;
    empty.hidden = false;
    byId("attention-empty-text").textContent = `No se pudo cargar la atención: ${err.message}`;
  } finally {
    if (seq === state.attention.seq && loader) loader.hidden = true;
  }
}

/* ==================== NAVIGATION & LOADING ==================== */

function setMode(mode) {
  if (mode !== "flow" && state.flow.playTimer) {
    clearInterval(state.flow.playTimer);
    state.flow.playTimer = null;
    byId("btn-play-flow").textContent = "▶";
  }
  if (mode !== "explore") stopTrajectoryPlayback();
  if (mode !== "planning") planningCtrl.stop();
  if (mode === "attention" && state.selectedRow !== null) {
    state.attention.row = state.selectedRow;
  }
  state.mode = mode;
  byId("view-hidden").hidden = mode !== "hidden";
  byId("view-flow").hidden = mode !== "flow";
  byId("view-explore").hidden = mode !== "explore";
  byId("view-attention").hidden = mode !== "attention";
  byId("view-training").hidden = mode !== "training";
  byId("view-planning").hidden = mode !== "planning";
  byId("view-compare").hidden = mode !== "compare";

  for (const [id, m] of [
    ["tab-hidden", "hidden"],
    ["tab-flow", "flow"],
    ["tab-explore", "explore"],
    ["tab-attention", "attention"],
    ["tab-training", "training"],
    ["tab-planning", "planning"],
    ["tab-compare", "compare"],
  ]) {
    const btn = byId(id);
    if (!btn) continue;
    btn.classList.toggle("active", m === mode);
    btn.setAttribute("aria-selected", String(m === mode));
  }

  if (mode === "hidden") {
    requestAnimationFrame(() => renderOverviewCharts());
  } else if (mode === "flow") {
    requestAnimationFrame(() => renderFlowView());
  } else if (mode === "explore") {
    requestAnimationFrame(() => {
      if (!viewer) {
        viewer = createViewer(byId("viewer-canvas"), {
          onPointClick: (row) => {
            if (state.traj.active && jumpTrajectoryToRow(row, { inspect: false })) {
              stopTrajectoryPlayback();
              renderTrajectory();
            } else {
              inspectSample(row);
            }
          },
        });
      } else {
        viewer.resize();
      }
      if (!state.projData || state.projData.step !== state.step) {
        fetchProjections();
      } else {
        renderScatterForActiveLayer();
      }
    });
  } else if (mode === "attention") {
    requestAnimationFrame(() => renderAttentionView());
  } else if (mode === "training") {
    requestAnimationFrame(() => renderTrainingView());
  } else if (mode === "planning") {
    requestAnimationFrame(() => planningCtrl.activate());
  } else if (mode === "compare") {
    if (!state.compare.data) {
      fetchCompareRuns();
    } else {
      requestAnimationFrame(() => renderCompareView());
    }
  }
}

function setLens(lens) {
  state.lens = lens;
  document.querySelectorAll(".lens-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.lens === lens);
  });
  if (lens === "probe" && state.probeTarget && (!state.probeResult || state.probeResult.step !== state.step || state.probeResult.target !== state.probeTarget)) {
    runProbe(state.probeTarget);
  } else if (lens === "robust" && state.probeTarget && (!state.robustResult || state.robustResult.step !== state.step || state.robustResult.target !== state.probeTarget)) {
    runRobustness(state.probeTarget);
  } else if (lens === "factors" && state.factorA && (!state.factorResult || state.factorResult.step !== state.step || state.factorResult.factor_a !== state.factorA || (state.factorResult.factor_b || "") !== (state.factorB || ""))) {
    runFactors(state.factorA, state.factorB);
  }
  renderOverviewCharts();
}

async function loadStep(step) {
  state.step = Number(step);
  byId("step-select").value = String(state.step);
  state.summary = await api(runQuery(`/api/step/${state.step}`));
  state.projData = null;
  state.attention.data = null;
  state.attention.seq += 1;

  const layers = state.summary.layers || [];
  const ref = state.summary.ref_layer;
  if (!state.activeLayer || !layers.includes(state.activeLayer)) {
    if (typeof state.prevLayerFrac === "number" && layers.length) {
      const idx = Math.min(
        layers.length - 1,
        Math.max(0, Math.round(state.prevLayerFrac * (layers.length - 1)))
      );
      state.activeLayer = layers[idx];
    } else {
      let best = layers[Math.max(0, layers.length - 2)] || layers[0];
      let bestHidden = -1;
      for (const l of layers) {
        if (l === ref) continue;
        const hv = state.summary.directional_vs_ref?.[l]?.hidden_variance_fraction ?? -1;
        if (hv > bestHidden) {
          bestHidden = hv;
          best = l;
        }
      }
      state.activeLayer = best;
    }
  }
  state.prevLayerFrac = null;

  const mInfo = state.run?.model || {};
  const mParts = [mInfo.class || "arrays"];
  if (mInfo.total_params) mParts.push(fmtParams(mInfo.total_params));
  byId("hidden-subtitle").textContent =
    `${mParts.join(" · ")} · step ${state.step} · ${state.summary.num_samples} samples · ${layers.length} layers`;

  const slider = byId("depth-slider");
  slider.max = String(Math.max(0, layers.length - 1));
  const activeIdx = Math.max(0, layers.indexOf(state.activeLayer));
  slider.value = String(activeIdx);
  byId("depth-label").textContent = state.activeLayer;
  byId("depth-count").textContent = `${activeIdx + 1}/${layers.length}`;

  for (const id of ["cmp-a", "cmp-b"]) {
    const sel = byId(id);
    sel.innerHTML = "";
    layers.forEach((l) => {
      const opt = document.createElement("option");
      opt.value = l;
      opt.textContent = l;
      sel.appendChild(opt);
    });
  }
  const pairA = layers.includes(state.comparePair.a) ? state.comparePair.a : state.activeLayer;
  const pairB = layers.includes(state.comparePair.b) ? state.comparePair.b : ref;

  renderDiagnosis();
  renderLayerRail();
  renderKPIs();
  renderHookHealth();
  if (state.mode === "hidden") requestAnimationFrame(() => renderOverviewCharts());
  setComparePair(pairA, pairB);
  if (state.probeTarget && state.lens === "probe") runProbe(state.probeTarget);
  if (state.probeTarget && state.lens === "robust") runRobustness(state.probeTarget);
  if (state.factorA && state.lens === "factors") runFactors(state.factorA, state.factorB);
  if (state.mode === "explore") fetchProjections();
  if (state.mode === "attention") requestAnimationFrame(() => renderAttentionView());
  if (state.mode === "training") requestAnimationFrame(() => renderTrainingView());
  if (state.mode === "flow") {
    if (state.flow.split) loadFlowRunB();
    requestAnimationFrame(() => renderFlowView());
  }
}

async function refreshRun({ jumpToLatest = false, forceReloadStep = false } = {}) {
  byId("refresh-spinner").hidden = false;
  try {
    const prevSteps = state.run?.steps || [];
    state.run = await api(runQuery("/api/run"));
    if (!state.run.runs?.length && state.run.has_planning) {
      byId("run-name").textContent = "Planning Observatory";
      for (const tid of ["tab-hidden", "tab-flow", "tab-explore", "tab-attention", "tab-training", "tab-compare"]) {
        const el = byId(tid);
        if (el) el.hidden = true;
      }
      byId("step-select").closest(".field-inline").hidden = true;
      byId("btn-report").hidden = true;
      byId("btn-refresh").hidden = true;
      const livePill = byId("auto-poll")?.closest(".live-pill");
      if (livePill) livePill.hidden = true;
      setMode("planning");
      return;
    }
    state.activeRunId = state.run.run_id || state.activeRunId;
    state.evolution = await api(runQuery("/api/evolution"));
    const allRuns = state.run.runs || [];
    const activeLbl = state.run.label || state.run.name;
    const modelCls = state.run.model?.class || "arrays";
    byId("run-name").textContent =
      allRuns.length >= 2
        ? `${allRuns.length} runs · ${modelCls}`
        : `${activeLbl} · ${modelCls}`;

    // Multi-run switcher in topbar for Overview/Explore/Training
    const runWrap = byId("active-run-wrap");
    const runSel = byId("active-run-select");
    if (allRuns.length >= 2) {
      runWrap.hidden = false;
      runSel.innerHTML = "";
      allRuns.forEach((r) => {
        const o = document.createElement("option");
        o.value = r.id;
        o.textContent = runLabel(r.id, r.label);
        runSel.appendChild(o);
      });
      runSel.value = state.activeRunId || allRuns[0].id;
    } else {
      runWrap.hidden = true;
    }

    const stepSel = byId("step-select");
    stepSel.innerHTML = "";
    (state.run.steps || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = String(s);
      opt.textContent = `step ${s}`;
      stepSel.appendChild(opt);
    });

    const cols = state.run.metadata_columns || [];
    const probeSel = byId("probe-target");
    const prevProbe = probeSel.value;
    probeSel.innerHTML = "";
    if (!cols.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "(no metadata)";
      probeSel.appendChild(opt);
    } else {
      cols.forEach((col) => {
        const opt = document.createElement("option");
        opt.value = col;
        opt.textContent = col;
        probeSel.appendChild(opt);
      });
      probeSel.value = cols.includes(prevProbe) ? prevProbe : cols[0];
      state.probeTarget = probeSel.value;
    }

    // Populate Background A / Task B factor selectors for Overview & Compare
    const fillFactorPair = (selA, selB, curA, curB) => {
      selA.innerHTML = "";
      selB.innerHTML = "";
      if (!cols.length) return [curA, curB];
      cols.forEach((col) => {
        const oa = document.createElement("option");
        oa.value = col;
        oa.textContent = col;
        selA.appendChild(oa);
      });
      const noneOpt = document.createElement("option");
      noneOpt.value = "";
      noneOpt.textContent = "(none)";
      selB.appendChild(noneOpt);
      cols.forEach((col) => {
        const ob = document.createElement("option");
        ob.value = col;
        ob.textContent = col;
        selB.appendChild(ob);
      });
      const chosenA = cols.includes(curA) ? curA : cols[0];
      const defaultB = cols.length > 1 ? cols.find((c) => c !== chosenA) || "" : "";
      const chosenB = curB && cols.includes(curB) ? curB : defaultB;
      selA.value = chosenA;
      selB.value = chosenB;
      return [chosenA, chosenB];
    };
    [state.factorA, state.factorB] = fillFactorPair(
      byId("factor-a-sel"),
      byId("factor-b-sel"),
      state.factorA,
      state.factorB
    );
    [state.compare.factorA, state.compare.factorB] = fillFactorPair(
      byId("cmp-factor-a"),
      byId("cmp-factor-b"),
      state.compare.factorA,
      state.compare.factorB
    );

    const colorOptions = [
      ["hidden_error", "Hidden error (Z→L)"],
      ["distortion", "kNN distortion vs Z"],
      ["norm", "True high-D ||x||₂"],
    ];
    for (const c of cols) {
      const sampleVal = state.run.metadata?.[c]?.[0];
      if (Array.isArray(sampleVal) && sampleVal.length > 0) {
        sampleVal.forEach((_, idx) => {
          colorOptions.push([`${c}::${idx}`, `meta: ${c}[${idx}]`]);
        });
      } else {
        colorOptions.push([c, `meta: ${c}`]);
      }
    }
    const colorSel = byId("color-by");
    const prevColor = colorSel.value || state.colorBy;
    colorSel.innerHTML = "";
    colorOptions.forEach(([val, label]) => {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      colorSel.appendChild(opt);
    });
    colorSel.value = Array.from(colorSel.options).some((o) => o.value === prevColor)
      ? prevColor
      : "hidden_error";
    state.colorBy = colorSel.value;

    const steps = state.run.steps || [];
    const hasCompare = allRuns.length >= 2;
    const tabCmp = byId("tab-compare");
    tabCmp.hidden = !hasCompare;
    if (hasCompare) {
      tabCmp.textContent = `Compare (${allRuns.length})`;
      allRuns.forEach((r) => {
        if (state.compare.steps[r.id] === undefined && r.steps?.length) {
          state.compare.steps[r.id] = r.steps[r.steps.length - 1];
        }
      });
      if (!state.compare.pairA) state.compare.pairA = allRuns[0].id;
      if (!state.compare.pairB) state.compare.pairB = allRuns[1].id;

      const cmpProbeSel = byId("cmp-probe-target");
      cmpProbeSel.innerHTML = "";
      cols.forEach((col) => {
        const o = document.createElement("option");
        o.value = col;
        o.textContent = col;
        cmpProbeSel.appendChild(o);
      });
      if (cols.length && !cols.includes(state.compare.probeTarget)) {
        state.compare.probeTarget = cols[0];
      }
      if (state.compare.probeTarget) cmpProbeSel.value = state.compare.probeTarget;

      // Populate Flow Compare-2 selector
      byId("flow-compare-wrap").hidden = false;
      const fSel = byId("flow-run-b");
      fSel.innerHTML = "";
      allRuns.forEach((r) => {
        const o = document.createElement("option");
        o.value = r.id;
        o.textContent = runLabel(r.id, r.label);
        fSel.appendChild(o);
      });
      if (!state.flow.runBId || !allRuns.some((r) => r.id === state.flow.runBId)) {
        state.flow.runBId = allRuns.find((r) => r.id !== state.activeRunId)?.id || allRuns[1].id;
      }
      fSel.value = state.flow.runBId;
    } else {
      byId("flow-compare-wrap").hidden = true;
      state.flow.split = false;
    }

    if (!steps.length) return;
    const hasNewStep = steps.length > prevSteps.length;
    if (state.step === null || !steps.includes(state.step) || (jumpToLatest && hasNewStep)) {
      await loadStep(steps[steps.length - 1]);
    } else if (forceReloadStep) {
      await loadStep(state.step);
    } else if (state.mode === "training") {
      renderTrainingView();
    } else if (state.mode === "attention") renderAttentionView({ forceFetch: true });
    if (hasCompare && state.mode === "compare") {
      fetchCompareRuns();
    }
  } finally {
    byId("refresh-spinner").hidden = true;
  }
}

/* ==================== EVENTS ==================== */

byId("active-run-select").addEventListener("change", (e) => {
  const prevLayers = state.summary?.layers || [];
  const prevIdx = prevLayers.indexOf(state.activeLayer);
  state.prevLayerFrac =
    prevIdx >= 0 && prevLayers.length > 1 ? prevIdx / (prevLayers.length - 1) : null;

  state.activeRunId = e.target.value;
  state.projData = null;
  state.probeResult = null;
  state.robustResult = null;
  state.factorResult = null;
  state.attention.data = null;
  state.attention.layer = null;
  state.attention.layerOptions = [];
  state.attention.image = null;
  state.attention.imageKey = null;
  state.attention.seq += 1;
  if (state.flow.runBId === state.activeRunId) {
    const other = (state.run?.runs || []).find((r) => r.id !== state.activeRunId);
    if (other) state.flow.runBId = other.id;
  }
  state.flow.summaryB = null;
  // Preserve current activeLayer and step when switching between runs
  refreshRun({ jumpToLatest: false, forceReloadStep: true });
});

byId("tab-hidden").addEventListener("click", () => setMode("hidden"));
byId("tab-flow").addEventListener("click", () => setMode("flow"));
byId("tab-explore").addEventListener("click", () => setMode("explore"));
byId("tab-attention").addEventListener("click", () => setMode("attention"));
byId("tab-training").addEventListener("click", () => setMode("training"));
byId("tab-planning").addEventListener("click", () => setMode("planning"));
byId("tab-compare").addEventListener("click", () => setMode("compare"));

// Attention workspace controls
function setAttentionRow(row) {
  const n = Number(state.summary?.num_samples || state.run?.num_samples || 0);
  if (n <= 0) return;
  state.attention.row = Math.max(0, Math.min(n - 1, Math.round(Number(row) || 0)));
  state.selectedRow = state.attention.row;
  state.attention.data = null;
  renderAttentionView();
}
byId("attention-layer").addEventListener("change", (e) => {
  state.attention.layer = e.target.value;
  state.attention.data = null;
  renderAttentionView();
});
byId("attention-row").addEventListener("change", (e) => setAttentionRow(e.target.value));
byId("attention-row").addEventListener("keydown", (e) => {
  if (e.key === "Enter") setAttentionRow(e.target.value);
});
byId("btn-attn-prev").addEventListener("click", () => setAttentionRow(state.attention.row - 1));
byId("btn-attn-next").addEventListener("click", () => setAttentionRow(state.attention.row + 1));
byId("attention-alpha").addEventListener("input", () => redrawAttentionOverlay());
byId("chart-attention-heads").addEventListener("click", (e) => {
  const canvas = e.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const hit = (state.attention.headHits || []).find(
    (h) => x >= h.x0 && x <= h.x1 && y >= h.y0 && y <= h.y1
  );
  if (!hit) return;
  state.attention.head = hit.head;
  drawAttentionPayload();
});

// Flow workspace controls
document.querySelectorAll(".flow-lens-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.flow.lens = btn.dataset.flens;
    document.querySelectorAll(".flow-lens-btn").forEach((b) =>
      b.classList.toggle("active", b === btn)
    );
    renderFlowView();
  });
});
document.querySelectorAll(".flow-split-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.flow.split = btn.dataset.split === "dual";
    document.querySelectorAll(".flow-split-btn").forEach((b) =>
      b.classList.toggle("active", b === btn)
    );
    if (state.flow.split) loadFlowRunB();
    renderFlowView();
  });
});
byId("flow-run-b").addEventListener("change", (e) => {
  state.flow.runBId = e.target.value;
  state.flow.summaryB = null;
  loadFlowRunB();
});
byId("flow-step-slider").addEventListener("input", (e) => {
  const steps = state.run?.steps || [];
  const idx = Number(e.target.value);
  if (steps[idx] !== undefined && steps[idx] !== state.step) {
    loadStep(steps[idx]);
  }
});
byId("btn-play-flow").addEventListener("click", () => {
  const btn = byId("btn-play-flow");
  if (state.flow.playTimer) {
    clearInterval(state.flow.playTimer);
    state.flow.playTimer = null;
    btn.textContent = "▶";
    return;
  }
  btn.textContent = "❚❚";
  state.flow.playTimer = setInterval(() => {
    const steps = state.run?.steps || [];
    if (steps.length < 2) return;
    const cur = Math.max(0, steps.indexOf(state.step));
    loadStep(steps[(cur + 1) % steps.length]);
  }, 1000);
});
byId("btn-flow-to-overview").addEventListener("click", () => setMode("hidden"));
byId("btn-flow-to-explore").addEventListener("click", () => setMode("explore"));
byId("cmp-pair-a").addEventListener("change", (e) => {
  state.compare.pairA = e.target.value;
  fetchCompareRuns();
});
byId("cmp-pair-b").addEventListener("change", (e) => {
  state.compare.pairB = e.target.value;
  fetchCompareRuns();
});
document.querySelectorAll(".cmp-lens-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.compare.lens = btn.dataset.clens;
    document.querySelectorAll(".cmp-lens-btn").forEach((b) =>
      b.classList.toggle("active", b === btn)
    );
    if (state.compare.lens === "probes" && state.compare.probeTarget && !state.compare.probeData) {
      fetchCompareProbe(state.compare.probeTarget);
    } else if (state.compare.lens === "robust" && state.compare.probeTarget && !state.compare.robustData) {
      fetchCompareRobustness(state.compare.probeTarget);
    } else if (state.compare.lens === "factors" && state.compare.factorA && !state.compare.factorData) {
      fetchCompareFactors(state.compare.factorA, state.compare.factorB);
    }
    renderCompareCharts();
  });
});
byId("cmp-probe-target").addEventListener("change", (e) => {
  if (state.compare.lens === "robust") fetchCompareRobustness(e.target.value);
  else fetchCompareProbe(e.target.value);
});
byId("cmp-factor-a").addEventListener("change", () =>
  fetchCompareFactors(byId("cmp-factor-a").value, byId("cmp-factor-b").value)
);
byId("cmp-factor-b").addEventListener("change", () =>
  fetchCompareFactors(byId("cmp-factor-a").value, byId("cmp-factor-b").value)
);
byId("cmp-title-input").addEventListener("input", (e) => {
  state.compare.title = e.target.value;
  saveComparePrefs();
});
byId("step-select").addEventListener("change", (e) => loadStep(Number(e.target.value)));
byId("btn-refresh").addEventListener("click", () => refreshRun({ jumpToLatest: true }));
byId("btn-toggle-findings").addEventListener("click", () => {
  state.findingsOpen = !state.findingsOpen;
  renderDiagnosis();
});

byId("auto-poll").addEventListener("change", (e) => {
  const pill = e.target.closest(".live-pill");
  pill?.classList.toggle("is-live", e.target.checked);
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
  if (e.target.checked) {
    state.pollTimer = setInterval(() => refreshRun({ jumpToLatest: true }), 3000);
  }
});

document.querySelectorAll(".lens-btn").forEach((btn) => {
  btn.addEventListener("click", () => setLens(btn.dataset.lens));
});
byId("probe-target").addEventListener("change", (e) => {
  if (state.lens === "robust") runRobustness(e.target.value);
  else runProbe(e.target.value);
});
byId("factor-a-sel").addEventListener("change", () =>
  runFactors(byId("factor-a-sel").value, byId("factor-b-sel").value)
);
byId("factor-b-sel").addEventListener("change", () =>
  runFactors(byId("factor-a-sel").value, byId("factor-b-sel").value)
);
byId("cmp-a").addEventListener("change", () => setComparePair(byId("cmp-a").value, byId("cmp-b").value));
byId("cmp-b").addEventListener("change", () => setComparePair(byId("cmp-a").value, byId("cmp-b").value));
byId("evo-metric").addEventListener("change", () => renderTrainingView());
byId("evo-scalar").addEventListener("change", () => renderTrainingView());

// Explore controls + Options popover
const popBtn = byId("btn-proj-opts");
const popover = byId("proj-popover");
popBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const next = !popover.hidden;
  popover.hidden = next;
  popBtn.setAttribute("aria-expanded", String(!next));
});
document.addEventListener("click", (e) => {
  if (!popover.hidden && !popover.contains(e.target) && e.target !== popBtn) {
    popover.hidden = true;
    popBtn.setAttribute("aria-expanded", "false");
  }
});

document.querySelectorAll(".seg-mini-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const dims = Number(btn.dataset.dims);
    document.querySelectorAll(".seg-mini-btn").forEach((b) =>
      b.classList.toggle("active", b === btn)
    );
    if (state.proj.dims !== dims) {
      state.proj.dims = dims;
      fetchProjections();
    }
  });
});

byId("depth-slider").addEventListener("input", (e) => {
  const layers = state.summary?.layers || [];
  const idx = Number(e.target.value);
  if (layers[idx]) selectLayer(layers[idx]);
});

byId("btn-play-depth").addEventListener("click", () => {
  const btn = byId("btn-play-depth");
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
    btn.textContent = "▶";
    return;
  }
  btn.textContent = "❚❚";
  state.playTimer = setInterval(() => {
    const layers = state.summary?.layers || [];
    if (!layers.length) return;
    const cur = Math.max(0, layers.indexOf(state.activeLayer));
    selectLayer(layers[(cur + 1) % layers.length]);
  }, 800);
});

byId("btn-traj").addEventListener("click", () => setTrajectoryActive(!state.traj.active));
byId("btn-traj-close").addEventListener("click", () => setTrajectoryActive(false));
byId("btn-play-traj").addEventListener("click", () => {
  if (state.traj.timer) {
    stopTrajectoryPlayback();
    renderTrajectory();
  } else {
    startTrajectoryPlayback();
  }
});
byId("traj-slider").addEventListener("input", (e) => {
  stopTrajectoryPlayback();
  state.traj.pos = Number(e.target.value);
  renderTrajectory();
});
byId("traj-episode").addEventListener("change", (e) => {
  stopTrajectoryPlayback();
  state.traj.seqIdx = Number(e.target.value);
  state.traj.pos = 0;
  renderTrajectory();
});
byId("traj-trail").addEventListener("change", (e) => {
  state.traj.trail = Number(e.target.value);
  renderTrajectory({ inspect: false });
});
byId("traj-speed").addEventListener("change", (e) => {
  state.traj.fps = Number(e.target.value);
  if (state.traj.timer) {
    stopTrajectoryPlayback();
    startTrajectoryPlayback();
  }
});
byId("traj-dim").addEventListener("change", (e) => {
  state.traj.dimOthers = e.target.checked;
  renderTrajectory({ inspect: false });
});

byId("color-by").addEventListener("change", (e) => {
  state.colorBy = e.target.value;
  renderScatterForActiveLayer();
});
for (const [id, key, parse] of [
  ["proj-method", "method", (el) => el.value],
  ["proj-align", "align", (el) => el.checked],
  ["proj-std", "standardize", (el) => el.checked],
]) {
  byId(id).addEventListener("change", (e) => {
    state.proj[key] = parse(e.target);
    fetchProjections();
  });
}

// Keyboard shortcuts: Left/Right arrows scrub depth in Explore
window.addEventListener("keydown", (e) => {
  if (state.mode === "planning") {
    planningCtrl.handleKey(e);
    return;
  }
  if (state.mode !== "explore") return;
  if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (state.traj.active && (e.key === " " || e.key === "," || e.key === ".")) {
    e.preventDefault();
    if (e.key === " ") {
      byId("btn-play-traj").click();
    } else {
      stopTrajectoryPlayback();
      state.traj.pos += e.key === "." ? 1 : -1;
      renderTrajectory();
    }
    return;
  }
  const layers = state.summary?.layers || [];
  if (!layers.length) return;
  const cur = Math.max(0, layers.indexOf(state.activeLayer));
  if (e.key === "ArrowRight") {
    selectLayer(layers[Math.min(layers.length - 1, cur + 1)]);
  } else if (e.key === "ArrowLeft") {
    selectLayer(layers[Math.max(0, cur - 1)]);
  }
});

window.addEventListener("resize", () => {
  if (state.mode === "hidden") renderOverviewCharts();
  if (state.mode === "flow") renderFlowView();
  if (state.mode === "training") renderTrainingView();
  if (state.mode === "compare") renderCompareCharts();
  if (state.mode === "attention" && state.attention.data) drawAttentionPayload();
  if (state.mode === "planning") planningCtrl.resize();
  if (state.mode === "explore" && viewer) viewer.resize();
});

/* ==================== DIAGNOSTIC REPORT MODAL ==================== */
let lastReport = null;

function downloadText(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function generateReportModal(targetOverride = null) {
  const modal = byId("report-modal");
  const loader = byId("report-loader");
  const pre = byId("report-preview");
  modal.hidden = false;

  const sel = byId("report-probe-target");
  const cols = state.run?.metadata_columns || [];
  if (sel.options.length === 0 || targetOverride === null) {
    const prev = sel.value;
    sel.innerHTML = "";
    const noneOpt = document.createElement("option");
    noneOpt.value = "";
    noneOpt.textContent = "(auto / none)";
    sel.appendChild(noneOpt);
    cols.forEach((c) => {
      const o = document.createElement("option");
      o.value = c;
      o.textContent = c;
      sel.appendChild(o);
    });
    if (cols.includes(prev)) sel.value = prev;
    else if (state.probeTarget && cols.includes(state.probeTarget)) sel.value = state.probeTarget;
  }

  const chosen = targetOverride !== null ? targetOverride : sel.value || null;
  loader.hidden = false;
  try {
    const data = await api("/api/report", {
      method: "POST",
      body: {
        title: state.compare.title || state.run?.title || null,
        steps: state.compare.steps || {},
        probe_target: chosen || null,
      },
    });
    lastReport = data;
    pre.textContent = data.markdown || "";
  } catch (err) {
    pre.textContent = `Report error: ${err.message}`;
  } finally {
    loader.hidden = true;
  }
}

byId("btn-report").addEventListener("click", () => generateReportModal(null));
byId("btn-report-close").addEventListener("click", () => {
  byId("report-modal").hidden = true;
});
byId("report-modal").addEventListener("click", (e) => {
  if (e.target === byId("report-modal")) byId("report-modal").hidden = true;
});
byId("report-probe-target").addEventListener("change", (e) => {
  generateReportModal(e.target.value);
});
byId("btn-report-copy").addEventListener("click", async () => {
  if (!lastReport?.markdown) return;
  const btn = byId("btn-report-copy");
  try {
    await navigator.clipboard.writeText(lastReport.markdown);
    btn.textContent = "Copied!";
  } catch {
    btn.textContent = "Copy failed";
  }
  setTimeout(() => (btn.textContent = "Copy Markdown"), 1600);
});
byId("btn-report-dl-md").addEventListener("click", () => {
  if (!lastReport?.markdown) return;
  downloadText("latentlab_report.md", lastReport.markdown, "text/markdown;charset=utf-8");
});
byId("btn-report-dl-json").addEventListener("click", () => {
  if (!lastReport) return;
  downloadText("latentlab_report.json", JSON.stringify(lastReport, null, 2), "application/json;charset=utf-8");
});

refreshRun({ jumpToLatest: true });
