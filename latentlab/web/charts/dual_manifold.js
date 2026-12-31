/**
 * Dual-manifold stage: side-by-side latent layer viewers sharing one scale,
 * with quantitative metric chips, flow controls, in-canvas displacement
 * vectors and cross-panel Bezier ribbon bridges.
 */
import { createViewer } from "../viewer.js";
import { getPalette, viridisColor } from "../core/colors.js";
import { downloadCanvasPNG } from "../core/export.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const FLOW_MODES = [
  { value: "selected-movers", label: "Selected + Top 12 movers" },
  { value: "selected", label: "Selected only" },
  { value: "episode", label: "Active episode" },
  { value: "all", label: "All (subtle)" },
  { value: "off", label: "Off" },
];
const MAX_MOVERS = 12;
const MAX_ALL_VISUAL_ROWS = 500;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function toPoints(coords, dims) {
  const points = [];
  if (!Array.isArray(coords)) return points;
  if (coords.length && Array.isArray(coords[0])) {
    for (const entry of coords) {
      const p = Array.isArray(entry) ? entry : [];
      points.push([
        Number(p[0]) || 0,
        Number(p[1]) || 0,
        dims === 3 ? Number(p[2]) || 0 : 0,
      ]);
    }
    return points;
  }
  for (let i = 0; i + 1 < coords.length; i += dims) {
    points.push([
      Number(coords[i]) || 0,
      Number(coords[i + 1]) || 0,
      dims === 3 ? Number(coords[i + 2]) || 0 : 0,
    ]);
  }
  return points;
}

function computeSharedBounds(pointLists) {
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  let count = 0;
  for (const points of pointLists) {
    for (const p of points) {
      minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
      minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
      minZ = Math.min(minZ, p[2]); maxZ = Math.max(maxZ, p[2]);
      count++;
    }
  }
  if (!count) return { cx: 0, cy: 0, cz: 0, span: 1 };
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ) / 2 || 1;
  return {
    cx: (minX + maxX) / 2,
    cy: (minY + maxY) / 2,
    cz: (minZ + maxZ) / 2,
    span,
  };
}

function normalizeColor(value, fallback) {
  if (Array.isArray(value)) {
    const [r, g, b] = value.map((v) => Math.max(0, Math.min(255, Math.round(Number(v) || 0))));
    return `rgb(${r}, ${g}, ${b})`;
  }
  if (typeof value === "string" && value.trim()) return value;
  return fallback;
}

function moverRow(item) {
  let raw;
  if (Array.isArray(item)) raw = item[0];
  else if (item && typeof item === "object") raw = item.row ?? item.index ?? item.sample ?? item.id;
  else raw = item;
  const row = Number(raw);
  return Number.isInteger(row) && row >= 0 ? row : null;
}

function moverMagnitude(item) {
  if (!item || typeof item !== "object" || Array.isArray(item)) return null;
  const raw =
    item.displacement ??
    item.delta ??
    item.norm ??
    item.magnitude ??
    item.distance ??
    item.score ??
    item.value;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function fmtMetric(value, kind = "unit") {
  if (value === undefined || value === null) return "—";
  if (Array.isArray(value)) return value.map((v) => fmtMetric(v, "rank")).join(" → ");
  if (typeof value === "object") {
    const a = value.a ?? value.from ?? value[0];
    const b = value.b ?? value.to ?? value[1];
    if (a !== undefined && b !== undefined) return `${fmtMetric(a, "rank")} → ${fmtMetric(b, "rank")}`;
    return "—";
  }
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);
  if (kind === "rank") {
    return Number.isInteger(n) ? n.toLocaleString() : n.toFixed(2);
  }
  if (kind === "ratio") {
    return Math.abs(n) >= 10 ? n.toFixed(2) : n.toFixed(3);
  }
  return n.toFixed(3);
}

function slug(value, fallback = "latent") {
  const s = String(value ?? "")
    .trim()
    .replace(/[^a-zA-Z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return s || fallback;
}

export function createDualManifoldStage(
  container,
  { onSelectSample = null, leftTitle = "Layer A", rightTitle = "Layer B" } = {}
) {
  const root = el("div", "dual-root");
  const metricsBar = el("div", "dual-metrics-grid");
  metricsBar.id = "dm-metrics-bar";
  metricsBar.hidden = true;

  const flowBar = el("div", "dual-flow-bar");
  const flowLabel = el("span", "field-label", "Flow");
  const flowSelect = el("select", "select-compact");
  flowSelect.setAttribute("aria-label", "Flow visualisation mode");
  for (const mode of FLOW_MODES) {
    const opt = document.createElement("option");
    opt.value = mode.value;
    opt.textContent = mode.label;
    flowSelect.appendChild(opt);
  }
  flowSelect.value = "selected-movers";

  const bridgeCheck = document.createElement("input");
  bridgeCheck.type = "checkbox";
  bridgeCheck.checked = true;
  const bridgeLabel = el("label", "field-inline");
  bridgeLabel.append(bridgeCheck, el("span", "field-label", "Cross-panel bridge"));

  const arrowsCheck = document.createElement("input");
  arrowsCheck.type = "checkbox";
  arrowsCheck.checked = true;
  const arrowsLabel = el("label", "field-inline");
  arrowsLabel.append(arrowsCheck, el("span", "field-label", "In-canvas arrows"));

  const moversLabel = el("span", "field-label", "Top movers");
  const moversList = el("div", "dual-movers-list");

  const pngGroup = el("div", "dual-png-group");
  const pngA = el("button", "btn", "⤓ PNG A");
  pngA.type = "button";
  const pngB = el("button", "btn", "⤓ PNG B");
  pngB.type = "button";
  pngGroup.append(pngA, pngB);

  flowBar.append(flowLabel, flowSelect, bridgeLabel, arrowsLabel, moversLabel, moversList, pngGroup);

  const stageWrap = el("div", "dual-stage-wrap");
  const panes = el("div", "dual-panes");

  const leftPane = el("div", "dual-pane dual-pane-left");
  const leftTitleEl = el("div", "card-title", leftTitle);
  const leftCanvasWrap = el("div", "dual-pane-canvas-wrap");
  const canvasA = document.createElement("canvas");
  canvasA.className = "dual-canvas-a";
  leftCanvasWrap.appendChild(canvasA);
  leftPane.append(leftTitleEl, leftCanvasWrap);

  const rightPane = el("div", "dual-pane dual-pane-right");
  const rightTitleEl = el("div", "card-title", rightTitle);
  const rightCanvasWrap = el("div", "dual-pane-canvas-wrap");
  const canvasB = document.createElement("canvas");
  canvasB.className = "dual-canvas-b";
  rightCanvasWrap.appendChild(canvasB);
  rightPane.append(rightTitleEl, rightCanvasWrap);

  panes.append(leftPane, rightPane);

  const bridgeSvg = document.createElementNS(SVG_NS, "svg");
  bridgeSvg.setAttribute("class", "dual-bridge-svg");
  bridgeSvg.setAttribute("aria-hidden", "true");

  stageWrap.append(panes, bridgeSvg);
  root.append(metricsBar, flowBar, stageWrap);
  container.appendChild(root);

  const state = {
    leftTitle,
    rightTitle,
    dims: 2,
    rows: [],
    leftPoints: [],
    rightPoints: [],
    colors: [],
    magnitudes: new Map(),
    activeRows: [],
    topMovers: [],
    episodeRows: [],
    selectedRow: null,
    metrics: {},
    flowMode: "selected-movers",
    showBridge: true,
    showArrows: true,
  };

  let disposed = false;
  let bridgeRaf = 0;
  let moverChips = [];
  let viewerA = null;
  let viewerB = null;

  function clearSvg() {
    while (bridgeSvg.firstChild) bridgeSvg.removeChild(bridgeSvg.firstChild);
  }

  function scheduleBridge() {
    if (disposed || bridgeRaf) return;
    bridgeRaf = requestAnimationFrame(() => {
      bridgeRaf = 0;
      drawBridge();
    });
  }

  function isValidRow(row) {
    return Number.isInteger(row) && row >= 0 && row < state.rows.length;
  }

  function syncMoverChips() {
    for (const chip of moverChips) {
      const row = Number(chip.dataset.row);
      chip.classList.toggle("active", row === state.selectedRow);
    }
  }

  function applySelection(row) {
    const numeric = row === null || row === undefined ? null : Number(row);
    state.selectedRow = isValidRow(numeric) ? numeric : null;
    const selectionRows = state.selectedRow === null ? [] : [state.selectedRow];
    viewerA?.setSelection?.(selectionRows);
    viewerB?.setSelection?.(selectionRows);
    syncMoverChips();
    scheduleBridge();
  }

  function handleUserSelect(row) {
    const numeric = Number(row);
    if (!isValidRow(numeric)) return;
    applySelection(numeric);
    if (onSelectSample) onSelectSample(numeric);
  }

  function getFlowRows() {
    const valid = (row) => isValidRow(row);
    const unique = (rows) => {
      const seen = new Set();
      const out = [];
      for (const row of rows) {
        if (!valid(row) || seen.has(row)) continue;
        seen.add(row);
        out.push(row);
      }
      return out;
    };
    switch (state.flowMode) {
      case "off":
        return [];
      case "selected":
        return valid(state.selectedRow) ? [state.selectedRow] : [];
      case "selected-movers":
        return unique([
          ...(valid(state.selectedRow) ? [state.selectedRow] : []),
          ...state.topMovers.slice(0, MAX_MOVERS).map((item) => moverRow(item)),
        ]);
      case "episode":
        return unique(state.episodeRows);
      case "all":
        return state.rows.slice(0, MAX_ALL_VISUAL_ROWS);
      default:
        return [];
    }
  }

  function magnitudeColor(row, maxMagnitude) {
    const mag = state.magnitudes.get(row) ?? 0;
    const t = maxMagnitude > 0 ? Math.min(1, Math.max(0, mag / maxMagnitude)) : 0.5;
    const rgb = viridisColor(t);
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  }

  function updateArrows(flowRows) {
    const enabled = state.showArrows && state.flowMode !== "off";
    if (!enabled || !flowRows.length || !state.leftPoints.length) {
      for (const viewer of [viewerA, viewerB]) {
        if (viewer?.clearDisplacementVectors) viewer.clearDisplacementVectors();
        else viewer?.setDisplacementVectors?.({ fromCoords: [], toCoords: [] });
      }
      return;
    }
    const pal = getPalette();
    const config = {
      fromCoords: state.leftPoints,
      toCoords: state.rightPoints,
      indices: flowRows,
      highlightIndices: isValidRow(state.selectedRow) ? [state.selectedRow] : [],
      color: pal.real,
      highlightColor: pal.imag,
      opacity: 0.55,
      dims: state.dims,
    };
    viewerA?.setDisplacementVectors?.(config);
    viewerB?.setDisplacementVectors?.(config);
  }

  function updateFlowVisuals() {
    const rows = getFlowRows();
    state.activeRows = rows;
    updateArrows(rows);
    scheduleBridge();
  }

  function renderMetrics() {
    const metrics = state.metrics || {};
    const pick = (...keys) => {
      for (const key of keys) {
        if (metrics[key] !== undefined && metrics[key] !== null) return metrics[key];
      }
      return undefined;
    };

    const cka = pick("unbiased_cka", "unbiasedCKA", "cka_unbiased", "linear_cka", "cka");
    const r2Raw = pick("r2", "r2_ab", "r2_a_to_b", "r2_forward", "linear_r2");
    let hidden = pick("hidden", "hidden_in_a_from_b", "hidden_r2", "hidden_fraction", "one_minus_r2");
    if (hidden === undefined && typeof r2Raw === "number") hidden = 1 - r2Raw;
    const knn = pick("knn_overlap", "knnOverlap", "knn_accuracy", "knn");
    const normShift = pick("norm_shift", "mean_shift", "drift_norm", "normShift", "norm_change", "norm_ratio");
    let rank = pick("rank_a_to_b", "rankAB", "rank_a_b", "rank_transfer", "rank");
    if (rank === undefined && metrics.rank_a !== undefined && metrics.rank_b !== undefined) {
      rank = { a: metrics.rank_a, b: metrics.rank_b };
    }
    const varRatio = pick("var_ratio", "varRatio", "variance_ratio");
    const cosCentered = pick("cosine_centered", "centered_cosine");

    const chips = [];
    if (cka !== undefined) {
      chips.push({
        label: "Unbiased CKA",
        value: fmtMetric(cka, "unit"),
        tip: "Unbiased Centered Kernel Alignment between layers A and B (0 = unrelated, 1 = identical up to rotation).",
      });
    }
    if (hidden !== undefined) {
      chips.push({
        label: "Hidden (1−R²)",
        value: fmtMetric(hidden, "unit"),
        tip: "Fraction of variance not linearly explained by the A→B map. Higher means more of the geometry changed.",
      });
    }
    if (r2Raw !== undefined) {
      chips.push({
        label: "R² (A→B)",
        value: fmtMetric(r2Raw, "unit"),
        tip: "Linear R² when predicting layer B coordinates from layer A with a linear/ridge map.",
      });
    }
    if (knn !== undefined) {
      chips.push({
        label: "kNN Overlap",
        value: fmtMetric(knn, "unit"),
        tip: "Mean overlap of k-nearest-neighbour sets between A and B (1 = identical local neighbourhoods).",
      });
    }
    if (normShift !== undefined) {
      chips.push({
        label: "Norm. Shift",
        value: fmtMetric(normShift, "ratio"),
        tip: "Relative shift in mean feature norm between layers: ||μ_B − μ_A|| / ||μ_A||.",
      });
    }
    if (rank !== undefined) {
      chips.push({
        label: "Rank A → B",
        value: fmtMetric(rank, "rank"),
        tip: "Effective rank of A vs B representations (detects projection bottleneck or rollout rank collapse).",
      });
    }
    if (varRatio !== undefined) {
      chips.push({
        label: "Var Ratio",
        value: fmtMetric(varRatio, "ratio"),
        tip: "Ratio of total variance in B compared to A (values < 0.5 signal collapse).",
      });
    } else if (cosCentered !== undefined) {
      chips.push({
        label: "Centered Cos",
        value: fmtMetric(cosCentered, "unit"),
        tip: "Mean centered cosine similarity between A and B representations.",
      });
    }

    metricsBar.replaceChildren();
    if (!chips.length) {
      metricsBar.hidden = true;
      return;
    }
    metricsBar.hidden = false;
    for (const chip of chips.slice(0, 6)) {
      const node = el("div", "dual-metric-chip");
      const head = el("div", "kpi-head");
      const label = el("span", "kpi-label", chip.label);
      const tip = el("span", "help-tip", "?");
      tip.dataset.tip = chip.tip;
      head.append(label, tip);
      const value = el("span", "kpi-val", chip.value);
      node.append(head, value);
      metricsBar.appendChild(node);
    }
  }

  function renderMovers() {
    moversList.replaceChildren();
    moverChips = [];
    const movers = state.topMovers.slice(0, MAX_MOVERS);
    if (!movers.length) {
      moversList.appendChild(el("span", "muted", "—"));
      return;
    }
    for (const item of movers) {
      const row = moverRow(item);
      if (row === null) continue;
      const btn = el("button", "top-mover-chip", `#${row}`);
      btn.type = "button";
      btn.dataset.row = String(row);
      const mag = moverMagnitude(item);
      btn.title = mag === null
        ? `Select sample #${row}`
        : `Select sample #${row} · displacement ${fmtMetric(mag, "ratio")}`;
      btn.addEventListener("click", () => handleUserSelect(row));
      moversList.appendChild(btn);
      moverChips.push(btn);
    }
    if (!moverChips.length) moversList.appendChild(el("span", "muted", "—"));
    syncMoverChips();
  }

  function svgPath(d, stroke, width, opacity) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", stroke);
    path.setAttribute("stroke-width", String(width));
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("opacity", String(opacity));
    bridgeSvg.appendChild(path);
    return path;
  }

  function svgCircle(x, y, radius, fill, opacity, stroke, strokeWidth) {
    const circle = document.createElementNS(SVG_NS, "circle");
    circle.setAttribute("cx", x.toFixed(2));
    circle.setAttribute("cy", y.toFixed(2));
    circle.setAttribute("r", String(radius));
    circle.setAttribute("fill", fill);
    circle.setAttribute("opacity", String(opacity));
    if (stroke) {
      circle.setAttribute("stroke", stroke);
      circle.setAttribute("stroke-width", String(strokeWidth || 1));
    }
    bridgeSvg.appendChild(circle);
    return circle;
  }

  function svgArrowHead(x, y, dir, color, opacity) {
    const length = 8;
    const halfWidth = 3.8;
    const baseX = x - dir * length;
    const poly = document.createElementNS(SVG_NS, "polygon");
    poly.setAttribute(
      "points",
      `${x.toFixed(2)},${y.toFixed(2)} ${baseX.toFixed(2)},${(y - halfWidth).toFixed(2)} ${baseX.toFixed(2)},${(y + halfWidth).toFixed(2)}`
    );
    poly.setAttribute("fill", color);
    poly.setAttribute("opacity", String(opacity));
    bridgeSvg.appendChild(poly);
    return poly;
  }

  function addRibbon(a, b, opts) {
    const dx = b.x - a.x;
    const dir = dx >= 0 ? 1 : -1;
    const bend = Math.max(36, Math.abs(dx) * 0.5) * dir;
    const c1x = a.x + bend;
    const c2x = b.x - bend;
    const d =
      `M ${a.x.toFixed(2)} ${a.y.toFixed(2)} ` +
      `C ${c1x.toFixed(2)} ${a.y.toFixed(2)}, ` +
      `${c2x.toFixed(2)} ${b.y.toFixed(2)}, ` +
      `${b.x.toFixed(2)} ${b.y.toFixed(2)}`;
    if (opts.glow) svgPath(d, opts.glow, 6, 0.22);
    svgPath(d, opts.stroke, opts.width, opts.opacity);
    if (opts.arrow) svgArrowHead(b.x, b.y, dir, opts.stroke, opts.opacity);
    if (opts.dot) {
      svgCircle(b.x, b.y, opts.dotRadius || 2.2, opts.dotColor || opts.stroke, opts.dotOpacity ?? opts.opacity);
    }
  }

  function canvasPoint(viewer, canvas, canvasRect, wrapRect, row) {
    const pos = viewer?.screenPosition?.(row);
    if (!pos || !Number.isFinite(pos.x) || !Number.isFinite(pos.y)) return null;
    const cw = canvas.clientWidth || canvasRect.width || 1;
    const ch = canvas.clientHeight || canvasRect.height || 1;
    const sx = canvasRect.width / cw;
    const sy = canvasRect.height / ch;
    return {
      x: canvasRect.left - wrapRect.left + pos.x * sx,
      y: canvasRect.top - wrapRect.top + pos.y * sy,
    };
  }

  function drawBridge() {
    if (disposed) return;
    clearSvg();
    if (!state.showBridge || state.flowMode === "off") return;
    const wrapRect = stageWrap.getBoundingClientRect();
    const width = wrapRect.width;
    const height = wrapRect.height;
    if (width < 2 || height < 2) return;
    bridgeSvg.setAttribute("width", String(width));
    bridgeSvg.setAttribute("height", String(height));
    bridgeSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const pal = getPalette();
    const leftRect = canvasA.getBoundingClientRect();
    const rightRect = canvasB.getBoundingClientRect();

    let maxMagnitude = 0;
    for (const row of state.activeRows) {
      const mag = state.magnitudes.get(row) ?? 0;
      if (mag > maxMagnitude) maxMagnitude = mag;
    }
    if (isValidRow(state.selectedRow)) {
      const mag = state.magnitudes.get(state.selectedRow) ?? 0;
      if (mag > maxMagnitude) maxMagnitude = mag;
    }

    for (const row of state.activeRows) {
      if (row === state.selectedRow) continue;
      const a = canvasPoint(viewerA, canvasA, leftRect, wrapRect, row);
      const b = canvasPoint(viewerB, canvasB, rightRect, wrapRect, row);
      if (!a || !b) continue;
      const color = magnitudeColor(row, maxMagnitude);
      addRibbon(a, b, {
        stroke: color,
        width: 1.2,
        opacity: 0.32,
        arrow: false,
        dot: true,
        dotRadius: 2.2,
        dotColor: color,
        dotOpacity: 0.45,
      });
    }

    if (isValidRow(state.selectedRow)) {
      const a = canvasPoint(viewerA, canvasA, leftRect, wrapRect, state.selectedRow);
      const b = canvasPoint(viewerB, canvasB, rightRect, wrapRect, state.selectedRow);
      if (a && b) {
        addRibbon(a, b, {
          stroke: pal.imag,
          width: 2.4,
          opacity: 0.95,
          glow: pal.real,
          arrow: true,
          dot: true,
          dotRadius: 3.8,
          dotColor: pal.imag,
          dotOpacity: 1,
        });
      }
    }
  }

  function setData(payload = {}) {
    const {
      leftTitle: nextLeftTitle = state.leftTitle,
      rightTitle: nextRightTitle = state.rightTitle,
      leftCoords = [],
      rightCoords = [],
      colors = [],
      dims = 2,
      displacements = [],
      metrics = {},
      topMovers = [],
      selectedRow = null,
      episodeRows = [],
    } = payload;

    state.leftTitle = nextLeftTitle || "Layer A";
    state.rightTitle = nextRightTitle || "Layer B";
    leftTitleEl.textContent = state.leftTitle;
    rightTitleEl.textContent = state.rightTitle;
    state.dims = dims === 3 ? 3 : 2;

    const pal = getPalette();
    const leftPoints = toPoints(leftCoords, state.dims);
    const rightPoints = toPoints(rightCoords, state.dims);
    const count = Math.max(leftPoints.length, rightPoints.length);
    while (leftPoints.length < count) leftPoints.push([0, 0, 0]);
    while (rightPoints.length < count) rightPoints.push([0, 0, 0]);

    state.rows = Array.from({ length: count }, (_, index) => index);
    state.leftPoints = leftPoints;
    state.rightPoints = rightPoints;
    state.colors = state.rows.map((_, index) => normalizeColor(colors[index], pal.real));

    const sharedBounds = computeSharedBounds([leftPoints, rightPoints]);
    viewerA?.setSharedBounds?.(sharedBounds);
    viewerB?.setSharedBounds?.(sharedBounds);

    viewerA?.setData?.({
      rows: state.rows,
      coords: leftPoints,
      dims: state.dims,
      colors: state.colors,
    });
    viewerB?.setData?.({
      rows: state.rows,
      coords: rightPoints,
      dims: state.dims,
      colors: state.colors,
    });

    const magnitudes = new Map();
    if (Array.isArray(displacements)) {
      displacements.forEach((entry, index) => {
        if (entry && typeof entry === "object" && !Array.isArray(entry)) {
          const row = Number(entry.row ?? entry.index ?? index);
          const mag = Number(
            entry.norm ?? entry.magnitude ?? entry.delta ?? entry.displacement ?? entry.distance ?? entry.value
          );
          if (Number.isInteger(row) && Number.isFinite(mag)) magnitudes.set(row, mag);
        } else if (Number.isFinite(Number(entry))) {
          magnitudes.set(index, Number(entry));
        }
      });
    }
    for (let index = 0; index < state.rows.length; index++) {
      if (magnitudes.has(index)) continue;
      const a = leftPoints[index];
      const b = rightPoints[index];
      magnitudes.set(
        index,
        Math.hypot(b[0] - a[0], b[1] - a[1], state.dims === 3 ? b[2] - a[2] : 0)
      );
    }
    state.magnitudes = magnitudes;

    state.topMovers = Array.isArray(topMovers) ? topMovers : [];
    state.episodeRows = Array.isArray(episodeRows) ? episodeRows.map(Number) : [];
    state.metrics = metrics || {};

    renderMetrics();
    renderMovers();
    applySelection(selectedRow);
    updateFlowVisuals();
  }

  function setSelection(rowIdx) {
    applySelection(rowIdx);
  }

  function setDims(dims) {
    state.dims = dims === 3 ? 3 : 2;
    viewerA?.setDims?.(state.dims);
    viewerB?.setDims?.(state.dims);
    updateFlowVisuals();
  }

  function setEpisodeRows(rows) {
    state.episodeRows = Array.isArray(rows) ? rows.map(Number).filter((r) => Number.isFinite(r)) : [];
    updateFlowVisuals();
  }

  // Flow bar interactions
  flowSelect.addEventListener("change", () => {
    state.flowMode = flowSelect.value;
    updateFlowVisuals();
  });
  bridgeCheck.addEventListener("change", () => {
    state.showBridge = bridgeCheck.checked;
    scheduleBridge();
  });
  arrowsCheck.addEventListener("change", () => {
    state.showArrows = arrowsCheck.checked;
    updateFlowVisuals();
  });
  pngA.addEventListener("click", () => {
    downloadCanvasPNG(canvasA, `latentlab_${slug(state.leftTitle)}.png`);
  });
  pngB.addEventListener("click", () => {
    downloadCanvasPNG(canvasB, `latentlab_${slug(state.rightTitle)}.png`);
  });

  // Viewers
  viewerA = createViewer(canvasA, {
    onPointClick: (row) => handleUserSelect(row),
    onCameraChange: scheduleBridge,
  });
  viewerB = createViewer(canvasB, {
    onPointClick: (row) => handleUserSelect(row),
    onCameraChange: scheduleBridge,
  });

  // Camera changes from OrbitControls fire pointer/wheel events on the canvases.
  const onCanvasInteraction = () => scheduleBridge();
  const canvasListeners = [];
  for (const canvas of [canvasA, canvasB]) {
    for (const evt of ["pointerdown", "pointermove", "pointerup", "wheel"]) {
      canvas.addEventListener(evt, onCanvasInteraction, { passive: true });
      canvasListeners.push([canvas, evt]);
    }
  }

  const onWindowResize = () => scheduleBridge();
  window.addEventListener("resize", onWindowResize);

  let resizeObserver = null;
  if (typeof ResizeObserver !== "undefined") {
    resizeObserver = new ResizeObserver(() => scheduleBridge());
    resizeObserver.observe(stageWrap);
  }

  function destroy() {
    if (disposed) return;
    disposed = true;
    if (bridgeRaf) {
      cancelAnimationFrame(bridgeRaf);
      bridgeRaf = 0;
    }
    window.removeEventListener("resize", onWindowResize);
    if (resizeObserver) {
      resizeObserver.disconnect();
      resizeObserver = null;
    }
    for (const [canvas, evt] of canvasListeners) {
      canvas.removeEventListener(evt, onCanvasInteraction);
    }
    canvasListeners.length = 0;
    viewerA?.dispose?.();
    viewerB?.dispose?.();
    viewerA = null;
    viewerB = null;
    clearSvg();
    root.remove();
  }

  return {
    setData,
    setSelection,
    setDims,
    setEpisodeRows,
    destroy,
  };
}
