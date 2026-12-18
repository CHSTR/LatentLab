/**
 * HiDPI, axis-labeled, hover-interactive canvas charts for latentlab v2.
 * Fixes v1's unlabeled auto-scaled charts, missing colorbars, and linear-only spectra.
 */

export function fmt(val, digits = 3) {
  if (val === null || val === undefined) return "—";
  if (typeof val === "number") {
    if (!Number.isFinite(val)) return "—";
    const a = Math.abs(val);
    if (a === 0) return "0";
    if (a >= 1000) return val.toFixed(0);
    if (a >= 100) return val.toFixed(1);
    if (a >= 10) return val.toFixed(2);
    return val.toFixed(digits);
  }
  return String(val);
}

export function shortLayer(name) {
  const s = String(name ?? "");
  return s.length > 14 ? s.slice(0, 12) + "…" : s;
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(120, Math.round(rect.width || canvas.clientWidth || 360));
  const h = Math.max(80, Math.round(rect.height || canvas.clientHeight || 200));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#080f1c";
  ctx.fillRect(0, 0, w, h);
  return { ctx, w, h };
}

function infernoColor(t) {
  const v = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  // Perceptually clear dark-blue -> teal -> amber -> bright-yellow ramp
  const stops = [
    [12, 24, 46],
    [32, 82, 132],
    [45, 152, 160],
    [234, 148, 52],
    [250, 224, 110],
  ];
  const scaled = v * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - i;
  const a = stops[i];
  const b = stops[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * frac);
  const g = Math.round(a[1] + (b[1] - a[1]) * frac);
  const bl = Math.round(a[2] + (b[2] - a[2]) * frac);
  return `rgb(${r},${g},${bl})`;
}

/**
 * Multi-series depth line chart with real Y-axis ticks, gridlines, hover info, and click selection.
 */
export function drawMultiLineChart(
  canvas,
  { labels = [], series = [], activeIndex = -1, yMin = 0, yMax = 1, autoScale = false } = {}
) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { left: 46, right: 20, top: 14, bottom: 32 };
  const pw = Math.max(1, w - pad.left - pad.right);
  const ph = Math.max(1, h - pad.top - pad.bottom);

  if (!labels.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No data", w / 2, h / 2);
    return { hitTest: () => null };
  }

  let lo = yMin;
  let hi = yMax;
  if (autoScale) {
    const all = series
      .flatMap((s) => s.values || [])
      .filter((v) => typeof v === "number" && Number.isFinite(v));
    if (all.length) {
      lo = Math.min(...all);
      hi = Math.max(...all);
      if (hi - lo < 1e-6) {
        lo -= 0.5;
        hi += 0.5;
      } else {
        const margin = (hi - lo) * 0.1;
        lo -= margin;
        hi += margin;
      }
    }
  }
  const span = hi - lo || 1;
  const n = labels.length;
  const xAt = (i) => (n === 1 ? pad.left + pw / 2 : pad.left + (i / (n - 1)) * pw);
  const yAt = (v) => pad.top + (1 - (Math.min(hi, Math.max(lo, v)) - lo) / span) * ph;

  // Horizontal gridlines + Y-axis labels
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const ticks = 4;
  for (let t = 0; t <= ticks; t++) {
    const frac = t / ticks;
    const val = hi - frac * (hi - lo);
    const y = pad.top + frac * ph;
    ctx.strokeStyle = "rgba(148,163,184,0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + pw, y);
    ctx.stroke();
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(fmt(val, 2), pad.left - 6, y);
  }

  // Active layer vertical marker
  if (activeIndex >= 0 && activeIndex < n) {
    const ax = xAt(activeIndex);
    ctx.strokeStyle = "rgba(245,196,81,0.35)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(ax, pad.top);
    ctx.lineTo(ax, pad.top + ph);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Plot series
  for (const s of series) {
    const vals = s.values || [];
    ctx.strokeStyle = s.color || "#60a5fa";
    ctx.lineWidth = s.width || 2;
    ctx.setLineDash(s.dashed ? [5, 4] : []);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) {
        started = false;
        continue;
      }
      const x = xAt(i);
      const y = yAt(v);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);

    for (let i = 0; i < n; i++) {
      const v = vals[i];
      if (v === null || v === undefined || !Number.isFinite(v)) continue;
      ctx.beginPath();
      ctx.arc(xAt(i), yAt(v), i === activeIndex ? 4.5 : 2.8, 0, Math.PI * 2);
      ctx.fillStyle = i === activeIndex ? "#f5c451" : s.color || "#60a5fa";
      ctx.fill();
    }
  }

  // X-axis labels (thin if too many; anchor edge labels inside bounds to avoid clipping)
  const stride = Math.max(1, Math.ceil(n / 8));
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.textBaseline = "top";
  for (let i = 0; i < n; i++) {
    if (i % stride !== 0 && i !== n - 1 && i !== activeIndex) continue;
    ctx.fillStyle = i === activeIndex ? "#f5c451" : "#8ea0b8";
    ctx.textAlign = i === 0 ? "left" : i === n - 1 ? "right" : "center";
    ctx.fillText(shortLayer(labels[i]), xAt(i), pad.top + ph + 8);
  }

  return {
    hitTest(mx, my) {
      if (mx < pad.left - 8 || mx > pad.left + pw + 8 || my < pad.top || my > pad.top + ph + 24) {
        return null;
      }
      const ratio = n === 1 ? 0 : Math.min(1, Math.max(0, (mx - pad.left) / pw));
      const idx = Math.round(ratio * (n - 1));
      const lines = [`<strong>${labels[idx]}</strong>`];
      for (const s of series) {
        lines.push(`${s.label}: <span class="mono">${fmt(s.values?.[idx])}</span>`);
      }
      return { index: idx, html: lines.join("<br>") };
    },
  };
}

/**
 * Log-log eigenspectrum overlay across all layers.
 */
export function drawLogLogSpectrum(canvas, { layers = [], geometry = {}, activeLayer = null } = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { left: 48, right: 16, top: 14, bottom: 30 };
  const pw = Math.max(1, w - pad.left - pad.right);
  const ph = Math.max(1, h - pad.top - pad.bottom);

  const valid = layers
    .map((name) => {
      const g = geometry[name] || {};
      const ranks = g.spectrum_ranks || [];
      const vals = g.spectrum_values || [];
      const pts = [];
      for (let i = 0; i < Math.min(ranks.length, vals.length); i++) {
        if (ranks[i] > 0 && vals[i] > 0) {
          pts.push([Math.log10(ranks[i]), Math.log10(vals[i])]);
        }
      }
      return { name, pts, alpha: g.alpha_req };
    })
    .filter((item) => item.pts.length >= 2);

  if (!valid.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No non-zero spectrum", w / 2, h / 2);
    return { hitTest: () => null };
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const item of valid) {
    for (const [lx, ly] of item.pts) {
      if (lx < minX) minX = lx;
      if (lx > maxX) maxX = lx;
      if (ly < minY) minY = ly;
      if (ly > maxY) maxY = ly;
    }
  }
  minY = Math.max(minY, maxY - 7); // clamp extreme numerical tail
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const xAt = (lx) => pad.left + ((lx - minX) / spanX) * pw;
  const yAt = (ly) => pad.top + (1 - (Math.max(minY, Math.min(maxY, ly)) - minY) / spanY) * ph;

  // Grid & log ticks
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let t = 0; t <= 4; t++) {
    const frac = t / 4;
    const ly = maxY - frac * (maxY - minY);
    const y = pad.top + frac * ph;
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + pw, y);
    ctx.stroke();
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(`1e${ly.toFixed(1)}`, pad.left - 6, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const r of [1, 2, 5, 10, 20, 50, 100, 250]) {
    const lx = Math.log10(r);
    if (lx < minX - 0.01 || lx > maxX + 0.01) continue;
    const x = xAt(lx);
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(String(r), x, pad.top + ph + 7);
  }

  // Draw non-active layers first, then active layer on top
  valid.forEach((item, idx) => {
    const isActive = item.name === activeLayer;
    if (isActive) return;
    const t = valid.length > 1 ? idx / (valid.length - 1) : 0.5;
    ctx.strokeStyle = `rgba(${Math.round(80 + 80 * t)}, ${Math.round(140 + 60 * t)}, 235, 0.42)`;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    item.pts.forEach(([lx, ly], i) => {
      if (i === 0) ctx.moveTo(xAt(lx), yAt(ly));
      else ctx.lineTo(xAt(lx), yAt(ly));
    });
    ctx.stroke();
  });

  const active = valid.find((v) => v.name === activeLayer);
  if (active) {
    ctx.strokeStyle = "#f5c451";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    active.pts.forEach(([lx, ly], i) => {
      if (i === 0) ctx.moveTo(xAt(lx), yAt(ly));
      else ctx.lineTo(xAt(lx), yAt(ly));
    });
    ctx.stroke();
  }

  return {
    hitTest() {
      return null;
    },
  };
}

/**
 * Overlaid Log-Log Eigenspectrum comparing Run A (dashed) vs Run B (solid) at a matched layer.
 */
export function drawDualLogLogSpectrum(
  canvas,
  { ranksA = [], valsA = [], ranksB = [], valsB = [] } = {}
) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { left: 48, right: 16, top: 14, bottom: 30 };
  const pw = Math.max(1, w - pad.left - pad.right);
  const ph = Math.max(1, h - pad.top - pad.bottom);

  const toPts = (ranks, vals) => {
    const pts = [];
    for (let i = 0; i < Math.min(ranks.length, vals.length); i++) {
      if (ranks[i] > 0 && vals[i] > 0) pts.push([Math.log10(ranks[i]), Math.log10(vals[i])]);
    }
    return pts;
  };
  const ptsA = toPts(ranksA, valsA);
  const ptsB = toPts(ranksB, valsB);
  const all = [...ptsA, ...ptsB];
  if (all.length < 2) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No spectrum data", w / 2, h / 2);
    return { hitTest: () => null };
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [lx, ly] of all) {
    if (lx < minX) minX = lx;
    if (lx > maxX) maxX = lx;
    if (ly < minY) minY = ly;
    if (ly > maxY) maxY = ly;
  }
  minY = Math.max(minY, maxY - 7);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const xAt = (lx) => pad.left + ((lx - minX) / spanX) * pw;
  const yAt = (ly) => pad.top + (1 - (Math.max(minY, Math.min(maxY, ly)) - minY) / spanY) * ph;

  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let t = 0; t <= 4; t++) {
    const frac = t / 4;
    const ly = maxY - frac * (maxY - minY);
    const y = pad.top + frac * ph;
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + pw, y);
    ctx.stroke();
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(`1e${ly.toFixed(1)}`, pad.left - 6, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const r of [1, 2, 5, 10, 20, 50, 100, 250]) {
    const lx = Math.log10(r);
    if (lx < minX - 0.01 || lx > maxX + 0.01) continue;
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(String(r), xAt(lx), pad.top + ph + 7);
  }

  const drawCurve = (pts, color, dashed) => {
    if (pts.length < 2) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = dashed ? 2 : 2.5;
    ctx.setLineDash(dashed ? [5, 4] : []);
    ctx.beginPath();
    pts.forEach(([lx, ly], i) => {
      if (i === 0) ctx.moveTo(xAt(lx), yAt(ly));
      else ctx.lineTo(xAt(lx), yAt(ly));
    });
    ctx.stroke();
    ctx.setLineDash([]);
  };
  drawCurve(ptsA, "#94a3b8", true);
  drawCurve(ptsB, "#34d399", false);
  return { hitTest: () => null };
}

/**
 * Overlaid Log-Log Eigenspectrum for N runs (each {label, color, dashed, ranks, values}).
 */
export function drawMultiLogLogSpectrum(canvas, { curves = [] } = {}) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { left: 48, right: 16, top: 14, bottom: 30 };
  const pw = Math.max(1, w - pad.left - pad.right);
  const ph = Math.max(1, h - pad.top - pad.bottom);

  const parsed = curves
    .map((c) => {
      const pts = [];
      const r = c.ranks || [];
      const v = c.values || [];
      for (let i = 0; i < Math.min(r.length, v.length); i++) {
        if (r[i] > 0 && v[i] > 0) pts.push([Math.log10(r[i]), Math.log10(v[i])]);
      }
      return { ...c, pts };
    })
    .filter((c) => c.pts.length >= 2);

  if (!parsed.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No spectrum data", w / 2, h / 2);
    return { hitTest: () => null };
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const c of parsed) {
    for (const [lx, ly] of c.pts) {
      if (lx < minX) minX = lx;
      if (lx > maxX) maxX = lx;
      if (ly < minY) minY = ly;
      if (ly > maxY) maxY = ly;
    }
  }
  minY = Math.max(minY, maxY - 7);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const xAt = (lx) => pad.left + ((lx - minX) / spanX) * pw;
  const yAt = (ly) => pad.top + (1 - (Math.max(minY, Math.min(maxY, ly)) - minY) / spanY) * ph;

  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let t = 0; t <= 4; t++) {
    const frac = t / 4;
    const ly = maxY - frac * (maxY - minY);
    const y = pad.top + frac * ph;
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + pw, y);
    ctx.stroke();
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(`1e${ly.toFixed(1)}`, pad.left - 6, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const r of [1, 2, 5, 10, 20, 50, 100, 250]) {
    const lx = Math.log10(r);
    if (lx < minX - 0.01 || lx > maxX + 0.01) continue;
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(String(r), xAt(lx), pad.top + ph + 7);
  }

  for (const c of parsed) {
    ctx.strokeStyle = c.color || "#60a5fa";
    ctx.lineWidth = c.dashed ? 1.8 : 2.3;
    ctx.setLineDash(c.dashed ? [5, 4] : []);
    ctx.beginPath();
    c.pts.forEach(([lx, ly], i) => {
      if (i === 0) ctx.moveTo(xAt(lx), yAt(ly));
      else ctx.lineTo(xAt(lx), yAt(ly));
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }
  return { hitTest: () => null };
}

/**
 * 2D Heatmap with colorbar, hover exact values, and click cell callback.
 * Used for both Unbiased CKA Matrix (S x S) and Training Evolution (steps x layers).
 */
function divergingColor(t) {
  const v = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0.5));
  // Diverging rose-red (-1) -> calm dark slate (0) -> emerald (+1)
  const stops = [
    [225, 45, 86],
    [138, 42, 72],
    [28, 39, 59],
    [26, 118, 102],
    [42, 208, 148],
  ];
  const scaled = v * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - i;
  const a = stops[i];
  const b = stops[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * frac);
  const g = Math.round(a[1] + (b[1] - a[1]) * frac);
  const bl = Math.round(a[2] + (b[2] - a[2]) * frac);
  return `rgb(${r},${g},${bl})`;
}

export function drawHeatmap(
  canvas,
  {
    rowLabels = [],
    colLabels = [],
    matrix = [],
    minVal = 0,
    maxVal = 1,
    autoRange = false,
    activeRow = -1,
    colormap = "sequential",
  } = {}
) {
  const { ctx, w, h } = setupCanvas(canvas);
  const maxRowLen = rowLabels.reduce((m, s) => Math.max(m, shortLayer(s).length), 4);
  const leftPad = Math.min(104, Math.max(66, Math.round(maxRowLen * 6.4 + 14)));
  const pad = { left: leftPad, right: 56, top: 12, bottom: 64 };
  const gw = Math.max(1, w - pad.left - pad.right);
  const gh = Math.max(1, h - pad.top - pad.bottom);

  const nRows = rowLabels.length;
  const nCols = colLabels.length;
  if (!nRows || !nCols || !matrix.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Not enough data", w / 2, h / 2);
    return { hitTest: () => null };
  }

  let lo = minVal;
  let hi = maxVal;
  if (autoRange) {
    const vals = matrix.flat().filter((v) => typeof v === "number" && Number.isFinite(v));
    if (vals.length) {
      lo = Math.min(...vals);
      hi = Math.max(...vals);
      if (hi - lo < 1e-6) {
        lo -= 0.5;
        hi += 0.5;
      }
    }
  }
  const span = hi - lo || 1;
  const cw = gw / nCols;
  const ch = gh / nRows;
  const gap = Math.max(nRows, nCols) > 14 ? 0.5 : 1.5;

  const colorAt = colormap === "diverging" ? divergingColor : infernoColor;
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      const val = matrix[r]?.[c];
      if (val === null || val === undefined || !Number.isFinite(val)) {
        ctx.fillStyle = "#111a2c";
      } else {
        ctx.fillStyle = colorAt((val - lo) / span);
      }
      ctx.fillRect(pad.left + c * cw, pad.top + r * ch, Math.max(1, cw - gap), Math.max(1, ch - gap));
    }
    if (r === activeRow) {
      ctx.strokeStyle = "#f5c451";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(pad.left - 1, pad.top + r * ch - 0.5, gw + 2, ch);
    }
  }

  // Row labels
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const rStride = Math.max(1, Math.ceil(nRows / 14));
  for (let r = 0; r < nRows; r++) {
    if (r % rStride !== 0 && r !== nRows - 1 && r !== activeRow) continue;
    ctx.fillStyle = r === activeRow ? "#f5c451" : "#8ea0b8";
    ctx.fillText(shortLayer(rowLabels[r]), pad.left - 6, pad.top + (r + 0.5) * ch);
  }

  // Column labels (angled slightly for readability)
  const cStride = Math.max(1, Math.ceil(nCols / 12));
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let c = 0; c < nCols; c++) {
    if (c % cStride !== 0 && c !== nCols - 1) continue;
    ctx.save();
    ctx.translate(pad.left + (c + 0.5) * cw, pad.top + gh + 8);
    ctx.rotate(-Math.PI / 5);
    ctx.fillStyle = "#8ea0b8";
    ctx.fillText(shortLayer(colLabels[c]), 0, 0);
    ctx.restore();
  }

  // Colorbar on right
  const cbX = pad.left + gw + 10;
  const cbW = 10;
  for (let y = 0; y < gh; y++) {
    const t = 1 - y / Math.max(1, gh - 1);
    ctx.fillStyle = colorAt(t);
    ctx.fillRect(cbX, pad.top + y, cbW, 1.5);
  }
  ctx.fillStyle = "#8ea0b8";
  ctx.font = "9px ui-monospace, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(fmt(hi, 2), cbX + cbW + 4, pad.top);
  ctx.textBaseline = "bottom";
  ctx.fillText(fmt(lo, 2), cbX + cbW + 4, pad.top + gh);

  return {
    hitTest(mx, my) {
      if (mx < pad.left || mx > pad.left + gw || my < pad.top || my > pad.top + gh) return null;
      const col = Math.min(nCols - 1, Math.max(0, Math.floor((mx - pad.left) / cw)));
      const row = Math.min(nRows - 1, Math.max(0, Math.floor((my - pad.top) / ch)));
      const val = matrix[row]?.[col];
      return {
        row,
        col,
        rowLabel: rowLabels[row],
        colLabel: colLabels[col],
        value: val,
        html: `<strong>${rowLabels[row]}</strong> × <strong>${colLabels[col]}</strong><br>Value: <span class="mono">${fmt(val)}</span>`,
      };
    },
  };
}

/**
 * Token / spatial norm bar or 2D grid map for a selected sample.
 */
export function drawTokenMap(canvas, tokenNorms, spatialGrid = null) {
  const { ctx, w, h } = setupCanvas(canvas);
  if (!Array.isArray(tokenNorms) || !tokenNorms.length) return;
  const maxVal = Math.max(...tokenNorms, 1e-8);
  const med = [...tokenNorms].sort((a, b) => a - b)[Math.floor(tokenNorms.length / 2)] || 1e-8;

  if (Array.isArray(spatialGrid) && spatialGrid.length === 2 && spatialGrid[0] * spatialGrid[1] === tokenNorms.length) {
    const [rows, cols] = spatialGrid;
    const size = Math.min(w, h) - 8;
    const ox = (w - size) / 2;
    const oy = (h - size) / 2;
    const cw = size / cols;
    const ch = size / rows;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = tokenNorms[r * cols + c] / maxVal;
        ctx.fillStyle = infernoColor(v);
        ctx.fillRect(ox + c * cw, oy + r * ch, Math.max(1, cw - 0.5), Math.max(1, ch - 0.5));
      }
    }
    return;
  }

  // 1D sequence token norm bars (highlight outliers > 3x median in coral)
  const pad = { left: 8, right: 8, top: 8, bottom: 16 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;
  const bw = pw / tokenNorms.length;
  tokenNorms.forEach((val, idx) => {
    const bh = Math.max(2, (val / maxVal) * ph);
    const isOutlier = val > med * 3.0;
    ctx.fillStyle = isOutlier ? "#f43f5e" : "#60a5fa";
    ctx.fillRect(pad.left + idx * bw + 0.5, pad.top + ph - bh, Math.max(1.5, bw - 1), bh);
  });
  ctx.fillStyle = "#8ea0b8";
  ctx.font = "9px ui-monospace, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillText(`tokens: ${tokenNorms.length} · max/med: ${fmt(maxVal / med, 1)}x`, pad.left, h - 4);
}
