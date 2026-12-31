/**
 * Publication-grade Line Chart (Canvas 2D + crisp vector SVG generator).
 * Supports CI shaded bands, dashed baselines, hover crosshair tooltips, click handlers,
 * and seamless Dark / Paper Light themes.
 */
import { getPalette } from "../core/colors.js";
import { escXml } from "../core/export.js";

function niceBounds(values, forceMin = null, forceMax = null) {
  const finite = values.filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v))).map(Number);
  if (!finite.length) return [forceMin ?? 0, forceMax ?? 1];
  let lo = forceMin !== null ? forceMin : Math.min(...finite);
  let hi = forceMax !== null ? forceMax : Math.max(...finite);
  if (Math.abs(hi - lo) < 1e-9) {
    lo -= 0.5;
    hi += 0.5;
  } else {
    const pad = (hi - lo) * 0.08;
    if (forceMin === null) lo -= pad;
    if (forceMax === null) hi += pad;
  }
  return [lo, hi];
}

function fmtTick(v) {
  if (!Number.isFinite(v)) return "";
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

let sharedTipEl = null;
function getTooltipEl() {
  if (!sharedTipEl) {
    sharedTipEl = document.createElement("div");
    sharedTipEl.className = "hover-tooltip";
    sharedTipEl.hidden = true;
    document.body.appendChild(sharedTipEl);
  }
  return sharedTipEl;
}

export function drawLineChart(canvas, spec) {
  if (!canvas) return;
  const pal = getPalette();
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(240, Math.round(rect.width || canvas.clientWidth || 480));
  const H = Math.max(160, Math.round(rect.height || canvas.clientHeight || 260));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  const xLabels = spec.xLabels || [];
  const series = spec.series || [];
  const hLines = spec.hLines || [];
  const pad = { l: spec.yTitle ? 64 : 50, r: 36, t: 18, b: 42 };
  const pw = Math.max(40, W - pad.l - pad.r);
  const ph = Math.max(40, H - pad.t - pad.b);

  if (!xLabels.length || !series.length) {
    ctx.fillStyle = pal.muted;
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(spec.emptyText || "No data available", W / 2, H / 2);
    return;
  }

  const allY = [];
  for (const s of series) {
    for (const v of s.values || []) allY.push(v);
    for (const v of s.ciLow || []) allY.push(v);
    for (const v of s.ciHigh || []) allY.push(v);
  }
  for (const hl of hLines) allY.push(hl.y);
  const [yMin, yMax] = niceBounds(allY, spec.yMin ?? null, spec.yMax ?? null);

  const n = xLabels.length;
  const xAt = (i) => (n === 1 ? pad.l + pw / 2 : pad.l + (i / (n - 1)) * pw);
  const yAt = (v) => pad.t + ph * (1 - (v - yMin) / (yMax - yMin));

  // Horizontal grid + Y ticks
  const nTicks = 5;
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  ctx.font = "10.5px ui-monospace, Menlo, monospace";
  ctx.fillStyle = pal.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= nTicks; i++) {
    const val = yMin + ((yMax - yMin) * i) / nTicks;
    const yy = yAt(val);
    ctx.beginPath();
    ctx.moveTo(pad.l, yy);
    ctx.lineTo(W - pad.r, yy);
    ctx.stroke();
    ctx.fillText(fmtTick(val), pad.l - 7, yy);
  }

  // Reference horizontal lines (drawn behind data; pills drawn after data for clean legibility)
  for (const hl of hLines) {
    if (hl.y < yMin || hl.y > yMax) continue;
    const yy = yAt(hl.y);
    ctx.save();
    ctx.strokeStyle = hl.color || pal.muted;
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(pad.l, yy);
    ctx.lineTo(W - pad.r, yy);
    ctx.stroke();
    ctx.restore();
  }

  // Highlighted X index (e.g., active layer or horizon)
  if (typeof spec.activeIdx === "number" && spec.activeIdx >= 0 && spec.activeIdx < n) {
    const xx = xAt(spec.activeIdx);
    ctx.save();
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xx, pad.t);
    ctx.lineTo(xx, pad.t + ph);
    ctx.stroke();
    ctx.restore();
  }

  // Draw CI bands first
  for (const s of series) {
    if (!s.ciLow || !s.ciHigh) continue;
    const ptsTop = [];
    const ptsBot = [];
    for (let i = 0; i < n; i++) {
      const lo = s.ciLow[i];
      const hi = s.ciHigh[i];
      if (Number.isFinite(lo) && Number.isFinite(hi)) {
        ptsTop.push([xAt(i), yAt(hi)]);
        ptsBot.push([xAt(i), yAt(lo)]);
      }
    }
    if (ptsTop.length >= 2) {
      ctx.save();
      ctx.fillStyle = s.color;
      ctx.globalAlpha = pal.light ? 0.14 : 0.18;
      ctx.beginPath();
      ptsTop.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      for (let i = ptsBot.length - 1; i >= 0; i--) ctx.lineTo(ptsBot[i][0], ptsBot[i][1]);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }

  // Draw lines + markers
  for (const s of series) {
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2.1;
    if (s.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = s.values[i];
      if (v === null || v === undefined || !Number.isFinite(Number(v))) {
        started = false;
        continue;
      }
      const x = xAt(i);
      const y = yAt(Number(v));
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);

    if (n <= 24 && !s.hideDots) {
      ctx.fillStyle = s.color;
      for (let i = 0; i < n; i++) {
        const v = s.values[i];
        if (v === null || v === undefined || !Number.isFinite(Number(v))) continue;
        ctx.beginPath();
        ctx.arc(xAt(i), yAt(Number(v)), s.dashed ? 2.5 : 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  // Reference horizontal line pill labels drawn ON TOP of curves with crisp opaque badge
  for (const hl of hLines) {
    if (!hl.label || hl.y < yMin || hl.y > yMax) continue;
    const yy = yAt(hl.y);
    ctx.save();
    ctx.font = "9.5px ui-monospace, Menlo, monospace";
    const tw = ctx.measureText(hl.label).width + 10;
    const lx = W - pad.r - tw - 2;
    const ly = Math.max(pad.t + 14, yy - 4);
    ctx.fillStyle = pal.bg;
    ctx.globalAlpha = 0.94;
    ctx.fillRect(lx, ly - 12, tw, 13);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = hl.color || pal.muted;
    ctx.lineWidth = 0.7;
    ctx.strokeRect(lx, ly - 12, tw, 13);
    ctx.fillStyle = hl.color || pal.muted;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(hl.label, lx + 5, ly - 1);
    ctx.restore();
  }

  // X labels (smart stride to prevent overlap)
  ctx.fillStyle = pal.muted;
  ctx.font = "10.5px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const maxLabels = Math.max(2, Math.floor(pw / 68));
  const stride = Math.max(1, Math.ceil(n / maxLabels));
  for (let i = 0; i < n; i++) {
    if (i % stride !== 0 && i !== n - 1) continue;
    let lbl = String(xLabels[i]);
    if (lbl.length > 13) lbl = lbl.slice(0, 11) + "…";
    ctx.fillText(lbl, xAt(i), pad.t + ph + 7);
  }

  // Axis titles
  if (spec.xTitle) {
    ctx.fillStyle = pal.muted;
    ctx.font = "10.5px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(spec.xTitle, pad.l + pw / 2, H - 13);
  }
  if (spec.yTitle) {
    ctx.save();
    ctx.translate(14, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = pal.muted;
    ctx.font = "10.5px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(spec.yTitle, 0, 0);
    ctx.restore();
  }

  // Store layout metadata on canvas for hover / click interaction & SVG export
  canvas.__llSpec = spec;
  canvas.__llGeom = { W, H, pad, pw, ph, n, xAt, yAt, yMin, yMax };

  if (!canvas.__llBound) {
    canvas.__llBound = true;
    canvas.addEventListener("mousemove", (ev) => {
      const sp = canvas.__llSpec;
      const g = canvas.__llGeom;
      if (!sp || !g || !sp.xLabels?.length) return;
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left;
      const rel = (mx - g.pad.l) / Math.max(g.pw, 1);
      if (rel < -0.04 || rel > 1.04) {
        getTooltipEl().hidden = true;
        return;
      }
      const idx = Math.max(0, Math.min(g.n - 1, Math.round(rel * (g.n - 1))));
      const lines = [`${sp.xLabels[idx]}`];
      for (const s of sp.series || []) {
        const v = s.values?.[idx];
        if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
          let txt = `${s.name}: ${Number(v).toFixed(3)}`;
          if (s.ciLow && s.ciHigh && Number.isFinite(s.ciLow[idx]) && Number.isFinite(s.ciHigh[idx])) {
            txt += ` [${s.ciLow[idx].toFixed(2)}, ${s.ciHigh[idx].toFixed(2)}]`;
          }
          lines.push(txt);
        }
      }
      const tip = getTooltipEl();
      tip.textContent = lines.join("\n");
      tip.style.left = `${Math.min(window.innerWidth - 260, ev.clientX + 14)}px`;
      tip.style.top = `${Math.max(8, ev.clientY - 20)}px`;
      tip.hidden = false;
    });
    canvas.addEventListener("mouseleave", () => {
      getTooltipEl().hidden = true;
    });
    canvas.addEventListener("click", (ev) => {
      const sp = canvas.__llSpec;
      const g = canvas.__llGeom;
      if (!sp || !g || typeof sp.onClick !== "function") return;
      const r = canvas.getBoundingClientRect();
      const rel = (ev.clientX - r.left - g.pad.l) / Math.max(g.pw, 1);
      if (rel < 0 || rel > 1) return;
      const idx = Math.max(0, Math.min(g.n - 1, Math.round(rel * (g.n - 1))));
      sp.onClick(idx, sp.xLabels[idx]);
    });
  }
}

export function buildLineChartSVG(spec, width = 640, height = 340) {
  const pal = getPalette();
  const xLabels = spec.xLabels || [];
  const series = spec.series || [];
  const hLines = spec.hLines || [];
  const pad = { l: 68, r: 36, t: 30, b: 48 };
  const pw = width - pad.l - pad.r;
  const ph = height - pad.t - pad.b;

  const allY = [];
  for (const s of series) {
    for (const v of s.values || []) allY.push(v);
    for (const v of s.ciLow || []) allY.push(v);
    for (const v of s.ciHigh || []) allY.push(v);
  }
  for (const hl of hLines) allY.push(hl.y);
  const [yMin, yMax] = niceBounds(allY, spec.yMin ?? null, spec.yMax ?? null);
  const n = Math.max(1, xLabels.length);
  const xAt = (i) => (n === 1 ? pad.l + pw / 2 : pad.l + (i / (n - 1)) * pw);
  const yAt = (v) => pad.t + ph * (1 - (v - yMin) / (yMax - yMin));

  const out = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    `<rect width="100%" height="100%" fill="${pal.bg}"/>`,
  ];

  if (spec.title) {
    out.push(
      `<text x="${pad.l}" y="19" fill="${pal.text}" font-family="Inter, sans-serif" font-size="13" font-weight="600">${escXml(spec.title)}</text>`
    );
  }

  for (let i = 0; i <= 5; i++) {
    const val = yMin + ((yMax - yMin) * i) / 5;
    const yy = yAt(val);
    out.push(`<line x1="${pad.l}" y1="${yy.toFixed(1)}" x2="${width - pad.r}" y2="${yy.toFixed(1)}" stroke="${pal.grid}" stroke-width="1"/>`);
    out.push(
      `<text x="${pad.l - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="${pal.muted}" font-family="ui-monospace, Menlo, monospace" font-size="10.5">${fmtTick(val)}</text>`
    );
  }

  for (const hl of hLines) {
    if (hl.y < yMin || hl.y > yMax) continue;
    const yy = yAt(hl.y).toFixed(1);
    out.push(`<line x1="${pad.l}" y1="${yy}" x2="${width - pad.r}" y2="${yy}" stroke="${hl.color || pal.muted}" stroke-dasharray="4 4" stroke-width="1.2"/>`);
  }

  for (const s of series) {
    if (s.ciLow && s.ciHigh) {
      const top = [];
      const bot = [];
      for (let i = 0; i < n; i++) {
        if (Number.isFinite(s.ciLow[i]) && Number.isFinite(s.ciHigh[i])) {
          top.push(`${xAt(i).toFixed(1)},${yAt(s.ciHigh[i]).toFixed(1)}`);
          bot.push(`${xAt(i).toFixed(1)},${yAt(s.ciLow[i]).toFixed(1)}`);
        }
      }
      if (top.length >= 2) {
        out.push(
          `<polygon points="${top.concat(bot.reverse()).join(" ")}" fill="${s.color}" fill-opacity="0.16"/>`
        );
      }
    }
    const pts = [];
    for (let i = 0; i < n; i++) {
      const v = s.values?.[i];
      if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
        pts.push(`${xAt(i).toFixed(1)},${yAt(Number(v)).toFixed(1)}`);
      }
    }
    if (pts.length >= 2) {
      const dash = s.dashed ? ' stroke-dasharray="5 4"' : "";
      out.push(
        `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2.1}"${dash} points="${pts.join(" ")}"/>`
      );
    }
  }

  const maxLabels = Math.max(2, Math.floor(pw / 72));
  const stride = Math.max(1, Math.ceil(n / maxLabels));
  for (let i = 0; i < n; i++) {
    if (i % stride !== 0 && i !== n - 1) continue;
    out.push(
      `<text x="${xAt(i).toFixed(1)}" y="${(pad.t + ph + 18).toFixed(1)}" text-anchor="middle" fill="${pal.muted}" font-family="ui-monospace, Menlo, monospace" font-size="10.5">${escXml(xLabels[i])}</text>`
    );
  }

  if (spec.xTitle) {
    out.push(
      `<text x="${(pad.l + pw / 2).toFixed(1)}" y="${height - 10}" text-anchor="middle" fill="${pal.muted}" font-family="Inter, sans-serif" font-size="11">${escXml(spec.xTitle)}</text>`
    );
  }
  if (spec.yTitle) {
    out.push(
      `<text x="15" y="${(pad.t + ph / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90 15 ${(pad.t + ph / 2).toFixed(1)})" fill="${pal.muted}" font-family="Inter, sans-serif" font-size="11">${escXml(spec.yTitle)}</text>`
    );
  }

  // Inline legend at top right
  let lx = width - pad.r;
  for (let i = series.length - 1; i >= 0; i--) {
    const s = series[i];
    const lbl = String(s.name || "");
    const w = Math.max(48, lbl.length * 6.5 + 22);
    lx -= w;
    out.push(`<line x1="${lx}" y1="14" x2="${lx + 12}" y2="14" stroke="${s.color}" stroke-width="2.2"${s.dashed ? ' stroke-dasharray="4 3"' : ""}/>`);
    out.push(`<text x="${lx + 16}" y="18" fill="${pal.text}" font-family="Inter, sans-serif" font-size="10.5">${escXml(lbl)}</text>`);
  }

  out.push("</svg>");
  return out.join("\n");
}
