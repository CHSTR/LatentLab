/**
 * Crisp Canvas 2D + SVG Heatmap for CKA similarity matrices, step x depth evolution,
 * and latent vector grids (z_real, z_imag, |z_imag - z_real|).
 */
import { getPalette, infernoColor, rdbuColor, viridisColor } from "../core/colors.js";
import { escXml } from "../core/export.js";

function mapColor(t, cmap) {
  if (cmap === "rdbu") return rdbuColor(t * 2 - 1);
  if (cmap === "inferno") return infernoColor(t);
  return viridisColor(t);
}

export function drawHeatmap(canvas, spec) {
  if (!canvas) return;
  const pal = getPalette();
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(200, Math.round(rect.width || canvas.clientWidth || 380));
  const H = Math.max(150, Math.round(rect.height || canvas.clientHeight || 280));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, W, H);

  const matrix = spec.matrix || [];
  const rows = matrix.length;
  const cols = rows ? (matrix[0] || []).length : 0;
  if (!rows || !cols) {
    ctx.fillStyle = pal.muted;
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(spec.emptyText || "No matrix data", W / 2, H / 2);
    return;
  }

  const rowLabels = spec.rowLabels || [];
  const colLabels = spec.colLabels || [];
  const showAxes = rowLabels.length > 0 || colLabels.length > 0;
  const pad = showAxes
    ? { l: 82, r: 16, t: 16, b: 48 }
    : { l: 8, r: 8, t: 8, b: 8 };
  const pw = Math.max(40, W - pad.l - pad.r);
  const ph = Math.max(40, H - pad.t - pad.b);
  const cw = pw / cols;
  const ch = ph / rows;

  const flat = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = matrix[r][c];
      if (v !== null && v !== undefined && Number.isFinite(Number(v))) flat.push(Number(v));
    }
  }
  let vMin = spec.min ?? (flat.length ? Math.min(...flat) : 0);
  let vMax = spec.max ?? (flat.length ? Math.max(...flat) : 1);
  if (Math.abs(vMax - vMin) < 1e-9) vMax = vMin + 1;
  const cmap = spec.cmap || "viridis";

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const raw = matrix[r][c];
      const x = pad.l + c * cw;
      const y = pad.t + r * ch;
      if (raw === null || raw === undefined || !Number.isFinite(Number(raw))) {
        ctx.fillStyle = pal.grid;
        ctx.fillRect(x, y, Math.ceil(cw), Math.ceil(ch));
        continue;
      }
      const t = Math.max(0, Math.min(1, (Number(raw) - vMin) / (vMax - vMin)));
      const [cr, cg, cb] = mapColor(t, cmap);
      ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
      ctx.fillRect(x, y, Math.ceil(cw), Math.ceil(ch));

      if (spec.showValues && cw >= 28 && ch >= 18) {
        const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
        ctx.fillStyle = lum > 145 ? "#0f172a" : "#f8fafc";
        ctx.font = "10px ui-monospace, Menlo, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(Number(raw).toFixed(2), x + cw / 2, y + ch / 2);
      }
    }
  }

  if (showAxes) {
    ctx.fillStyle = pal.muted;
    ctx.font = "10.5px ui-monospace, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const rStride = Math.max(1, Math.ceil(rows / 14));
    for (let r = 0; r < rows; r += rStride) {
      let lbl = String(rowLabels[r] ?? r);
      if (lbl.length > 11) lbl = lbl.slice(0, 10) + "…";
      ctx.fillText(lbl, pad.l - 6, pad.t + (r + 0.5) * ch);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const cStride = Math.max(1, Math.ceil(cols / 10));
    for (let c = 0; c < cols; c += cStride) {
      let lbl = String(colLabels[c] ?? c);
      if (lbl.length > 9) lbl = lbl.slice(0, 8) + "…";
      ctx.fillText(lbl, pad.l + (c + 0.5) * cw, pad.t + ph + 7);
    }
  }

  canvas.__hmSpec = spec;
  canvas.__hmGeom = { pad, cw, ch, rows, cols };
  if (!canvas.__hmBound) {
    canvas.__hmBound = true;
    canvas.addEventListener("click", (ev) => {
      const sp = canvas.__hmSpec;
      const g = canvas.__hmGeom;
      if (!sp || !g || typeof sp.onCellClick !== "function") return;
      const r = canvas.getBoundingClientRect();
      const c = Math.floor((ev.clientX - r.left - g.pad.l) / g.cw);
      const row = Math.floor((ev.clientY - r.top - g.pad.t) / g.ch);
      if (row >= 0 && row < g.rows && c >= 0 && c < g.cols) {
        sp.onCellClick(row, c, sp.rowLabels?.[row], sp.colLabels?.[c], sp.matrix[row][c]);
      }
    });
  }
}

export function buildHeatmapSVG(spec, width = 520, height = 420) {
  const pal = getPalette();
  const matrix = spec.matrix || [];
  const rows = matrix.length;
  const cols = rows ? matrix[0].length : 0;
  const pad = { l: 88, r: 20, t: 30, b: 52 };
  const pw = width - pad.l - pad.r;
  const ph = height - pad.t - pad.b;
  const cw = pw / Math.max(cols, 1);
  const ch = ph / Math.max(rows, 1);
  const vMin = spec.min ?? 0;
  const vMax = spec.max ?? 1;
  const cmap = spec.cmap || "viridis";

  const out = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
    `<rect width="100%" height="100%" fill="${pal.bg}"/>`,
  ];
  if (spec.title) {
    out.push(`<text x="${pad.l}" y="20" fill="${pal.text}" font-family="Inter, sans-serif" font-size="13" font-weight="600">${escXml(spec.title)}</text>`);
  }
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Number(matrix[r][c]);
      const t = Number.isFinite(v) ? Math.max(0, Math.min(1, (v - vMin) / Math.max(vMax - vMin, 1e-9))) : 0;
      const [cr, cg, cb] = mapColor(t, cmap);
      const x = (pad.l + c * cw).toFixed(1);
      const y = (pad.t + r * ch).toFixed(1);
      out.push(`<rect x="${x}" y="${y}" width="${(cw + 0.4).toFixed(1)}" height="${(ch + 0.4).toFixed(1)}" fill="rgb(${cr},${cg},${cb})"/>`);
      if (spec.showValues && cw >= 28 && ch >= 18 && Number.isFinite(v)) {
        const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
        out.push(
          `<text x="${(pad.l + (c + 0.5) * cw).toFixed(1)}" y="${(pad.t + (r + 0.5) * ch + 3.5).toFixed(1)}" text-anchor="middle" fill="${lum > 145 ? "#0f172a" : "#f8fafc"}" font-family="ui-monospace, Menlo, monospace" font-size="10">${v.toFixed(2)}</text>`
        );
      }
    }
  }
  for (let r = 0; r < rows; r++) {
    const lbl = spec.rowLabels?.[r] ?? String(r);
    out.push(
      `<text x="${pad.l - 6}" y="${(pad.t + (r + 0.5) * ch + 3.5).toFixed(1)}" text-anchor="end" fill="${pal.muted}" font-family="ui-monospace, Menlo, monospace" font-size="10">${escXml(lbl)}</text>`
    );
  }
  for (let c = 0; c < cols; c++) {
    const lbl = spec.colLabels?.[c] ?? String(c);
    out.push(
      `<text x="${(pad.l + (c + 0.5) * cw).toFixed(1)}" y="${(pad.t + ph + 16).toFixed(1)}" text-anchor="middle" fill="${pal.muted}" font-family="ui-monospace, Menlo, monospace" font-size="10">${escXml(lbl)}</text>`
    );
  }
  out.push("</svg>");
  return out.join("\n");
}
