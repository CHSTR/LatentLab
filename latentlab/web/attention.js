/**
 * Canvas renderers for the Attention workspace tab.
 * Pure helpers: no DOM queries beyond the canvas/context passed in.
 */

export function attentionColor(t) {
  const v = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  const stops = [
    [10, 18, 38],
    [26, 76, 132],
    [38, 148, 168],
    [234, 165, 48],
    [255, 241, 138],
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

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(180, Math.round(rect.width || canvas.clientWidth || 480));
  const h = Math.max(120, Math.round(rect.height || canvas.clientHeight || 320));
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

function selectedMap(maps, head) {
  if (!Array.isArray(maps) || !maps.length) return [];
  if (head !== null && head !== undefined && maps[head]) return maps[head];
  const len = maps[0].length;
  const avg = new Array(len).fill(0);
  for (const m of maps) {
    for (let i = 0; i < len; i += 1) avg[i] += Number(m[i]) || 0;
  }
  return avg.map((v) => v / maps.length);
}

function drawLabel(ctx, text, x, y, color = "#94a3b8", size = 11) {
  ctx.fillStyle = color;
  ctx.font = `${size}px Inter, sans-serif`;
  ctx.fillText(text, x, y);
}

export function drawAttentionOverlay(
  canvas,
  { image = null, maps = [], grid = [14, 14], head = null, alpha = 0.6 } = {}
) {
  const { ctx, w, h } = setupCanvas(canvas);
  const gh = Math.max(1, Number(grid?.[0]) || 14);
  const gw = Math.max(1, Number(grid?.[1]) || 14);
  const map = selectedMap(maps, head);
  const pad = 16;
  const side = Math.max(40, Math.min(w, h) - 2 * pad);
  const x0 = (w - side) / 2;
  const y0 = (h - side) / 2;

  ctx.fillStyle = "#0d1728";
  ctx.fillRect(x0, y0, side, side);
  if (image && image.complete && image.naturalWidth > 0) {
    const iw = image.naturalWidth;
    const ih = image.naturalHeight;
    const scale = Math.min(side / iw, side / ih);
    const dw = iw * scale;
    const dh = ih * scale;
    ctx.drawImage(image, x0 + (side - dw) / 2, y0 + (side - dh) / 2, dw, dh);
  } else {
    drawLabel(ctx, "Sin miniatura disponible", x0 + 12, y0 + 24, "#94a3b8", 12);
  }

  const maxVal = map.length ? Math.max(...map.map((v) => Number(v) || 0)) : 0;
  const cw = side / gw;
  const ch = side / gh;
  if (map.length === gh * gw && maxVal > 0) {
    ctx.save();
    ctx.globalAlpha = Math.min(1, Math.max(0.05, Number(alpha) || 0.6));
    for (let r = 0; r < gh; r += 1) {
      for (let c = 0; c < gw; c += 1) {
        const val = Number(map[r * gw + c]) || 0;
        if (val <= 0) continue;
        ctx.fillStyle = attentionColor(val / maxVal);
        ctx.fillRect(x0 + c * cw, y0 + r * ch, cw + 0.5, ch + 0.5);
      }
    }
    ctx.restore();
  } else if (maxVal <= 0) {
    drawLabel(ctx, "Atención nula en esta fila", x0 + 12, y0 + side - 12, "#94a3b8", 12);
  }

  ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
  ctx.lineWidth = 1;
  for (let c = 0; c <= gw; c += 1) {
    ctx.beginPath();
    ctx.moveTo(x0 + c * cw, y0);
    ctx.lineTo(x0 + c * cw, y0 + side);
    ctx.stroke();
  }
  for (let r = 0; r <= gh; r += 1) {
    ctx.beginPath();
    ctx.moveTo(x0, y0 + r * ch);
    ctx.lineTo(x0 + side, y0 + r * ch);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
  ctx.strokeRect(x0, y0, side, side);

  const headLabel = head === null || head === undefined ? "media de cabezas" : `cabeza h${head}`;
  const footY = h - 8;
  drawLabel(ctx, `${headLabel} · max p=${maxVal.toFixed(3)}`, x0, Math.min(footY, y0 + side + 16), "#cbd5e1", 11);
}

export function drawHeadGrid(
  canvas,
  { maps = [], grid = [14, 14], selected = null } = {}
) {
  const { ctx, w, h } = setupCanvas(canvas);
  const heads = Math.max(1, Array.isArray(maps) ? maps.length : 0);
  const gh = Math.max(1, Number(grid?.[0]) || 14);
  const gw = Math.max(1, Number(grid?.[1]) || 14);
  const gap = 12;
  const slotW = (w - gap * (heads + 1)) / heads;
  const side = Math.max(24, Math.min(slotW, h - 34));
  const sharedMax = maps.length
    ? Math.max(...maps.flat().map((v) => Number(v) || 0))
    : 0;
  const hits = [];
  for (let head = 0; head < heads; head += 1) {
    const slotX = gap + head * (slotW + gap);
    const x0 = slotX + (slotW - side) / 2;
    const y0 = 22 + Math.max(0, (h - 34 - side) / 2);
    ctx.fillStyle = "#0d1728";
    ctx.fillRect(x0, y0, side, side);
    const map = maps[head] || [];
    if (map.length === gh * gw && sharedMax > 0) {
      const cw = side / gw;
      const ch = side / gh;
      for (let r = 0; r < gh; r += 1) {
        for (let c = 0; c < gw; c += 1) {
          const val = Number(map[r * gw + c]) || 0;
          if (val <= 0) continue;
          ctx.fillStyle = attentionColor(val / sharedMax);
          ctx.fillRect(x0 + c * cw, y0 + r * ch, cw + 0.5, ch + 0.5);
        }
      }
    }
    ctx.lineWidth = selected === head ? 2 : 1;
    ctx.strokeStyle = selected === head ? "#38bdf8" : "rgba(148, 163, 184, 0.35)";
    ctx.strokeRect(x0, y0, side, side);
    drawLabel(
      ctx,
      `h${head}${selected === head ? " · seleccionada" : ""}`,
      x0,
      15,
      selected === head ? "#38bdf8" : "#cbd5e1",
      11
    );
    hits.push({ x0: slotX, y0: 0, x1: slotX + slotW, y1: h, head });
  }
  return hits;
}
