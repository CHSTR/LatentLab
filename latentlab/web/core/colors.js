/**
 * Semantic color grammar shared across Canvas 2D charts, SVG exports, and Three.js scenes.
 * Automatically adapts between Dark Observatory and Paper Light themes.
 */

export function getTheme() {
  return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
}

export function getPalette() {
  const light = getTheme() === "light";
  return {
    light,
    bg: light ? "#ffffff" : "#0c1220",
    surface: light ? "#f8fafc" : "#11192b",
    text: light ? "#0f172a" : "#f1f5f9",
    muted: light ? "#64748b" : "#8b9bb4",
    grid: light ? "rgba(15, 23, 42, 0.09)" : "rgba(148, 163, 184, 0.13)",
    axis: light ? "rgba(15, 23, 42, 0.28)" : "rgba(148, 163, 184, 0.28)",
    real: light ? "#0284c7" : "#38bdf8",
    imag: light ? "#d97706" : "#f59e0b",
    goal: light ? "#ca8a04" : "#eab308",
    mode0: light ? "#7c3aed" : "#a78bfa",
    alert: light ? "#e11d48" : "#f43f5e",
    ok: light ? "#059669" : "#34d399",
    warn: light ? "#d97706" : "#f59e0b",
    runs: light
      ? ["#2563eb", "#db2777", "#0d9488", "#ea580c", "#7c3aed", "#65a30d"]
      : ["#60a5fa", "#f472b6", "#2dd4bf", "#fb923c", "#a78bfa", "#a3e635"],
    axes: {
      encoder: light ? "#7c3aed" : "#a78bfa",
      predictor: light ? "#d97706" : "#f59e0b",
      value_cost: light ? "#e11d48" : "#f43f5e",
      sampling: light ? "#0284c7" : "#38bdf8",
    },
  };
}

export function rdbuColor(t) {
  const v = Math.max(-1, Math.min(1, t));
  if (v < 0) {
    const u = 1 + v;
    return [Math.round(35 + 205 * u), Math.round(105 + 135 * u), Math.round(215 + 30 * u)];
  }
  const u = v;
  return [Math.round(240 + 4 * u), Math.round(240 - 175 * u), Math.round(245 - 185 * u)];
}

export function viridisColor(t) {
  const u = Math.max(0, Math.min(1, t));
  const stops = [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ];
  const x = u * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

export function infernoColor(t) {
  const u = Math.max(0, Math.min(1, t));
  const stops = [
    [12, 10, 28],
    [92, 24, 110],
    [186, 54, 85],
    [249, 142, 9],
    [252, 255, 164],
  ];
  const x = u * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}
