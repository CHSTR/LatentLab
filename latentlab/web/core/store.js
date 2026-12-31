/**
 * Unified reactive store with URL hash deep-linking (#view=planner&run=run_0&ep=2&t=12&theme=light).
 */

const listeners = new Set();

export const state = {
  view: "summary",        // summary | encoder | dynamics | planner | explorer
  encoderSub: "depth",    // depth | flow | attention | training
  theme: "dark",          // dark | light (Paper Light)
  staticMode: Boolean(window.__LATENTLAB_STATIC__),

  // Session metadata
  runInfo: null,
  summary: null,
  activeRunId: null,
  compareRunId: null,
  step: null,
  stepSummary: null,
  evolution: null,

  // Encoder workspace state
  selectedLayer: null,
  encoderLens: "hidden",  // hidden | probe | geometry | gradients | sigreg | factors | robust | spectrum
  probeTarget: null,
  probeData: null,
  factorA: null,
  factorB: null,
  factorData: null,
  robustData: null,
  cmpLayerA: null,
  cmpLayerB: null,
  cmpData: null,
  flowLens: "gradients",
  attention: {
    seq: 0,
    layer: null,
    row: 0,
    head: "mean",
    payload: null,
  },

  // Dynamics workspace state
  dynamics: null,
  dynamicsCompare: null,
  dynamicsTarget: null,

  // Planner workspace state
  planningCatalog: null,
  attribution: null,
  plan: {
    task: null,
    bench: null,
    epIdx: 0,
    plannerA: null,
    plannerB: null,
    compare: false,
    frameIdx: 0,
    playing: false,
    fps: 4,
    dims: 2,
    bgOpacity: 0.35,
    showGhost: true,
    ghostMode: "tint",
    ghostAlpha: 0.52,
    showFan: true,
    showDrift: true,
    showGoal: true,
    showMode0: true,
    selectedCand: null,
    previewCandGhost: false,
  },

  // Explorer workspace state
  explorer: {
    method: "pca",
    dims: 2,
    align: true,
    colorBy: "hidden",
    layerIdx: 0,
    selectedSample: null,
    playingTraj: false,
    trajEp: null,
    trajIdx: 0,
    projection: null,
  },

  livePoll: false,
};

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function notify(reason = "update") {
  for (const fn of listeners) {
    try {
      fn(state, reason);
    } catch (err) {
      console.error("[LatentLab store listener error]", err);
    }
  }
}

export function applyTheme(theme) {
  const clean = theme === "light" ? "light" : "dark";
  state.theme = clean;
  document.documentElement.setAttribute("data-theme", clean);
  syncHash();
  notify("theme");
}

export function readHash() {
  const raw = (window.location.hash || "").replace(/^#/, "");
  if (!raw) return {};
  const params = new URLSearchParams(raw);
  const out = {};
  for (const [k, v] of params.entries()) out[k] = v;
  return out;
}

export function syncHash() {
  const p = new URLSearchParams();
  p.set("view", state.view);
  if (state.view === "encoder" && state.encoderSub !== "depth") p.set("sub", state.encoderSub);
  if (state.activeRunId) p.set("run", state.activeRunId);
  if (state.compareRunId) p.set("cmp", state.compareRunId);
  if (state.step !== null && state.step !== undefined) p.set("step", String(state.step));
  if (state.theme === "light") p.set("theme", "light");
  if (state.view === "planner" && state.plan.task) {
    p.set("task", state.plan.task);
    if (state.plan.bench) p.set("bench", state.plan.bench);
    p.set("ep", String(state.plan.epIdx));
    p.set("t", String(state.plan.frameIdx));
    if (state.plan.plannerA) p.set("pa", state.plan.plannerA);
    if (state.plan.compare && state.plan.plannerB) p.set("pb", state.plan.plannerB);
  }
  const next = "#" + p.toString();
  if (window.location.hash !== next) {
    window.history.replaceState(null, "", next);
  }
}
