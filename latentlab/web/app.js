/**
 * LatentLab v1.0 Modular Orchestrator
 * Coordinates the 5 World-Model views (Summary, Encoder, Dynamics, Planner, Explorer),
 * URL hash deep-linking, Dark / Paper Light theme, Live training tailing, and keyboard shortcuts.
 */
import { getRunInfo, getStepSummary } from "./core/api.js";
import { copyText } from "./core/export.js";
import { applyTheme, readHash, state, syncHash } from "./core/store.js";
import { renderDynamicsView } from "./views/dynamics.js";
import { renderEncoderView, renderAttentionView } from "./views/encoder.js";
import { renderExplorerView } from "./views/explorer.js";
import { renderPlannerView, stopPlannerPlayback } from "./views/planner.js";
import { renderSummaryView } from "./views/summary.js";

const $ = (id) => document.getElementById(id);

let pollInterval = null;

function openModal(title, content) {
  const modal = $("ll-modal");
  $("ll-modal-title").textContent = title;
  $("ll-modal-content").textContent = content;
  modal.hidden = false;
}

function closeModal() {
  $("ll-modal").hidden = true;
}

function updateThemeButton() {
  const btn = $("btn-theme");
  if (!btn) return;
  btn.textContent = state.theme === "light" ? "☾ Dark Mode" : "☀ Paper Light";
}

function updateTopbarAvailability() {
  const info = state.runInfo || {};
  const hasRuns = Boolean(info.runs?.length);
  const hasDyn = Boolean(info.has_dynamics);
  const hasPlan = Boolean(info.has_planning);
  const isPlanner = state.view === "planner";

  $("nav-encoder").disabled = !hasRuns;
  $("nav-explorer").disabled = !hasRuns;
  $("nav-dynamics").disabled = !hasRuns && !hasDyn;
  $("nav-planner").disabled = !hasPlan;

  // Planner has its own full toolbar/episode controls: hide the duplicate context strip entirely.
  $("context-strip").hidden = isPlanner;
  $("ctx-run-wrap").hidden = !hasRuns;
  $("ctx-step-wrap").hidden = !hasRuns || (info.steps || []).length <= 1;
  $("ctx-compare-wrap").hidden =
    (info.runs?.length || 0) < 2 || !(state.view === "dynamics" || state.view === "summary");
  $("live-wrap").hidden = state.staticMode || !hasRuns || isPlanner;
  $("btn-refresh").hidden = state.staticMode;

  document.querySelectorAll(".seg-btn[data-view]").forEach((btn) => {
    const active = btn.dataset.view === state.view;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
}

function populateContextSelectors() {
  const info = state.runInfo || {};
  const runs = info.runs || [];
  const runSel = $("active-run-select");
  const cmpSel = $("compare-run-select");
  const stepSel = $("step-select");
  const titleEl = $("ctx-session-title");

  if (titleEl) {
    titleEl.textContent = info.title || info.label || "LatentLab World-Model Observatory";
  }

  if (runs.length && runSel) {
    if (!state.activeRunId || !runs.some((r) => r.id === state.activeRunId)) {
      state.activeRunId = info.run_id || runs[0].id;
    }
    runSel.innerHTML = runs
      .map((r) => `<option value="${r.id}" ${r.id === state.activeRunId ? "selected" : ""}>${r.label}</option>`)
      .join("");
  }

  if (runs.length >= 2 && cmpSel) {
    if (!state.compareRunId || state.compareRunId === state.activeRunId) {
      const alt = runs.find((r) => r.id !== state.activeRunId);
      state.compareRunId = alt ? alt.id : null;
    }
    cmpSel.innerHTML =
      `<option value="">None</option>` +
      runs
        .filter((r) => r.id !== state.activeRunId)
        .map((r) => `<option value="${r.id}" ${r.id === state.compareRunId ? "selected" : ""}>${r.label}</option>`)
        .join("");
  }

  const steps = info.steps || [];
  if (steps.length && stepSel) {
    if (state.step === null || !steps.includes(Number(state.step))) {
      state.step = steps[steps.length - 1];
    }
    stepSel.innerHTML = steps
      .map((s) => `<option value="${s}" ${Number(s) === Number(state.step) ? "selected" : ""}>step ${s}</option>`)
      .join("");
  }
}

async function renderActiveView({ forceFetch = false } = {}) {
  const root = $("workspace-root");
  if (!root) return;
  if (state.view !== "planner") stopPlannerPlayback();
  updateTopbarAvailability();
  syncHash();

  if (state.view === "summary") {
    await renderSummaryView(root, { onNavigate: navigateTo, onOpenModal: openModal });
  } else if (state.view === "encoder") {
    if (forceFetch) state.stepSummary = null;
    await renderEncoderView(root);
    if (forceFetch && state.encoderSub === "attention") {
      await renderAttentionView(root, { forceFetch: true });
    }
  } else if (state.view === "dynamics") {
    await renderDynamicsView(root, { onNavigate: navigateTo });
  } else if (state.view === "planner") {
    await renderPlannerView(root);
  } else if (state.view === "explorer") {
    await renderExplorerView(root);
  }
}

async function navigateTo(view, opts = {}) {
  if (opts.runId && opts.runId !== state.activeRunId) {
    state.activeRunId = opts.runId;
    state.stepSummary = null;
    state.runInfo = await getRunInfo(state.activeRunId);
    populateContextSelectors();
  }
  if (opts.layer) state.selectedLayer = opts.layer;
  if (opts.encoderSub) state.encoderSub = opts.encoderSub;
  if (opts.task) state.plan.task = opts.task;
  if (opts.epIdx !== undefined) {
    state.plan.epIdx = Number(opts.epIdx);
    state.plan.frameIdx = 0;
  }
  if (opts.planner) state.plan.plannerA = opts.planner;

  state.view = view;
  await renderActiveView();
}

async function refreshSession() {
  state.runInfo = await getRunInfo(state.activeRunId);
  state.stepSummary = null;
  state.planningCatalog = null;
  populateContextSelectors();
  await renderActiveView({ forceFetch: true });
}

function bindGlobalEvents() {
  document.querySelectorAll(".seg-btn[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      navigateTo(btn.dataset.view);
    });
  });

  $("active-run-select")?.addEventListener("change", async (ev) => {
    state.activeRunId = ev.target.value;
    state.stepSummary = null;
    state.runInfo = await getRunInfo(state.activeRunId);
    populateContextSelectors();
    await renderActiveView({ forceFetch: true });
  });

  $("compare-run-select")?.addEventListener("change", async (ev) => {
    state.compareRunId = ev.target.value || null;
    await renderActiveView();
  });

  $("step-select")?.addEventListener("change", async (ev) => {
    state.step = Number(ev.target.value);
    state.stepSummary = null;
    await renderActiveView({ forceFetch: true });
  });

  $("btn-theme")?.addEventListener("click", () => {
    applyTheme(state.theme === "light" ? "dark" : "light");
    updateThemeButton();
    renderActiveView();
  });

  $("btn-refresh")?.addEventListener("click", () => refreshSession());

  $("auto-poll")?.addEventListener("change", (ev) => {
    state.livePoll = ev.target.checked;
    $("live-dot")?.classList.toggle("on", state.livePoll);
    if (pollInterval) clearInterval(pollInterval);
    if (state.livePoll) {
      pollInterval = setInterval(() => refreshSession(), 3000);
    }
  });

  $("btn-help")?.addEventListener("click", () => {
    openModal(
      "Keyboard Shortcuts",
      [
        "1 – 5      Switch view (Planner · Explorer · Dynamics · Encoder · Summary)",
        "L          Toggle Dark Observatory / Paper Light theme",
        "Space      Play / Pause timeline (Planner)",
        "← / →      Step frame backward / forward (Planner)",
        "Esc        Close dialogs, popovers, or clear candidate selection",
        "?          Show this shortcuts guide",
      ].join("\n")
    );
  });

  $("ll-modal-close")?.addEventListener("click", closeModal);
  $("ll-modal")?.addEventListener("click", (ev) => {
    if (ev.target === $("ll-modal")) closeModal();
  });
  $("ll-modal-copy")?.addEventListener("click", (ev) => {
    copyText($("ll-modal-content").textContent || "", ev.currentTarget);
  });

  // Close open popovers on outside click
  document.addEventListener("click", () => {
    document.querySelectorAll(".popover").forEach((el) => (el.hidden = true));
  });

  // Unified keyboard shortcuts
  document.addEventListener("keydown", (ev) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (ev.key === "Escape") {
      closeModal();
      document.querySelectorAll(".popover").forEach((el) => (el.hidden = true));
      $("btn-cand-clear")?.click();
      return;
    }
    if (ev.key === "?") {
      $("btn-help")?.click();
      return;
    }
    if (ev.key === "l" || ev.key === "L") {
      $("btn-theme")?.click();
      return;
    }
    const viewKeys = { "1": "planner", "2": "explorer", "3": "dynamics", "4": "encoder", "5": "summary" };
    if (viewKeys[ev.key]) {
      const btn = document.querySelector(`.seg-btn[data-view="${viewKeys[ev.key]}"]`);
      if (btn && !btn.disabled) navigateTo(viewKeys[ev.key]);
      return;
    }
    if (state.view === "planner") {
      if (ev.key === " ") {
        ev.preventDefault();
        $("btn-pl-play")?.click();
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        $("btn-pl-prev")?.click();
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        $("btn-pl-next")?.click();
      }
    }
  });
}

async function bootstrap() {
  const hash = readHash();
  if (hash.theme === "light") applyTheme("light");
  updateThemeButton();

  bindGlobalEvents();

  try {
    state.runInfo = await getRunInfo(hash.run || null);
  } catch (err) {
    $("workspace-root").innerHTML = `<div class="container"><div class="empty-state">Failed to connect to LatentLab API: ${err.message}</div></div>`;
    return;
  }

  if (hash.run) state.activeRunId = hash.run;
  if (hash.cmp) state.compareRunId = hash.cmp;
  if (hash.step) state.step = Number(hash.step);
  if (hash.sub) state.encoderSub = hash.sub;
  if (hash.task) state.plan.task = hash.task;
  if (hash.bench) state.plan.bench = hash.bench;
  if (hash.ep) state.plan.epIdx = Number(hash.ep);
  if (hash.t) state.plan.frameIdx = Number(hash.t);
  if (hash.pa) state.plan.plannerA = hash.pa;
  if (hash.pb) {
    state.plan.plannerB = hash.pb;
    state.plan.compare = true;
  }

  populateContextSelectors();

  // Smart default landing view
  const validViews = new Set(["summary", "encoder", "dynamics", "planner", "explorer"]);
  if (hash.view && validViews.has(hash.view)) {
    state.view = hash.view;
  } else if (state.runInfo.has_planning) {
    state.view = "planner";
  } else if (state.runInfo.runs?.length) {
    state.view = "explorer";
  } else {
    state.view = "summary";
  }

  // Prefetch active step summary quietly when runs exist
  if (state.runInfo.runs?.length && state.step !== null) {
    getStepSummary(state.step, state.activeRunId)
      .then((s) => (state.stepSummary = s))
      .catch(() => {});
  }

  await renderActiveView();
}

bootstrap();
