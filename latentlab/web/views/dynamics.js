/**
 * View 3: World-Model Dynamics Observatory
 * Synchronized 2x2 publication grid:
 *   1) Normalized Compounding Drift vs Horizon h (+ Persistence Baseline & 95% episode-bootstrap CI)
 *   2) Horizon State Decodability R^2(h) (predicted latent vs real-encoder ceiling)
 *   3) Rollout Collapse (Effective Rank & Variance Ratio vs h)
 *   4) Action Sensitivity / Counterfactual Divergence vs h
 * Supports multi-run A vs B overlay, vector SVG/PNG exports, and clicking worst episodes -> Planner.
 */
import { buildLineChartSVG, drawLineChart } from "../charts/line_chart.js";
import { getDynamics } from "../core/api.js";
import { getPalette } from "../core/colors.js";
import { downloadCanvasPNG, downloadSVG } from "../core/export.js";
import { state } from "../core/store.js";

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

export async function renderDynamicsView(root, { onNavigate }) {
  root.innerHTML = `<div class="container"><div class="empty-state">Loading World-Model dynamics diagnostics…</div></div>`;

  const dynRuns = (state.runInfo?.runs || []).filter((r) => r.has_dynamics);
  let targetRunA = state.activeRunId;
  let targetRunB = state.compareRunId;
  if (dynRuns.length && !dynRuns.some((r) => r.id === targetRunA)) {
    targetRunA = dynRuns[0].id;
    targetRunB = dynRuns[1]?.id || null;
  } else if (dynRuns.length >= 2 && (!targetRunB || !dynRuns.some((r) => r.id === targetRunB))) {
    targetRunB = dynRuns.find((r) => r.id !== targetRunA)?.id || null;
  }

  let dynA = null;
  let dynB = null;
  try {
    dynA = await getDynamics(targetRunA);
  } catch {
    dynA = null;
  }
  if (targetRunB && targetRunB !== targetRunA) {
    try {
      dynB = await getDynamics(targetRunB);
    } catch {
      dynB = null;
    }
  }
  state.dynamics = dynA;
  state.dynamicsCompare = dynB;

  if (!dynA) {
    root.innerHTML = `
      <div class="container">
        <article class="card">
          <div class="empty-state">
            <strong style="color:var(--text);">No Dynamics Rollouts Logged Yet</strong>
            <span>Log open-loop rollouts with <code>exp.log_rollouts(step, z_real, z_pred, z_counterfactual=..., states=...)</code> or run <code>latentlab demo --world-model --serve</code>.</span>
          </div>
        </article>
      </div>`;
    return;
  }

  const pal = getPalette();
  const k = dynA.kpis || {};
  const targets = Object.keys(dynA.state_probes?.targets || {});
  if (!state.dynamicsTarget || !targets.includes(state.dynamicsTarget)) {
    state.dynamicsTarget = targets[0] || null;
  }

  const anomsHtml = (dynA.anomalies || [])
    .map(
      (a) =>
        `<span class="pill ${a.severity === "high" ? "pill-alert" : "pill-warn"}" title="${esc(a.summary)}">${esc(a.summary)}</span>`
    )
    .join("");

  const epRows = (dynA.drift?.episode_drift || [])
    .slice(0, 12)
    .map(
      (ep) => `
      <tr class="clickable" data-dyn-ep="${esc(ep.episode_id)}">
        <td class="mono">Episode #${esc(ep.episode_id)}</td>
        <td class="num">${fmt(ep.mean_drift_norm, 3)}</td>
        <td class="num">${fmt(ep.max_drift_norm, 3)}</td>
        <td class="num">h=${esc(ep.peak_h)}</td>
        <td class="muted" style="font-size:11px;">Open in Planner →</td>
      </tr>`
    )
    .join("");

  root.innerHTML = `
    <div class="container">
      ${anomsHtml ? `<div style="display:flex;flex-wrap:wrap;gap:6px;">${anomsHtml}</div>` : ""}

      <section class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-head">
            <span class="kpi-label">Drift @ h=1</span>
            <span class="help-tip" data-tip="1-step predicted L2 error normalized by RMS(z − mean(z)). Dimension-invariant across models.">?</span>
          </div>
          <div class="kpi-val">${fmt(k.drift_h1, 2)}</div>
          <div class="kpi-sub">Horizon H=${dynA.horizon} · D=${dynA.dim}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-head">
            <span class="kpi-label">Drift @ h=${dynA.horizon}</span>
            <span class="help-tip" data-tip="Compounding normalized error at full open-loop rollout horizon H.">?</span>
          </div>
          <div class="kpi-val">${fmt(k.drift_h_end, 2)}</div>
          <div class="kpi-sub">${dynB ? `vs ${esc(dynB.label)}: ${fmt(dynB.kpis?.drift_h_end, 2)}` : `${dynA.num_episodes} episodes`}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-head">
            <span class="kpi-label">Beats Persistence</span>
            <span class="help-tip" data-tip="Longest consecutive horizon where predicted drift stays strictly below copying z_t (persistence baseline).">?</span>
          </div>
          <div class="kpi-val">${k.beats_persistence_until_h != null ? `h ≤ ${k.beats_persistence_until_h}` : "—"}</div>
          <div class="kpi-sub">out of H=${dynA.horizon}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-head">
            <span class="kpi-label">Collapse Horizon</span>
            <span class="help-tip" data-tip="First horizon where predicted variance or effective rank drops below 50% of real scale.">?</span>
          </div>
          <div class="kpi-val" style="color:${k.collapse_horizon ? "var(--c-alert)" : "var(--c-ok)"}">${k.collapse_horizon ? `h=${k.collapse_horizon}` : "None"}</div>
          <div class="kpi-sub">Min R² half-life: ${k.min_state_half_life_h ? `h=${k.min_state_half_life_h}` : "None"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-head">
            <span class="kpi-label">Action Sensitivity</span>
            <span class="help-tip" data-tip="Mean normalized divergence ||z_pred(a) − z_pred(a')|| under counterfactual action sequences.">?</span>
          </div>
          <div class="kpi-val" style="color:${k.action_blind ? "var(--c-alert)" : "var(--text)"}">${k.action_sensitivity_mean != null ? fmt(k.action_sensitivity_mean, 2) : "—"}</div>
          <div class="kpi-sub">${k.action_blind ? "Action-blind alert!" : "Responsive to actions"}</div>
        </div>
      </section>

      <!-- 2x2 Synchronized Dynamics Grid -->
      <section class="grid-2">
        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">1. Normalized Compounding Drift <span class="help-tip" data-tip="Scale-invariant L2 rollout error ||z_hat(t+h) − z(t+h)|| / RMS(z) with 95% episode-bootstrap CI vs persistence baseline.">?</span></h2>
              <p class="card-sub">Lower is better · Stay below dashed Persistence Baseline</p>
            </div>
            <div class="card-controls">
              <button type="button" class="btn btn-ghost" data-dyn-svg="drift">⤓ SVG</button>
              <button type="button" class="btn btn-ghost" data-dyn-png="drift">⤓ PNG</button>
            </div>
          </div>
          <div class="chart-legend" id="dyn-leg-drift"></div>
          <div class="canvas-stage"><canvas id="chart-dyn-drift"></canvas></div>
        </article>

        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">2. Horizon State Decodability R²(h) <span class="help-tip" data-tip="Episode-grouped Ridge probe trained on real z_t and evaluated on predicted z_hat(t+h) to measure when physical state washes out.">?</span></h2>
              <p class="card-sub">Predicted latent R²(h) vs real-encoder ceiling</p>
            </div>
            <div class="card-controls">
              ${
                targets.length
                  ? `<select id="dyn-state-target" class="select-compact">${targets.map((t) => `<option value="${esc(t)}" ${t === state.dynamicsTarget ? "selected" : ""}>${esc(t)}</option>`).join("")}</select>`
                  : ""
              }
              <button type="button" class="btn btn-ghost" data-dyn-svg="probes">⤓ SVG</button>
              <button type="button" class="btn btn-ghost" data-dyn-png="probes">⤓ PNG</button>
            </div>
          </div>
          <div class="chart-legend" id="dyn-leg-probes"></div>
          <div class="canvas-stage"><canvas id="chart-dyn-probes"></canvas></div>
        </article>

        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">3. Rollout Stability &amp; Collapse <span class="help-tip" data-tip="Tracks variance ratio Var(z_hat_h)/Var(z_0) and normalized effective rank across horizon h to expose mean-attractor collapse.">?</span></h2>
              <p class="card-sub">Variance ratio should remain near 1.0 (dashed line = 0.5 collapse floor)</p>
            </div>
            <div class="card-controls">
              <button type="button" class="btn btn-ghost" data-dyn-svg="collapse">⤓ SVG</button>
              <button type="button" class="btn btn-ghost" data-dyn-png="collapse">⤓ PNG</button>
            </div>
          </div>
          <div class="chart-legend" id="dyn-leg-collapse"></div>
          <div class="canvas-stage"><canvas id="chart-dyn-collapse"></canvas></div>
        </article>

        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">4. Action Sensitivity (Counterfactuals) <span class="help-tip" data-tip="Divergence between actual-action rollouts and permuted counterfactual actions. Flat near 0 reveals action-blind predictors.">?</span></h2>
              <p class="card-sub">Higher divergence = controllable action-conditioned dynamics</p>
            </div>
            <div class="card-controls">
              <button type="button" class="btn btn-ghost" data-dyn-svg="action">⤓ SVG</button>
              <button type="button" class="btn btn-ghost" data-dyn-png="action">⤓ PNG</button>
            </div>
          </div>
          <div class="chart-legend" id="dyn-leg-action"></div>
          <div class="canvas-stage"><canvas id="chart-dyn-action"></canvas></div>
        </article>
      </section>

      ${
        epRows
          ? `
        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">Worst-Drifting Episodes</h2>
              <p class="card-sub">Click any episode to inspect its imagined vs real rollout directly in Planner</p>
            </div>
          </div>
          <div class="data-table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>Episode</th><th class="num">Mean Norm. Drift</th><th class="num">Peak Drift</th><th class="num">Peak Horizon</th><th></th></tr>
              </thead>
              <tbody>${epRows}</tbody>
            </table>
          </div>
        </article>`
          : ""
      }
    </div>
  `;

  const renderLegend = (id, series) => {
    const el = root.querySelector(`#${id}`);
    if (!el) return;
    el.innerHTML = series
      .map(
        (s) =>
          `<span class="leg-item"><span class="leg-swatch ${s.dashed ? "dashed" : ""}" style="background:${s.color};color:${s.color};"></span>${esc(s.name)}</span>`
      )
      .join("");
  };

  const specs = {};

  // Chart 1: Drift
  const driftSeries = [
    {
      name: `${dynA.label || "Run A"} drift`,
      color: pal.runs[0],
      values: dynA.drift?.drift_norm || [],
      ciLow: dynA.drift?.drift_ci_low,
      ciHigh: dynA.drift?.drift_ci_high,
    },
    {
      name: "Persistence baseline",
      color: pal.muted,
      dashed: true,
      values: dynA.drift?.persistence_norm || [],
    },
  ];
  if (dynB?.drift?.drift_norm) {
    driftSeries.splice(1, 0, {
      name: `${dynB.label || "Run B"} drift`,
      color: pal.runs[1],
      values: dynB.drift.drift_norm,
      ciLow: dynB.drift.drift_ci_low,
      ciHigh: dynB.drift.drift_ci_high,
    });
  }
  specs.drift = {
    title: "Normalized Compounding Drift vs Horizon",
    xLabels: (dynA.drift?.horizons || []).map((h) => `h=${h}`),
    xTitle: "Rollout horizon h",
    yTitle: "Normalized L2 drift",
    yMin: 0,
    series: driftSeries,
  };
  renderLegend("dyn-leg-drift", driftSeries);
  drawLineChart(root.querySelector("#chart-dyn-drift"), specs.drift);

  // Chart 2: Horizon State Probes
  const drawProbes = () => {
    const tgt = state.dynamicsTarget;
    const tA = tgt ? dynA.state_probes?.targets?.[tgt] : null;
    const tB = tgt ? dynB?.state_probes?.targets?.[tgt] : null;
    const probeSeries = [];
    if (tA) {
      probeSeries.push({
        name: `${dynA.label || "Run A"} predicted R²`,
        color: pal.runs[0],
        values: tA.r2_pred || [],
        ciLow: tA.r2_ci_low,
        ciHigh: tA.r2_ci_high,
      });
      probeSeries.push({
        name: "Real encoder ceiling",
        color: pal.ok,
        dashed: true,
        values: tA.r2_real || [],
      });
    }
    if (tB) {
      probeSeries.splice(1, 0, {
        name: `${dynB.label || "Run B"} predicted R²`,
        color: pal.runs[1],
        values: tB.r2_pred || [],
        ciLow: tB.r2_ci_low,
        ciHigh: tB.r2_ci_high,
      });
    }
    specs.probes = {
      title: `Horizon State Decodability R²(h) — ${tgt || "none"}`,
      xLabels: (tA?.horizons || []).map((h) => `h=${h}`),
      xTitle: "Rollout horizon h",
      yTitle: "Held-out R²",
      yMax: 1.05,
      series: probeSeries,
      emptyText: "Pass states={...} in log_rollouts() to unlock R²(h).",
    };
    renderLegend("dyn-leg-probes", probeSeries);
    drawLineChart(root.querySelector("#chart-dyn-probes"), specs.probes);
  };
  drawProbes();

  // Chart 3: Collapse
  const colSeries = [
    {
      name: `${dynA.label || "Run A"} variance ratio`,
      color: pal.runs[0],
      values: dynA.collapse?.variance_ratio || [],
    },
    {
      name: `${dynA.label || "Run A"} norm. rank`,
      color: pal.real,
      dashed: true,
      values: dynA.collapse?.pred_norm_effective_rank || [],
    },
  ];
  if (dynB?.collapse?.variance_ratio) {
    colSeries.splice(1, 0, {
      name: `${dynB.label || "Run B"} variance ratio`,
      color: pal.runs[1],
      values: dynB.collapse.variance_ratio,
    });
  }
  specs.collapse = {
    title: "Rollout Variance Ratio & Effective Rank",
    xLabels: (dynA.collapse?.horizons || []).map((h) => `h=${h}`),
    xTitle: "Rollout horizon h",
    yTitle: "Ratio",
    yMin: 0,
    hLines: [
      { y: 1.0, color: pal.muted, label: "Real scale (1.0)" },
      { y: 0.5, color: pal.alert, label: "Collapse floor (0.5)" },
    ],
    series: colSeries,
  };
  renderLegend("dyn-leg-collapse", colSeries);
  drawLineChart(root.querySelector("#chart-dyn-collapse"), specs.collapse);

  // Chart 4: Action Sensitivity
  const actSeries = [];
  if (dynA.action_sensitivity?.available) {
    actSeries.push({
      name: `${dynA.label || "Run A"} counterfactual div.`,
      color: pal.runs[0],
      values: dynA.action_sensitivity.divergence_norm || [],
      ciLow: dynA.action_sensitivity.ci_low,
      ciHigh: dynA.action_sensitivity.ci_high,
    });
  }
  if (dynB?.action_sensitivity?.available) {
    actSeries.push({
      name: `${dynB.label || "Run B"} counterfactual div.`,
      color: pal.runs[1],
      values: dynB.action_sensitivity.divergence_norm || [],
      ciLow: dynB.action_sensitivity.ci_low,
      ciHigh: dynB.action_sensitivity.ci_high,
    });
  }
  specs.action = {
    title: "Counterfactual Action Sensitivity vs Horizon",
    xLabels: (dynA.action_sensitivity?.horizons || []).map((h) => `h=${h}`),
    xTitle: "Rollout horizon h",
    yTitle: "Normalized divergence",
    yMin: 0,
    series: actSeries,
    emptyText: "Pass z_counterfactual in log_rollouts() to measure action sensitivity.",
  };
  renderLegend("dyn-leg-action", actSeries);
  drawLineChart(root.querySelector("#chart-dyn-action"), specs.action);

  // Controls
  root.querySelector("#dyn-state-target")?.addEventListener("change", (ev) => {
    state.dynamicsTarget = ev.target.value;
    drawProbes();
  });

  root.querySelectorAll("[data-dyn-svg]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.dynSvg;
      if (specs[key]) downloadSVG(buildLineChartSVG(specs[key]), `latentlab_dynamics_${key}.svg`);
    });
  });

  root.querySelectorAll("[data-dyn-png]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.dynPng;
      downloadCanvasPNG(root.querySelector(`#chart-dyn-${key}`), `latentlab_dynamics_${key}.png`);
    });
  });

  root.querySelectorAll("[data-dyn-ep]").forEach((tr) => {
    tr.addEventListener("click", () => {
      onNavigate?.("planner", { epIdx: Number(tr.dataset.dynEp || 0) });
    });
  });
}
