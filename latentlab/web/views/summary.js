/**
 * View 1: Summary & Compare
 * Answers in 5 seconds: "Which model wins, where do runs diverge, and which of the 4 World-Model
 * components (Encoder / Predictor / Value-Cost / Sampling) caused failures?"
 */
import { getAttribution, getLatexExport, getUnifiedSummary, postJSON } from "../core/api.js";
import { getPalette } from "../core/colors.js";
import { copyText } from "../core/export.js";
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

function axisBadge(cause) {
  const labels = {
    encoder: ["Encoder", "pill-mode0"],
    predictor: ["Predictor", "pill-warn"],
    value_cost: ["Value / Cost", "pill-alert"],
    sampling: ["Sampling", "pill-accent"],
    none: ["Healthy", "pill-ok"],
    unattributed: ["Mixed", "pill"],
  };
  const [txt, cls] = labels[cause] || [cause || "—", "pill"];
  return `<span class="pill ${cls}">${esc(txt)}</span>`;
}

export async function renderSummaryView(root, { onNavigate, onOpenModal }) {
  root.innerHTML = `<div class="container"><div class="empty-state">Loading observatory summary…</div></div>`;
  const [summary, attribution] = await Promise.all([
    getUnifiedSummary().catch(() => null),
    state.runInfo?.has_planning ? getAttribution(state.activeRunId).catch(() => null) : Promise.resolve(null),
  ]);
  state.summary = summary;
  state.attribution = attribution || summary?.attribution || null;

  if (!summary) {
    root.innerHTML = `<div class="container"><div class="empty-state">Could not load session summary.</div></div>`;
    return;
  }

  const pal = getPalette();
  const runs = summary.runs || [];
  const attr = state.attribution;
  const anomalies = summary.anomalies || [];

  // 1) Executive banner
  const topSev = anomalies.some((a) => a.severity === "high")
    ? "sev-high"
    : anomalies.length > 0
    ? "sev-medium"
    : "sev-ok";

  const bannerMsg = anomalies.length
    ? `${anomalies.length} diagnostic finding${anomalies.length === 1 ? "" : "s"} detected — ${esc(anomalies[0].title || anomalies[0].summary || anomalies[0].kind)}`
    : runs.length
    ? `All loaded runs look healthy (${runs.length} run${runs.length === 1 ? "" : "s"} active).`
    : "Planning-only observatory session active.";

  // 2) Best-cell helpers for multi-run leaderboard
  const bestBy = (getter, higher = true) => {
    let bestVal = null;
    let bestId = null;
    for (const r of runs) {
      const v = getter(r);
      if (v === null || v === undefined || !Number.isFinite(Number(v))) continue;
      const n = Number(v);
      if (bestVal === null || (higher ? n > bestVal : n < bestVal)) {
        bestVal = n;
        bestId = r.id;
      }
    }
    return bestId;
  };
  const bestRank = runs.length > 1 ? bestBy((r) => r.encoder?.effective_rank, true) : null;
  const bestAniso = runs.length > 1 ? bestBy((r) => r.encoder?.anisotropy, false) : null;
  const bestHid = runs.length > 1 ? bestBy((r) => r.encoder?.max_hidden_var, false) : null;
  const bestDrift = runs.length > 1 ? bestBy((r) => r.dynamics?.drift_h_end, false) : null;

  const hasDyn = summary.has_dynamics;

  const runRowsHtml = runs
    .map((r, idx) => {
      const e = r.encoder || {};
      const d = r.dynamics || {};
      const roleBadges = Object.entries(r.roles || {})
        .map(([role, layer]) => `<span class="role-tag" title="${esc(role)} → ${esc(layer)}">${esc(role)}: ${esc(layer)}</span>`)
        .join(" ");
      const dotCol = pal.runs[idx % pal.runs.length];
      return `
        <tr class="clickable" data-open-run="${esc(r.id)}">
          <td>
            <span class="leg-swatch" style="background:${dotCol};width:9px;height:9px;border-radius:50%;margin-right:6px;"></span>
            <strong>${esc(r.label)}</strong>
            ${roleBadges ? `<div style="margin-top:3px;display:flex;gap:4px;flex-wrap:wrap;">${roleBadges}</div>` : ""}
          </td>
          <td class="num ${bestRank === r.id ? "best-cell" : ""}">${fmt(e.effective_rank, 1)}</td>
          <td class="num">${e.effective_rank_ratio != null ? (e.effective_rank_ratio * 100).toFixed(0) + "%" : "—"}</td>
          <td class="num ${bestAniso === r.id ? "best-cell" : ""}">${fmt(e.anisotropy, 2)}</td>
          <td class="num ${bestHid === r.id ? "best-cell" : ""}">${e.max_hidden_var != null ? (e.max_hidden_var * 100).toFixed(0) + "%" : "—"}</td>
          ${
            hasDyn
              ? `
            <td class="num">${fmt(d.drift_h1, 2)}</td>
            <td class="num ${bestDrift === r.id ? "best-cell" : ""}">${fmt(d.drift_h_end, 2)}</td>
            <td class="num">${d.beats_persistence_until_h != null ? `h≤${d.beats_persistence_until_h}` : "—"}</td>
          `
              : ""
          }
          <td>
            <button type="button" class="btn btn-ghost" data-jump-encoder="${esc(r.id)}">Encoder →</button>
            ${Object.keys(d).length ? `<button type="button" class="btn btn-ghost" data-jump-dynamics="${esc(r.id)}">Dynamics →</button>` : ""}
          </td>
        </tr>`;
    })
    .join("");

  // 3) 4-Axis Failure Attribution section
  let attrHtml = "";
  if (attr && attr.num_episodes > 0) {
    const fr = attr.axis_fractions || {};
    const cnt = attr.axis_counts || {};
    const axesMeta = [
      { key: "encoder", label: "Encoder", col: pal.axes.encoder, tip: "State probe R² low or pre_proj → post_proj bottleneck." },
      { key: "predictor", label: "Predictor", col: pal.axes.predictor, tip: "Multi-step rollout drift exceeds trajectory scale or collapses." },
      { key: "value_cost", label: "Value / Cost", col: pal.axes.value_cost, tip: "Good candidate existed in fan, but score/value mis-ranked it." },
      { key: "sampling", label: "Sampling", col: pal.axes.sampling, tip: "No candidate in the sampled fan progressed toward z_goal." },
    ];
    const segs = axesMeta
      .map(
        (ax) =>
          `<div class="attr-seg" style="width:${((fr[ax.key] || 0) * 100).toFixed(1)}%;background:${ax.col};" title="${ax.label}: ${cnt[ax.key] || 0}"></div>`
      )
      .join("");
    const tiles = axesMeta
      .map(
        (ax) => `
        <div class="attr-tile">
          <div class="kpi-head">
            <span class="kpi-label" style="color:${ax.col}">${ax.label}</span>
            <span class="help-tip" data-tip="${esc(ax.tip)}">?</span>
          </div>
          <div class="mono" style="font-size:17px;font-weight:700;">${cnt[ax.key] || 0} <span class="muted" style="font-size:11px;">(${((fr[ax.key] || 0) * 100).toFixed(0)}%)</span></div>
        </div>`
      )
      .join("");

    const totalEps = (attr.episodes || []).length;
    const shownEps = Math.min(12, totalEps);
    const epRows = (attr.episodes || [])
      .slice(0, shownEps)
      .map(
        (ep) => `
        <tr class="clickable" data-jump-plan-task="${esc(ep.task)}" data-jump-plan-ep="${esc(ep.episode_id)}" data-jump-plan-pl="${esc(ep.planner)}">
          <td class="mono">${esc(ep.task)} #${esc(ep.episode_id)}</td>
          <td class="mono">${esc(ep.planner)}</td>
          <td>${ep.success === true ? '<span class="pill pill-ok">Pass</span>' : ep.success === false ? '<span class="pill pill-alert">Fail</span>' : '<span class="pill">—</span>'}</td>
          <td>${axisBadge(ep.primary_cause)}</td>
          <td class="num">${fmt(ep.mean_drift_norm, 2)}</td>
          <td class="num">${fmt(ep.score_goal_spearman, 2)}</td>
          <td class="num">${ep.misrank_rate != null ? (ep.misrank_rate * 100).toFixed(0) + "%" : "—"}</td>
          <td class="muted" style="font-size:11px;">Inspect →</td>
        </tr>`
      )
      .join("");

    const recsHtml = (attr.recommendations || [])
      .map((rec) => `<div class="pill pill-warn" style="border-radius:8px;padding:6px 10px;white-space:normal;">${esc(rec)}</div>`)
      .join("");

    attrHtml = `
      <article class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">4-Axis Planner Failure Attribution <span class="help-tip" data-tip="Decomposes failed episodes into Encoder representation loss, Predictor rollout drift, Value/Cost mis-ranking, or Sampling coverage failure.">?</span></h2>
            <p class="card-sub">${attr.num_episodes} episodes evaluated · ${attr.num_success} passed · ${attr.num_failed} failed${attr.success_rate != null ? ` (${(attr.success_rate * 100).toFixed(0)}% success)` : ""}</p>
          </div>
          <div class="card-controls">
            <button type="button" class="btn" id="btn-sum-open-planner">Open Planner →</button>
          </div>
        </div>
        <div class="attr-stack">${segs}</div>
        <div class="attr-axis-grid">${tiles}</div>
        ${recsHtml ? `<div style="display:flex;flex-direction:column;gap:6px;">${recsHtml}</div>` : ""}
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Episode</th>
                <th>Planner</th>
                <th>Outcome</th>
                <th>Primary Cause</th>
                <th class="num">Norm. Drift</th>
                <th class="num">Score–Goal <span style="text-transform:none;">ρ</span></th>
                <th class="num">Mis-rank</th>
                <th></th>
              </tr>
            </thead>
            <tbody>${epRows}</tbody>
          </table>
          ${totalEps > shownEps ? `<div class="muted mono" style="font-size:11px;padding:6px 10px 2px;">Showing ${shownEps} of ${totalEps} episodes (open Planner to browse all).</div>` : ""}
        </div>
      </article>`;
  }

  // 4) Anomaly cards
  const anomHtml = anomalies.length
    ? `
      <article class="card">
        <div class="card-header">
          <div class="card-title-group">
            <h2 class="card-title">Active Diagnostic Findings</h2>
            <p class="card-sub">Automated alerts across Encoder geometry, gradients, and World-Model dynamics</p>
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:7px;">
          ${anomalies
            .map(
              (a) => `
            <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;padding:7px 10px;border-radius:7px;background:var(--surface-2);border:1px solid var(--border);">
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="pill ${a.severity === "high" ? "pill-alert" : "pill-warn"}">${esc(a.source || "metric")}</span>
                <span class="mono" style="font-weight:600;">${esc(a.run || "")}${a.layer ? ` · ${esc(a.layer)}` : ""}</span>
                <span>${esc(a.title || a.summary || a.kind)}</span>
              </div>
              <button type="button" class="btn btn-ghost" data-jump-anom="${esc(a.source || "encoder")}" data-jump-layer="${esc(a.layer || "")}">Inspect →</button>
            </div>`
            )
            .join("")}
        </div>
      </article>`
    : "";

  root.innerHTML = `
    <div class="container">
      <section class="banner ${topSev}">
        <div style="display:flex;align-items:center;gap:10px;min-width:0;">
          <span class="pill ${topSev === "sev-high" ? "pill-alert" : topSev === "sev-medium" ? "pill-warn" : "pill-ok"}">${topSev === "sev-ok" ? "Healthy" : "Diagnosis"}</span>
          <span style="font-weight:550;">${bannerMsg}</span>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
          <button type="button" class="btn" id="btn-sum-latex">Copy LaTeX Table</button>
          ${runs.length ? `<button type="button" class="btn" id="btn-sum-report">Full Report</button>` : ""}
        </div>
      </section>

      ${
        runs.length
          ? `
        <article class="card">
          <div class="card-header">
            <div class="card-title-group">
              <h2 class="card-title">Multi-Run Leaderboard <span class="help-tip" data-tip="Side-by-side comparison of encoder representation health and world-model rollout accuracy. Best column value highlighted in green.">?</span></h2>
              <p class="card-sub">Click any run row to inspect its Encoder layers or Dynamics horizon curves</p>
            </div>
          </div>
          <div class="data-table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Run &amp; Roles</th>
                  <th class="num">Eff. Rank</th>
                  <th class="num">Rank %</th>
                  <th class="num">Anisotropy</th>
                  <th class="num">Max Hidden Z→L</th>
                  ${
                    hasDyn
                      ? '<th class="num">Drift @ h=1</th><th class="num">Drift @ h=H</th><th class="num">Beats Pers.</th>'
                      : ""
                  }
                  <th></th>
                </tr>
              </thead>
              <tbody>${runRowsHtml}</tbody>
            </table>
          </div>
        </article>`
          : ""
      }

      ${attrHtml}
      ${anomHtml}
    </div>
  `;

  // Wire interactions
  root.querySelector("#btn-sum-latex")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    try {
      const res = await getLatexExport();
      await copyText(res.latex, btn);
    } catch (err) {
      alert("LaTeX export failed: " + err.message);
    }
  });

  root.querySelector("#btn-sum-report")?.addEventListener("click", async () => {
    if (state.staticMode) return;
    onOpenModal?.("Diagnostic Report (Markdown)", "Generating report…");
    try {
      const rep = await postJSON("/api/report", {});
      onOpenModal?.("Diagnostic Report (Markdown)", rep.markdown || JSON.stringify(rep, null, 2));
    } catch (err) {
      onOpenModal?.("Diagnostic Report", "Error: " + err.message);
    }
  });

  root.querySelector("#btn-sum-open-planner")?.addEventListener("click", () => {
    onNavigate?.("planner");
  });

  root.querySelectorAll("[data-jump-encoder]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      onNavigate?.("encoder", { runId: btn.dataset.jumpEncoder });
    });
  });

  root.querySelectorAll("[data-jump-dynamics]").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      onNavigate?.("dynamics", { runId: btn.dataset.jumpDynamics });
    });
  });

  root.querySelectorAll("[data-open-run]").forEach((tr) => {
    tr.addEventListener("click", () => {
      onNavigate?.("encoder", { runId: tr.dataset.openRun });
    });
  });

  root.querySelectorAll("[data-jump-plan-task]").forEach((tr) => {
    tr.addEventListener("click", () => {
      onNavigate?.("planner", {
        task: tr.dataset.jumpPlanTask,
        epIdx: Number(tr.dataset.jumpPlanEp || 0),
        planner: tr.dataset.jumpPlanPl,
      });
    });
  });

  root.querySelectorAll("[data-jump-anom]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const src = btn.dataset.jumpAnom;
      if (src === "dynamics") onNavigate?.("dynamics");
      else onNavigate?.("encoder", { layer: btn.dataset.jumpLayer || null });
    });
  });
}
