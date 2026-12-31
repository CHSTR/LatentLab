/**
 * Unified API client supporting both live LatentLab HTTP server (including compact
 * Float32Array binary endpoints) and static exported bundles (`window.__LATENTLAB_STATIC__`).
 */

function isStatic() {
  return Boolean(window.__LATENTLAB_STATIC__);
}

async function fetchJSON(url, opts = undefined) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data && data.error) msg = data.error;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

export async function postJSON(path, body) {
  if (isStatic()) {
    throw new Error(`POST ${path} is unavailable in static-site mode`);
  }
  return fetchJSON(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
}

export async function getRunInfo(runId = null) {
  if (isStatic()) return fetchJSON("./static_data/run.json");
  const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return fetchJSON(`/api/run${q}`);
}

export async function getUnifiedSummary() {
  if (isStatic()) return fetchJSON("./static_data/summary.json");
  return fetchJSON("/api/summary");
}

export async function getStepSummary(step, runId = null) {
  if (isStatic()) {
    const r = runId || "run_0";
    return fetchJSON(`./static_data/runs/${encodeURIComponent(r)}/step_${step}.json`);
  }
  const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return fetchJSON(`/api/step/${step}${q}`);
}

export async function getEvolution(runId = null) {
  if (isStatic()) {
    const r = runId || "run_0";
    return fetchJSON(`./static_data/runs/${encodeURIComponent(r)}/evolution.json`);
  }
  const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return fetchJSON(`/api/evolution${q}`);
}

export async function getDynamics(runId = null, step = null) {
  if (isStatic()) {
    const r = runId || "run_0";
    return fetchJSON(`./static_data/runs/${encodeURIComponent(r)}/dynamics.json`);
  }
  const p = new URLSearchParams();
  if (runId) p.set("run_id", runId);
  if (step !== null && step !== undefined) p.set("step", String(step));
  const qs = p.toString() ? `?${p.toString()}` : "";
  return fetchJSON(`/api/dynamics${qs}`);
}

export async function getDynamicsProjection(body) {
  if (isStatic()) return null;
  return postJSON("/api/dynamics/projection", body);
}

export async function getAttribution(runId = null, task = null) {
  if (isStatic()) return fetchJSON("./static_data/attribution.json");
  const p = new URLSearchParams();
  if (runId) p.set("run_id", runId);
  if (task) p.set("task", task);
  const qs = p.toString() ? `?${p.toString()}` : "";
  return fetchJSON(`/api/attribution${qs}`);
}

export async function getLatexExport() {
  if (isStatic()) {
    return {
      latex: "% Run `latentlab serve` or `latentlab report` locally for full LaTeX table generation.",
      markdown: "",
    };
  }
  return fetchJSON("/api/export/latex");
}

export async function getProjection(body) {
  if (isStatic()) {
    const r = body.run_id || "run_0";
    const dims = body.dims || 2;
    return fetchJSON(`./static_data/runs/${encodeURIComponent(r)}/proj_${body.step}_pca_${dims}.json`);
  }
  return postJSON("/api/projection", body);
}

export async function getPlanningCatalog() {
  if (isStatic()) return fetchJSON("./static_data/planning/catalog.json");
  return fetchJSON("/api/planning/catalog");
}

export async function getPlanningPCA(task) {
  if (isStatic()) {
    return fetchJSON(`./static_data/planning/${encodeURIComponent(task)}/pca.json`);
  }
  return fetchJSON(`/api/planning/pca?task=${encodeURIComponent(task)}`);
}

/**
 * Fetch 3D PCA background cloud as compact Float32Array (Option A binary transport).
 * Falls back cleanly to pca.bg_3d in static mode or if binary endpoint is unavailable.
 */
export async function getPlanningBgCloud(task, pcaFallback = null) {
  if (!isStatic()) {
    try {
      const res = await fetch(`/api/bin/planning/bg/${encodeURIComponent(task)}`);
      if (res.ok) {
        const shape = (res.headers.get("X-LatentLab-Shape") || "0,3").split(",").map(Number);
        const buf = await res.arrayBuffer();
        const arr = new Float32Array(buf);
        if (arr.length === shape[0] * 3 && shape[0] > 0) {
          return arr;
        }
      }
    } catch {
      // fall through to JSON bg_3d
    }
  }
  const pts = pcaFallback?.bg_3d || [];
  const out = new Float32Array(pts.length * 3);
  for (let i = 0; i < pts.length; i++) {
    out[i * 3] = Number(pts[i][0]) || 0;
    out[i * 3 + 1] = Number(pts[i][1]) || 0;
    out[i * 3 + 2] = Number(pts[i][2]) || 0;
  }
  return out;
}

export async function getPlanningEpisode(task, bench, epIdx, planner) {
  if (isStatic()) {
    return fetchJSON(
      `./static_data/planning/${encodeURIComponent(task)}/episodes/${encodeURIComponent(bench)}_ep${epIdx}_${encodeURIComponent(planner)}.json`
    );
  }
  const p = new URLSearchParams({ task, bench, ep: String(epIdx) });
  if (planner) p.set("planner", planner);
  return fetchJSON(`/api/planning/episode?${p.toString()}`);
}

export function planningFrameUrl(task, filename) {
  if (!filename) return "";
  if (isStatic()) {
    return `./static_data/planning/${encodeURIComponent(task)}/frames/${encodeURIComponent(filename)}`;
  }
  return `/api/planning/frame/${encodeURIComponent(task)}/${encodeURIComponent(filename)}`;
}

export function thumbUrl(idx, runId = null) {
  if (isStatic()) {
    const r = runId || "run_0";
    return `./static_data/runs/${encodeURIComponent(r)}/thumbs/${String(idx).padStart(6, "0")}.jpg`;
  }
  const q = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return `/api/thumb/${idx}${q}`;
}
