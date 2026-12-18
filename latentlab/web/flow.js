/**
 * Semantic Architecture & Dual-Stream Gradient Flow DAG renderer for latentlab.
 * Visualizes forward activations (Rank / TwoNN / Hidden %) and backward gradient flows
 * (Task vs Regularizer conflict cosine and penetration thickness) across arbitrary DAGs.
 */

import { fmt } from "./charts.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) el.setAttribute(k, String(v));
  }
  if (text !== null && text !== undefined) el.textContent = String(text);
  return el;
}

function trunc(str, maxLen = 17) {
  const s = String(str ?? "");
  return s.length > maxLen ? s.slice(0, maxLen - 1) + "…" : s;
}

function fmtShortParams(n) {
  if (!n || !Number.isFinite(n)) return "";
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return `${n}`;
}

export function classifyGradientNode(gs) {
  if (!gs) return { state: "none", label: "No grad", color: "#64748b", badge: "—" };
  const t = gs.task_grad_norm ?? 0;
  const r = gs.reg_grad_norm ?? 0;
  const cos = gs.grad_cosine;
  const ratio = gs.reg_to_task_ratio;

  if (t <= 1e-9 && r <= 1e-9) {
    return { state: "none", label: "No grad flow", color: "#64748b", badge: "0 grad" };
  }
  if (t > 1e-9 && r <= 1e-9) {
    return { state: "task_only", label: "Task branch only", color: "#38bdf8", badge: "Task" };
  }
  if (r > 1e-9 && t <= 1e-9) {
    return { state: "reg_only", label: "Reg branch only", color: "#f97316", badge: "Reg" };
  }
  if (ratio !== null && ratio !== undefined && ratio >= 5.0 && (cos === null || cos < 0.15)) {
    return {
      state: "drowning",
      label: "Task drowning (reg ≫ task)",
      color: "#f43f5e",
      badge: `⚠ ${fmt(ratio, 1)}×`,
    };
  }
  if (cos !== null && cos !== undefined) {
    if (cos <= -0.45) {
      return { state: "conflict_severe", label: "Severe gradient war", color: "#f43f5e", badge: `⚔ ${fmt(cos, 2)}` };
    }
    if (cos <= -0.25) {
      return { state: "conflict", label: "Active gradient conflict", color: "#fb7185", badge: `⚔ ${fmt(cos, 2)}` };
    }
    if (cos >= 0.25) {
      return { state: "aligned", label: "Cooperative gradients", color: "#34d399", badge: `✓ +${fmt(cos, 2)}` };
    }
    return { state: "orthogonal", label: "Orthogonal (healthy)", color: "#94a3b8", badge: `⊥ ${fmt(cos, 2)}` };
  }
  return { state: "orthogonal", label: "Active", color: "#94a3b8", badge: "—" };
}

function normalizeGraph(summary) {
  const layers = summary?.layers || [];
  const raw = summary?.graph;
  if (raw && Array.isArray(raw.nodes) && raw.nodes.length) {
    return {
      nodes: raw.nodes.map((n) => ({ ...n })),
      edges: (raw.edges || []).map((e) => ({ ...e })),
    };
  }
  // Backward-compatible sequential fallback for runs logged before graph capture
  const nodes = layers.map((ln) => {
    const hs = summary?.hook_stats?.[ln] || {};
    const g = summary?.geometry?.[ln] || {};
    return {
      id: ln,
      kind: "layer",
      label: ln,
      module_type: hs.module_type || "layer",
      shape: hs.raw_shape || (g.dim ? [g.dim] : null),
      params: hs.params || null,
    };
  });
  const edges = [];
  for (let i = 0; i < layers.length - 1; i++) {
    edges.push({ source: layers[i], target: layers[i + 1], kind: "flow" });
  }
  return { nodes, edges };
}

function layoutDag(graph, { compact = false } = {}) {
  const nodes = graph.nodes || [];
  const edges = graph.edges || [];
  const byId = new Map(nodes.map((n) => [n.id, n]));

  const layerNodes = nodes.filter((n) => n.kind !== "loss");
  const lossNodes = nodes.filter((n) => n.kind === "loss");

  // Compute topological column index for each layer node from non-skip edges
  const inParents = new Map(layerNodes.map((n) => [n.id, []]));
  for (const e of edges) {
    if (e.kind === "skip") continue;
    if (inParents.has(e.target) && byId.get(e.source)?.kind !== "loss") {
      inParents.get(e.target).push(e.source);
    }
  }
  const colOf = new Map();
  const visiting = new Set();
  const getCol = (id) => {
    if (colOf.has(id)) return colOf.get(id);
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const parents = inParents.get(id) || [];
    let col = 0;
    for (const p of parents) {
      col = Math.max(col, getCol(p) + 1);
    }
    visiting.delete(id);
    colOf.set(id, col);
    return col;
  };
  layerNodes.forEach((n) => getCol(n.id));

  const maxLayerCol = layerNodes.reduce((m, n) => Math.max(m, colOf.get(n.id) ?? 0), 0);
  lossNodes.forEach((n) => colOf.set(n.id, maxLayerCol + 1));

  // Group columns preserving execution order within each column
  const columns = new Map();
  for (const n of [...layerNodes, ...lossNodes]) {
    const c = colOf.get(n.id) ?? 0;
    if (!columns.has(c)) columns.set(c, []);
    columns.get(c).push(n);
  }
  // Ensure task loss always sits above reg loss for visual consistency
  const lossCol = columns.get(maxLayerCol + 1);
  if (lossCol && lossCol.length > 1) {
    lossCol.sort((a, b) => (a.role === "task" ? -1 : b.role === "task" ? 1 : 0));
  }

  const nodeW = compact ? 156 : 174;
  const nodeH = compact ? 82 : 90;
  const lossW = compact ? 124 : 136;
  const lossH = compact ? 54 : 60;
  const colGap = compact ? 56 : 74;
  const rowGap = compact ? 30 : 38;
  const padX = 28;
  const hasSkips = edges.some((e) => e.kind === "skip");
  const padTop = hasSkips ? 54 : 30;
  const padBottom = 32;

  const maxRows = Math.max(1, ...Array.from(columns.values()).map((arr) => arr.length));
  const contentH = maxRows * nodeH + Math.max(0, maxRows - 1) * rowGap;
  const totalH = padTop + contentH + padBottom;

  const colKeys = Array.from(columns.keys()).sort((a, b) => a - b);
  const pos = new Map();
  let cursorX = padX;
  for (const c of colKeys) {
    const items = columns.get(c);
    const isLossCol = items.every((n) => n.kind === "loss");
    const w = isLossCol ? lossW : nodeW;
    const h = isLossCol ? lossH : nodeH;
    const colH = items.length * h + Math.max(0, items.length - 1) * rowGap;
    const startY = padTop + (contentH - colH) / 2;
    items.forEach((n, rowIdx) => {
      const x = cursorX;
      const y = startY + rowIdx * (h + rowGap);
      pos.set(n.id, { x, y, w, h, cx: x + w / 2, cy: y + h / 2, col: c, row: rowIdx });
    });
    cursorX += w + colGap;
  }
  const totalW = Math.max(420, cursorX - colGap + padX);

  return { pos, totalW, totalH, colOf };
}

function strokeWidthForGrad(norm, sharedMax) {
  if (!norm || norm <= 1e-12 || !sharedMax || sharedMax <= 1e-12) return 0;
  const rel = Math.min(1, Math.max(0, norm / sharedMax));
  // Smooth perceptual curve so 100% -> 6.8px, 25% -> 3.8px, 1% -> 1.1px hairline
  return 0.9 + 5.9 * Math.pow(rel, 0.45);
}

function cubicPath(x1, y1, x2, y2) {
  const dir = x2 >= x1 ? 1 : -1;
  const dx = Math.max(24, Math.abs(x2 - x1) * 0.46) * dir;
  return `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
}

function skipArcPath(src, dst) {
  const x1 = src.cx;
  const y1 = src.y;
  const x2 = dst.cx;
  const y2 = dst.y;
  const lift = Math.min(44, 22 + Math.abs(dst.col - src.col) * 8);
  const topY = Math.min(y1, y2) - lift;
  return `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${topY.toFixed(1)}, ${x2.toFixed(1)} ${topY.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
}

/**
 * Render an interactive semantic DAG into an <svg> element.
 */
export function renderFlowGraph(
  svg,
  {
    summary,
    lens = "gradients",
    activeLayer = null,
    onSelectLayer = null,
    onHover = null,
    compact = false,
  } = {}
) {
  if (!svg || !summary) return;
  svg.innerHTML = "";

  const graph = normalizeGraph(summary);
  const { pos, totalW, totalH } = layoutDag(graph, { compact });
  const gradients = summary.gradients || {};
  const geometry = summary.geometry || {};
  const directional = summary.directional_vs_ref || {};
  const anomalies = summary.anomalies || [];
  const refLayer = summary.ref_layer;
  const hasGradData = Object.keys(gradients).length > 0;
  const effectiveLens = lens === "gradients" && !hasGradData ? "geometry" : lens;

  // Compute anomalies per layer for crisp node badges
  const anomByLayer = new Map();
  for (const a of anomalies) {
    for (const l of a.layers || []) {
      if (!anomByLayer.has(l)) anomByLayer.set(l, []);
      anomByLayer.get(l).push(a);
    }
  }

  // Shared gradient magnitude scale so Task vs Reg ribbon thickness directly shows dominance & attenuation
  let sharedMaxGrad = 0;
  for (const g of Object.values(gradients)) {
    if (!g) continue;
    sharedMaxGrad = Math.max(sharedMaxGrad, g.task_grad_norm || 0, g.reg_grad_norm || 0);
  }

  svg.setAttribute("viewBox", `0 0 ${totalW} ${totalH}`);
  svg.setAttribute("width", String(totalW));
  svg.setAttribute("height", String(totalH));

  // Defs: crisp arrow markers + subtle glow filter
  const defs = svgEl("defs");
  const makeMarker = (id, color, size = 6) => {
    const m = svgEl("marker", {
      id,
      viewBox: "0 0 10 10",
      refX: "8",
      refY: "5",
      markerWidth: String(size),
      markerHeight: String(size),
      orient: "auto-start-reverse",
    });
    m.appendChild(svgEl("path", { d: "M 0 1.5 L 9 5 L 0 8.5 z", fill: color }));
    return m;
  };
  defs.appendChild(makeMarker("arrow-flow", "rgba(148,163,184,0.55)", 5.5));
  defs.appendChild(makeMarker("arrow-skip", "rgba(148,163,184,0.34)", 5));
  defs.appendChild(makeMarker("arrow-task", "#38bdf8", 5.5));
  defs.appendChild(makeMarker("arrow-reg", "#f97316", 5.5));
  svg.appendChild(defs);

  // Layer groups: skips -> main edges -> backward gradient ribbons -> nodes
  const gSkips = svgEl("g", { class: "flow-layer-skips" });
  const gEdges = svgEl("g", { class: "flow-layer-edges" });
  const gGrads = svgEl("g", { class: "flow-layer-grads" });
  const gNodes = svgEl("g", { class: "flow-layer-nodes" });
  svg.append(gSkips, gEdges, gGrads, gNodes);

  const nodesById = new Map(graph.nodes.map((n) => [n.id, n]));

  // Draw edges + backward gradient streams
  for (const edge of graph.edges) {
    const src = pos.get(edge.source);
    const dst = pos.get(edge.target);
    if (!src || !dst) continue;

    if (edge.kind === "skip") {
      gSkips.appendChild(
        svgEl("path", {
          d: skipArcPath(src, dst),
          fill: "none",
          stroke: "rgba(148, 163, 184, 0.24)",
          "stroke-width": "1.35",
          "stroke-dasharray": "4 4",
          "marker-end": "url(#arrow-skip)",
        })
      );
      continue;
    }

    const x1 = src.x + src.w;
    const y1 = src.cy;
    const x2 = dst.x;
    const y2 = dst.cy;
    const baseD = cubicPath(x1, y1, x2, y2);

    // Base structural forward wire
    const wireColor =
      edge.kind === "loss_task"
        ? "rgba(56, 189, 248, 0.26)"
        : edge.kind === "loss_reg"
        ? "rgba(249, 115, 22, 0.26)"
        : "rgba(148, 163, 184, 0.28)";
    gEdges.appendChild(
      svgEl("path", {
        d: baseD,
        fill: "none",
        stroke: wireColor,
        "stroke-width": "1.5",
        "marker-end": "url(#arrow-flow)",
      })
    );

    // Dual backward gradient ribbons (flowing right -> left from losses toward input)
    if (effectiveLens === "gradients" && sharedMaxGrad > 1e-12) {
      const gSrc = gradients[edge.source] || null;
      const gDst = gradients[edge.target] || null;
      const dstNode = nodesById.get(edge.target);

      const carriesTask =
        gSrc &&
        (gSrc.task_grad_norm || 0) > 1e-12 &&
        (edge.kind === "loss_task" || (dstNode?.kind === "layer" && gDst && (gDst.task_grad_norm || 0) > 1e-12));
      const carriesReg =
        gSrc &&
        (gSrc.reg_grad_norm || 0) > 1e-12 &&
        (edge.kind === "loss_reg" || (dstNode?.kind === "layer" && gDst && (gDst.reg_grad_norm || 0) > 1e-12));

      if (carriesTask) {
        const normVal =
          edge.kind === "loss_task"
            ? gSrc.task_grad_norm
            : Math.min(gSrc.task_grad_norm, gDst.task_grad_norm || gSrc.task_grad_norm);
        const sw = strokeWidthForGrad(normVal, sharedMaxGrad);
        const rel = normVal / sharedMaxGrad;
        const off = carriesReg ? -5 : 0;
        // Reversed path (dst -> src) so animated dashes visibly travel backward!
        const revD = cubicPath(x2 - 2, y2 + off, x1 + 2, y1 + off);
        gGrads.appendChild(
          svgEl("path", {
            d: revD,
            fill: "none",
            stroke: "#38bdf8",
            "stroke-width": sw.toFixed(2),
            "stroke-opacity": (0.28 + 0.58 * Math.pow(rel, 0.35)).toFixed(2),
            "stroke-linecap": "round",
          })
        );
        if (sw >= 1.6) {
          gGrads.appendChild(
            svgEl("path", {
              d: revD,
              class: "flow-pulse-path",
              fill: "none",
              stroke: "#bae6fd",
              "stroke-width": Math.max(1, sw * 0.32).toFixed(2),
              "stroke-opacity": "0.65",
              "stroke-dasharray": "5 16",
            })
          );
        }
      }

      if (carriesReg) {
        const normVal =
          edge.kind === "loss_reg"
            ? gSrc.reg_grad_norm
            : Math.min(gSrc.reg_grad_norm, gDst.reg_grad_norm || gSrc.reg_grad_norm);
        const sw = strokeWidthForGrad(normVal, sharedMaxGrad);
        const rel = normVal / sharedMaxGrad;
        const off = carriesTask ? 5 : 0;
        const revD = cubicPath(x2 - 2, y2 + off, x1 + 2, y1 + off);
        const isVanishing = rel < 0.04;
        gGrads.appendChild(
          svgEl("path", {
            d: revD,
            fill: "none",
            stroke: "#f97316",
            "stroke-width": sw.toFixed(2),
            "stroke-opacity": (isVanishing ? 0.28 : 0.32 + 0.62 * Math.pow(rel, 0.35)).toFixed(2),
            "stroke-dasharray": isVanishing ? "3 4" : null,
            "stroke-linecap": "round",
          })
        );
        if (sw >= 1.6 && !isVanishing) {
          gGrads.appendChild(
            svgEl("path", {
              d: revD,
              class: "flow-pulse-path",
              fill: "none",
              stroke: "#fed7aa",
              "stroke-width": Math.max(1, sw * 0.32).toFixed(2),
              "stroke-opacity": "0.68",
              "stroke-dasharray": "5 16",
            })
          );
        }
      }
    }
  }

  // Draw nodes
  for (const node of graph.nodes) {
    const box = pos.get(node.id);
    if (!box) continue;

    if (node.kind === "loss") {
      const isTask = node.role === "task";
      const active = node.active !== false;
      const accent = isTask ? "#38bdf8" : "#f97316";
      const fill = isTask ? "rgba(56, 189, 248, 0.11)" : "rgba(249, 115, 22, 0.11)";
      const g = svgEl("g", {
        class: `flow-loss-node${active ? "" : " is-inactive"}`,
        transform: `translate(${box.x}, ${box.y})`,
      });
      g.appendChild(
        svgEl("rect", {
          x: 0,
          y: 0,
          width: box.w,
          height: box.h,
          rx: 18,
          fill: active ? fill : "rgba(15, 23, 42, 0.65)",
          stroke: active ? accent : "rgba(148, 163, 184, 0.22)",
          "stroke-width": active ? "1.6" : "1.1",
          "stroke-dasharray": active ? null : "4 3",
        })
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: box.w / 2,
            y: 23,
            "text-anchor": "middle",
            fill: active ? accent : "#64748b",
            "font-size": compact ? "11" : "12",
            "font-weight": "650",
            "font-family": "ui-monospace, Menlo, monospace",
          },
          trunc(node.label || (isTask ? "L_task" : "L_reg"), 15)
        )
      );
      const subTxt = !active
        ? "inactive (0)"
        : node.value !== null && node.value !== undefined
        ? `loss ${fmt(node.value, 3)}`
        : isTask
        ? "task gradient"
        : "reg gradient";
      g.appendChild(
        svgEl(
          "text",
          {
            x: box.w / 2,
            y: box.h - 14,
            "text-anchor": "middle",
            fill: "#8b9bb4",
            "font-size": "10",
            "font-family": "ui-monospace, Menlo, monospace",
          },
          subTxt
        )
      );
      gNodes.appendChild(g);
      continue;
    }

    // Layer node card
    const isSelected = node.id === activeLayer;
    const isRef = node.id === refLayer;
    const gs = gradients[node.id] || null;
    const gm = geometry[node.id] || {};
    const dir = directional[node.id] || {};
    const layerAnoms = anomByLayer.get(node.id) || [];

    let strokeColor = "rgba(255, 255, 255, 0.13)";
    let fillColor = "#111927";
    let badgeText = "";
    let badgeColor = "#94a3b8";
    let barLeftFrac = 0;
    let barLeftColor = "#38bdf8";
    let barRightFrac = 0;
    let barRightColor = "#f97316";
    let bottomText = "";

    if (effectiveLens === "gradients") {
      const cls = classifyGradientNode(gs);
      badgeText = cls.badge;
      badgeColor = cls.color;
      if (cls.state === "conflict_severe" || cls.state === "drowning") {
        strokeColor = "#f43f5e";
        fillColor = "rgba(244, 63, 94, 0.12)";
      } else if (cls.state === "conflict") {
        strokeColor = "rgba(251, 113, 133, 0.78)";
        fillColor = "rgba(244, 63, 94, 0.08)";
      } else if (cls.state === "aligned") {
        strokeColor = "rgba(52, 211, 153, 0.58)";
        fillColor = "rgba(52, 211, 153, 0.06)";
      } else if (cls.state === "task_only") {
        strokeColor = "rgba(56, 189, 248, 0.45)";
      } else if (cls.state === "reg_only") {
        strokeColor = "rgba(249, 115, 22, 0.5)";
      }
      const tn = gs?.task_grad_norm || 0;
      const rn = gs?.reg_grad_norm || 0;
      const tot = tn + rn;
      if (tot > 1e-12) {
        barLeftFrac = tn / tot;
        barRightFrac = rn / tot;
      }
      if (gs?.reg_to_task_ratio !== null && gs?.reg_to_task_ratio !== undefined) {
        bottomText = `reg/task ${fmt(gs.reg_to_task_ratio, 2)}×`;
      } else if (rn > 1e-12) {
        bottomText = `||∇r|| ${fmt(rn, 3)}`;
      } else if (tn > 1e-12) {
        bottomText = `||∇t|| ${fmt(tn, 3)}`;
      } else {
        bottomText = "no gradient";
      }
    } else if (effectiveLens === "geometry") {
      const er = gm.effective_rank;
      const id = gm.intrinsic_dim_twonn;
      const ratio = gm.effective_rank_ratio ?? 0;
      const fold = gm.folding_ratio;
      const hasFolding = fold !== null && fold !== undefined && er >= 4 && fold >= 2.8;
      const hasAlert = layerAnoms.some((a) => ["token_sink", "masked_collapse", "rank_collapse"].includes(a.kind));
      if (hasAlert) {
        strokeColor = "#f43f5e";
        fillColor = "rgba(244, 63, 94, 0.09)";
        badgeColor = "#fda4af";
        badgeText = "alert";
      } else if (hasFolding) {
        strokeColor = "#f97316";
        fillColor = "rgba(249, 115, 22, 0.09)";
        badgeColor = "#fdba74";
        badgeText = `${fmt(fold, 1)}× fold`;
      } else {
        strokeColor = ratio >= 0.4 ? "rgba(52, 211, 153, 0.5)" : "rgba(96, 165, 250, 0.42)";
        badgeColor = ratio >= 0.4 ? "#34d399" : "#93c5fd";
        badgeText = `${Math.round(ratio * 100)}% rk`;
      }
      barLeftFrac = Math.min(1, Math.max(0, ratio));
      barLeftColor = hasFolding ? "#f97316" : "#60a5fa";
      bottomText = `Rk ${fmt(er, 1)}${id != null ? ` · ID ${fmt(id, 1)}` : ""}`;
    } else {
      // Information lens: Hidden variance vs Z
      const hv = dir.hidden_variance_fraction ?? 0;
      const r2 = dir.r2_layer_to_ref;
      if (hv >= 0.35) {
        strokeColor = "#f97316";
        fillColor = "rgba(249, 115, 22, 0.10)";
        badgeColor = "#fdba74";
      } else {
        strokeColor = isRef ? "rgba(96, 165, 250, 0.55)" : "rgba(52, 211, 153, 0.42)";
        badgeColor = isRef ? "#93c5fd" : "#6ee7b7";
      }
      badgeText = isRef ? "ref Z" : `${Math.round(hv * 100)}% hid`;
      barLeftFrac = Math.min(1, Math.max(0, hv));
      barLeftColor = "#f97316";
      bottomText = isRef ? "final projection" : `R²(L→Z) ${fmt(r2, 2)}`;
    }

    const g = svgEl("g", {
      class: `flow-node${isSelected ? " is-selected" : ""}`,
      transform: `translate(${box.x}, ${box.y})`,
      style: "cursor: pointer;",
    });

    if (isSelected) {
      g.appendChild(
        svgEl("rect", {
          x: -3,
          y: -3,
          width: box.w + 6,
          height: box.h + 6,
          rx: 13,
          fill: "none",
          stroke: "rgba(245, 196, 81, 0.45)",
          "stroke-width": "2.5",
        })
      );
    }

    g.appendChild(
      svgEl("rect", {
        x: 0,
        y: 0,
        width: box.w,
        height: box.h,
        rx: 10,
        fill: fillColor,
        stroke: isSelected ? "#f5c451" : strokeColor,
        "stroke-width": isSelected ? "2" : "1.4",
        "stroke-dasharray": isRef && !isSelected ? "5 3" : null,
      })
    );

    // Layer title
    g.appendChild(
      svgEl(
        "text",
        {
          x: 11,
          y: 22,
          fill: isSelected ? "#f5c451" : "#eef3fb",
          "font-size": compact ? "11" : "12",
          "font-weight": "650",
          "font-family": "ui-monospace, Menlo, monospace",
        },
        trunc(node.label || node.id, compact ? 11 : 13)
      )
    );

    // Status pill top-right
    if (badgeText) {
      g.appendChild(
        svgEl(
          "text",
          {
            x: box.w - 10,
            y: 21,
            "text-anchor": "end",
            fill: badgeColor,
            "font-size": "10",
            "font-weight": "600",
            "font-family": "ui-monospace, Menlo, monospace",
          },
          badgeText
        )
      );
    }

    // Module type + dim/params metadata line
    const shapeStr = Array.isArray(node.shape) && node.shape.length ? `[${node.shape.join("×")}]` : gm.dim ? `${gm.dim}D` : "";
    const pStr = fmtShortParams(node.params);
    const rawMod = String(node.module_type || "layer");
    const modShort = compact && rawMod === "Sequential" ? "Seq" : trunc(rawMod, compact ? 9 : 11);
    const metaLine = [modShort, shapeStr, pStr].filter(Boolean).join(" · ");
    g.appendChild(
      svgEl(
        "text",
        {
          x: 11,
          y: 40,
          fill: "#8b9bb4",
          "font-size": "9.5",
          "font-family": "ui-monospace, Menlo, monospace",
        },
        trunc(metaLine, compact ? 23 : 26)
      )
    );

    // Proportional balance / metric bar
    const barX = 11;
    const barY = box.h - 32;
    const barW = box.w - 22;
    const barH = 6;
    g.appendChild(
      svgEl("rect", {
        x: barX,
        y: barY,
        width: barW,
        height: barH,
        rx: 3,
        fill: "rgba(255, 255, 255, 0.06)",
      })
    );
    if (barLeftFrac > 0.005) {
      g.appendChild(
        svgEl("rect", {
          x: barX,
          y: barY,
          width: Math.max(2, barW * barLeftFrac),
          height: barH,
          rx: 3,
          fill: barLeftColor,
        })
      );
    }
    if (barRightFrac > 0.005) {
      const rw = Math.max(2, barW * barRightFrac);
      g.appendChild(
        svgEl("rect", {
          x: barX + barW - rw,
          y: barY,
          width: rw,
          height: barH,
          rx: 3,
          fill: barRightColor,
        })
      );
    }

    // Bottom readout
    g.appendChild(
      svgEl(
        "text",
        {
          x: 11,
          y: box.h - 11,
          fill: "#cbd5e1",
          "font-size": "10",
          "font-family": "ui-monospace, Menlo, monospace",
        },
        bottomText
      )
    );
    if (layerAnoms.length) {
      g.appendChild(
        svgEl(
          "circle",
          {
            cx: box.w - 13,
            cy: box.h - 14,
            r: 4,
            fill: layerAnoms.some((a) => a.severity === "alert") ? "#f43f5e" : "#f97316",
          }
        )
      );
    }

    g.addEventListener("click", () => {
      if (onSelectLayer) onSelectLayer(node.id);
    });
    if (onHover) {
      g.addEventListener("mousemove", (evt) => {
        const lines = [`<strong>${node.id}</strong> <span class="muted">(${node.module_type || "layer"})</span>`];
        if (gs) {
          lines.push(`Grad cos: <span class="mono">${fmt(gs.grad_cosine, 3)}</span> · reg/task: <span class="mono">${gs.reg_to_task_ratio != null ? fmt(gs.reg_to_task_ratio, 2) + "×" : "—"}</span>`);
          lines.push(`||∇Task||: <span class="mono">${fmt(gs.task_grad_norm, 4)}</span> · ||∇Reg||: <span class="mono">${fmt(gs.reg_grad_norm, 4)}</span>`);
        }
        lines.push(`Eff. Rank: <span class="mono">${fmt(gm.effective_rank, 1)}</span> · TwoNN ID: <span class="mono">${fmt(gm.intrinsic_dim_twonn, 1)}</span>`);
        if (dir.hidden_variance_fraction != null) {
          lines.push(`Hidden vs ${refLayer}: <span class="mono">${(dir.hidden_variance_fraction * 100).toFixed(1)}%</span>`);
        }
        onHover(evt, lines.join("<br>"));
      });
      g.addEventListener("mouseleave", (evt) => onHover(evt, ""));
    }

    gNodes.appendChild(g);
  }
}

/**
 * Draw a crisp 2D polar vector angle dial showing Task vs Reg gradient direction & relative magnitude.
 */
export function renderVectorDial(svg, gradStat, gradMeta = {}) {
  if (!svg) return;
  svg.innerHTML = "";
  const w = 156;
  const h = 156;
  const cx = w / 2;
  const cy = h / 2;
  const R = 52;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  // Background radar rings & orthogonal crosshairs
  svg.appendChild(svgEl("circle", { cx, cy, r: R, fill: "rgba(15, 23, 42, 0.7)", stroke: "rgba(148,163,184,0.18)", "stroke-width": "1" }));
  svg.appendChild(svgEl("circle", { cx, cy, r: R * 0.5, fill: "none", stroke: "rgba(148,163,184,0.10)", "stroke-dasharray": "3 3" }));
  svg.appendChild(svgEl("line", { x1: cx - R - 4, y1: cy, x2: cx + R + 4, y2: cy, stroke: "rgba(148,163,184,0.14)" }));
  svg.appendChild(svgEl("line", { x1: cx, y1: cy - R - 4, x2: cx, y2: cy + R + 4, stroke: "rgba(148,163,184,0.14)" }));

  const tn = gradStat?.task_grad_norm || 0;
  const rn = gradStat?.reg_grad_norm || 0;
  const cos = gradStat?.grad_cosine;

  if (tn <= 1e-12 && rn <= 1e-12) {
    svg.appendChild(
      svgEl("text", { x: cx, y: cy + 4, "text-anchor": "middle", fill: "#64748b", "font-size": "11" }, "No gradients")
    );
    return;
  }

  const maxN = Math.max(tn, rn, 1e-12);
  const lenT = tn > 1e-12 ? 14 + (R - 16) * Math.pow(tn / maxN, 0.45) : 0;
  const lenR = rn > 1e-12 ? 14 + (R - 16) * Math.pow(rn / maxN, 0.45) : 0;

  // Task arrow along 0 deg (+x)
  const drawArrow = (angleRad, len, color, label) => {
    if (len <= 0) return;
    const x2 = cx + Math.cos(angleRad) * len;
    const y2 = cy - Math.sin(angleRad) * len;
    svg.appendChild(
      svgEl("line", {
        x1: cx,
        y1: cy,
        x2: x2.toFixed(1),
        y2: y2.toFixed(1),
        stroke: color,
        "stroke-width": "2.6",
        "stroke-linecap": "round",
      })
    );
    // Arrowhead dot
    svg.appendChild(svgEl("circle", { cx: x2.toFixed(1), cy: y2.toFixed(1), r: 3.4, fill: color }));
    const lx = cx + Math.cos(angleRad) * (len + 13);
    const ly = cy - Math.sin(angleRad) * (len + 13) + 3;
    svg.appendChild(
      svgEl(
        "text",
        {
          x: Math.min(w - 14, Math.max(14, lx)).toFixed(1),
          y: Math.min(h - 8, Math.max(12, ly)).toFixed(1),
          "text-anchor": "middle",
          fill: color,
          "font-size": "9.5",
          "font-weight": "650",
          "font-family": "ui-monospace, Menlo, monospace",
        },
        label
      )
    );
  };

  if (cos !== null && cos !== undefined) {
    const theta = Math.acos(Math.max(-1, Math.min(1, cos)));
    const deg = Math.round((theta * 180) / Math.PI);
    const arcR = 22;
    const ax = cx + Math.cos(theta) * arcR;
    const ay = cy - Math.sin(theta) * arcR;
    const wedgeColor = cos <= -0.25 ? "rgba(244, 63, 94, 0.28)" : cos >= 0.25 ? "rgba(52, 211, 153, 0.22)" : "rgba(148, 163, 184, 0.16)";
    svg.appendChild(
      svgEl("path", {
        d: `M ${cx} ${cy} L ${(cx + arcR).toFixed(1)} ${cy} A ${arcR} ${arcR} 0 0 0 ${ax.toFixed(1)} ${ay.toFixed(1)} Z`,
        fill: wedgeColor,
      })
    );
    drawArrow(0, lenT, "#38bdf8", "Task");
    drawArrow(theta, lenR, "#f97316", "Reg");
    svg.appendChild(
      svgEl(
        "text",
        {
          x: cx,
          y: h - 6,
          "text-anchor": "middle",
          fill: cos <= -0.25 ? "#fda4af" : cos >= 0.25 ? "#6ee7b7" : "#94a3b8",
          "font-size": "10.5",
          "font-weight": "600",
          "font-family": "ui-monospace, Menlo, monospace",
        },
        `θ = ${deg}°  (cos ${fmt(cos, 2)})`
      )
    );
  } else {
    drawArrow(0, lenT, "#38bdf8", gradMeta.task_label || "Task");
    drawArrow(Math.PI / 2, lenR, "#f97316", gradMeta.reg_label || "Reg");
    svg.appendChild(
      svgEl(
        "text",
        {
          x: cx,
          y: h - 6,
          "text-anchor": "middle",
          fill: "#8b9bb4",
          "font-size": "10",
          "font-family": "ui-monospace, Menlo, monospace",
        },
        tn > 1e-12 ? "Task branch only" : "Reg branch only"
      )
    );
  }
  svg.appendChild(svgEl("circle", { cx, cy, r: 2.5, fill: "#eef3fb" }));
}
