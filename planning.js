/**
 * Planning Observatory workspace (Guarded Flow+V / Flow solo / INTACT / CEM, plus v1 legacy Sys 1/2).
 * Features:
 *   - Real + translucent Imagined Ghost overlay (toggle ON/OFF, tint/blend/diff, alpha slider)
 *   - Side-by-side A vs B comparison synced by env action step t
 *   - Interactive 2D / 3D PCA Latent Viewer (Three.js + OrbitControls) with shared coords,
 *     candidate fan (Flow mode #0 + K alternatives), real & imagined trails, drift vector, and goal z_g
 *   - Live latent vector heatmap (12x16): z_real, z_imag, |z_imag - z_real|
 *   - Synchronized charts: V(z), Latent Drift (or v1 Risk vs tau), Guarded ΔJ vs δ / Horizon / WM calls
 *   - One-click server-side GIF export preserving current view (compare, ghost, 2D/3D angle, fps)
 */
import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function fmtNum(v, dec = 2) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(dec);
}

function makeRoundedDotTex() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  g.fillStyle = "#ffffff";
  g.beginPath();
  g.arc(32, 32, 28, 0, Math.PI * 2);
  g.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeStarTex(fill = "#facc15") {
  const c = document.createElement("canvas");
  c.width = c.height = 96;
  const g = c.getContext("2d");
  g.translate(48, 48);
  g.beginPath();
  for (let i = 0; i < 10; i += 1) {
    const r = i % 2 === 0 ? 40 : 17;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    if (i === 0) g.moveTo(Math.cos(a) * r, Math.sin(a) * r);
    else g.lineTo(Math.cos(a) * r, Math.sin(a) * r);
  }
  g.closePath();
  g.fillStyle = fill;
  g.fill();
  g.lineWidth = 5;
  g.strokeStyle = "#090d14";
  g.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeCrossTex(color = "#f97316") {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  g.strokeStyle = color;
  g.lineWidth = 12;
  g.lineCap = "round";
  g.beginPath();
  g.moveTo(12, 12); g.lineTo(52, 52);
  g.moveTo(52, 12); g.lineTo(12, 52);
  g.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/* ==================== COLORMAPS ==================== */
function rdbuColor(t) {
  // t in [-1, 1] -> crisp blue-white-red
  const v = clamp(t, -1, 1);
  if (v < 0) {
    const u = 1 + v; // 0..1 (0=blue, 1=white)
    return [
      Math.round(35 + 205 * u),
      Math.round(105 + 135 * u),
      Math.round(215 + 30 * u),
    ];
  }
  const u = v; // 0..1 (0=white, 1=red)
  return [
    Math.round(240 + 4 * u),
    Math.round(240 - 175 * u),
    Math.round(245 - 185 * u),
  ];
}

function infernoColor(t) {
  const v = clamp(t, 0, 1);
  const stops = [
    [10, 10, 26],
    [87, 16, 110],
    [188, 55, 84],
    [249, 142, 9],
    [252, 255, 164],
  ];
  const s = v * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

/* ==================== 2D / 3D THREE.JS PCA VIEWER ==================== */
function createPlanningPCAViewer(canvas, { onSelectCandidate } = {}) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x0c1320, 1);

  const scene = new THREE.Scene();
  const bgGroup = new THREE.Group();
  const gridGroup = new THREE.Group();
  const dynGroup = new THREE.Group();
  scene.add(gridGroup, bgGroup, dynGroup);

  const dotTex = makeRoundedDotTex();
  const starTex = makeStarTex("#facc15");
  const crossTexA = makeCrossTex("#f97316");
  const crossTexB = makeCrossTex("#e879f9");
  const crossTexSel = makeCrossTex("#22d3ee");

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let pickables = [];
  let downPos = { x: 0, y: 0 };

  let camera = null;
  let controls = null;
  let dims = 2;
  let bounds = { cx: 0, cy: 0, cz: 0, span: 1 };
  let lastArgs = null;
  let lastBgPtsRef = null;
  let lastBgDims = null;

  function pickAt(clientX, clientY) {
    if (!camera || !pickables.length) return null;
    const rect = canvas.getBoundingClientRect();
    pointer.x = ((clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
    pointer.y = -((clientY - rect.top) / Math.max(rect.height, 1)) * 2 + 1;
    raycaster.params.Line = { threshold: dims === 3 ? 0.08 : 0.06 };
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(pickables, false);
    if (!hits.length) return null;
    // Prefer endpoints (sprites) over lines when close
    const spHit = hits.find((h) => h.object.isSprite);
    const chosen = spHit || hits[0];
    return chosen.object.userData || null;
  }

  canvas.addEventListener("pointerdown", (e) => {
    downPos = { x: e.clientX, y: e.clientY };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!onSelectCandidate) return;
    const hit = pickAt(e.clientX, e.clientY);
    canvas.style.cursor = hit ? "pointer" : (dims === 3 ? "grab" : "default");
  });
  canvas.addEventListener("pointerup", (e) => {
    if (!onSelectCandidate) return;
    const moved = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
    if (moved > 5) return; // user was orbiting/panning, not clicking
    const hit = pickAt(e.clientX, e.clientY);
    if (hit && hit.candIdx !== undefined) {
      onSelectCandidate(hit.candIdx, hit.who);
    }
  });

  function setupCamera(newDims) {
    dims = newDims;
    const w = Math.max(1, canvas.clientWidth || 420);
    const h = Math.max(1, canvas.clientHeight || 340);
    renderer.setSize(w, h, false);
    if (controls) controls.dispose();

    if (dims === 3) {
      camera = new THREE.PerspectiveCamera(42, w / h, 0.05, 100);
      camera.position.set(1.85, 1.35, 2.25);
      controls = new OrbitControls(camera, canvas);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.enableRotate = true;
      controls.addEventListener("change", renderOnce);
    } else {
      const asp = w / h;
      const half = 1.25;
      camera = new THREE.OrthographicCamera(-half * asp, half * asp, half, -half, -10, 10);
      camera.position.set(0, 0, 5);
      camera.lookAt(0, 0, 0);
      controls = new OrbitControls(camera, canvas);
      controls.enableRotate = false;
      controls.enableDamping = true;
      controls.mouseButtons = {
        LEFT: THREE.MOUSE.PAN,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.PAN,
      };
      controls.addEventListener("change", renderOnce);
    }
    controls.update();
    rebuildAxes();
  }

  function clearGroup(g) {
    while (g.children.length) {
      const obj = g.children.pop();
      if (obj.children && obj.children.length) clearGroup(obj);
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    }
  }

  function rebuildAxes() {
    clearGroup(gridGroup);
    const mat = new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.9 });
    if (dims === 3) {
      const grid = new THREE.GridHelper(2.2, 6, 0x334155, 0x1e293b);
      grid.position.y = -1.0;
      gridGroup.add(grid);
      // Thin RGB axis lines
      const axes = [
        [[-1.1, -1, -1.1], [1.1, -1, -1.1], 0x60a5fa],
        [[-1.1, -1, -1.1], [-1.1, 1.1, -1.1], 0x34d399],
        [[-1.1, -1, -1.1], [-1.1, -1, 1.1], 0xf97316],
      ];
      axes.forEach(([a, b, col]) => {
        const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...a), new THREE.Vector3(...b)]);
        gridGroup.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.6 })));
      });
    } else {
      for (let i = -2; i <= 2; i += 1) {
        const t = i * 0.5;
        gridGroup.add(new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-1.2, t, -0.5), new THREE.Vector3(1.2, t, -0.5)]),
          mat
        ));
        gridGroup.add(new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(t, -1.2, -0.5), new THREE.Vector3(t, 1.2, -0.5)]),
          mat
        ));
      }
    }
  }

  function normPt(p) {
    return new THREE.Vector3(
      (Number(p[0]) - bounds.cx) / bounds.span,
      (Number(p[1]) - bounds.cy) / bounds.span,
      dims === 3 ? (Number(p[2]) - bounds.cz) / bounds.span : 0
    );
  }

  function makeLine(pts, color, { dashed = false, opacity = 1.0, linewidth = 1 } = {}) {
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    let mat;
    if (dashed) {
      mat = new THREE.LineDashedMaterial({ color, dashSize: 0.055, gapSize: 0.035, transparent: opacity < 1, opacity, linewidth });
    } else {
      mat = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity, linewidth });
    }
    const line = new THREE.Line(geom, mat);
    if (dashed) line.computeLineDistances();
    return line;
  }

  function makeThickPolyline(pts, color, { radius = 0.014, opacity = 1.0, renderOrder = 12 } = {}) {
    const group = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({
      color,
      transparent: opacity < 1,
      opacity,
      depthTest: dims === 3,
      depthWrite: false,
    });
    const up = new THREE.Vector3(0, 1, 0);
    for (let i = 0; i < pts.length - 1; i += 1) {
      const a = pts[i];
      const b = pts[i + 1];
      const dir = new THREE.Vector3().subVectors(b, a);
      const len = dir.length();
      if (len < 1e-5) continue;
      const geom = new THREE.CylinderGeometry(radius, radius, len, 8, 1);
      const seg = new THREE.Mesh(geom, mat);
      seg.position.addVectors(a, b).multiplyScalar(0.5);
      seg.quaternion.setFromUnitVectors(up, dir.normalize());
      seg.renderOrder = renderOrder;
      group.add(seg);
    }
    group.renderOrder = renderOrder;
    return group;
  }

  function makeSprite(pos, tex, size, color = 0xffffff) {
    const mat = new THREE.SpriteMaterial({ map: tex, color, transparent: true, depthTest: dims === 3 });
    const sp = new THREE.Sprite(mat);
    sp.position.copy(pos);
    sp.scale.set(size, size, 1);
    sp.renderOrder = 20;
    return sp;
  }

  function renderOnce() {
    if (!camera) return;
    renderer.render(scene, camera);
  }

  function quantile(sorted, q) {
    if (!sorted.length) return 0;
    const pos = clamp(q, 0, 1) * (sorted.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(sorted.length - 1, lo + 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function setBoundsFromPoints(ptsList, { loPct = 0, hiPct = 1 } = {}) {
    if (!ptsList.length) {
      bounds = { cx: 0, cy: 0, cz: 0, span: 1 };
      return;
    }
    let minX, maxX, minY, maxY, minZ, maxZ;
    if (loPct > 0 || hiPct < 1) {
      const xs = ptsList.map((p) => Number(p[0])).sort((a, b) => a - b);
      const ys = ptsList.map((p) => Number(p[1])).sort((a, b) => a - b);
      const zs = ptsList.map((p) => Number(p[2] || 0)).sort((a, b) => a - b);
      minX = quantile(xs, loPct); maxX = quantile(xs, hiPct);
      minY = quantile(ys, loPct); maxY = quantile(ys, hiPct);
      minZ = quantile(zs, loPct); maxZ = quantile(zs, hiPct);
    } else {
      minX = Infinity; maxX = -Infinity;
      minY = Infinity; maxY = -Infinity;
      minZ = Infinity; maxZ = -Infinity;
      ptsList.forEach((p) => {
        minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]);
        minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]);
        minZ = Math.min(minZ, p[2] || 0); maxZ = Math.max(maxZ, p[2] || 0);
      });
    }
    if (!Number.isFinite(minX)) {
      bounds = { cx: 0, cy: 0, cz: 0, span: 1 };
      return;
    }
    const span = Math.max(maxX - minX, maxY - minY, dims === 3 ? (maxZ - minZ) : 0, 1e-4) * 0.56;
    bounds = {
      cx: (minX + maxX) / 2,
      cy: (minY + maxY) / 2,
      cz: (minZ + maxZ) / 2,
      span,
    };
  }

  function update(args) {
    lastArgs = args;
    const {
      bgPts = [],
      bgOpacity = 0.35,
      goalPt = [0, 0, 0],
      epA = null,
      frameA = null,
      epB = null,
      frameB = null,
      showFan = true,
      showDrift = true,
      selectedCand = null,
    } = args || {};

    if (!camera) setupCamera(dims);

    // Keep bounds & background cloud fixed to the shared task latent space (p1..p99 of bgPts)
    // so switching planners, toggling the fan, or changing episodes never shifts/rescales the PCA.
    const bgChanged = bgPts !== lastBgPtsRef || dims !== lastBgDims;
    if (bgPts.length) {
      if (bgChanged) {
        setBoundsFromPoints(bgPts, { loPct: 0.01, hiPct: 0.99 });
        clearGroup(bgGroup);
        const posArr = new Float32Array(bgPts.length * 3);
        for (let i = 0; i < bgPts.length; i += 1) {
          const v = normPt(bgPts[i]);
          posArr[i * 3] = v.x;
          posArr[i * 3 + 1] = v.y;
          posArr[i * 3 + 2] = v.z;
        }
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
        const m = new THREE.PointsMaterial({ color: 0x475569, size: dims === 3 ? 0.028 : 3.0, sizeAttenuation: dims === 3, transparent: true, opacity: clamp(Number(bgOpacity), 0, 1), depthWrite: false });
        const ptsObj = new THREE.Points(g, m);
        ptsObj.visible = bgOpacity > 0;
        bgGroup.add(ptsObj);
        lastBgPtsRef = bgPts;
        lastBgDims = dims;
      } else {
        const val = clamp(Number(bgOpacity), 0, 1);
        bgGroup.children.forEach((child) => {
          if (child.material) child.material.opacity = val;
          child.visible = val > 0;
        });
      }
    } else {
      const focusPts = [goalPt];
      const collect = (ep, f) => {
        if (!ep || !f) return;
        ep.frames.forEach((fr) => {
          focusPts.push(fr.z_real_pca, fr.z_imag_pca);
        });
      };
      collect(epA, frameA);
      collect(epB, frameB);
      setBoundsFromPoints(focusPts);
      clearGroup(bgGroup);
      lastBgPtsRef = bgPts;
      lastBgDims = dims;
    }

    // Dynamic trajectories, fans, drift vectors, current markers & goal
    clearGroup(dynGroup);
    pickables = [];
    const drawEp = (ep, fCur, realHex, imagHex, crossTex, who) => {
      if (!ep || !fCur) return;
      // Candidate fan of current plan (clickable via Raycaster!)
      const plObj = (ep.plans || {})[fCur.plan_id];
      if (plObj && Array.isArray(plObj.fan)) {
        plObj.fan.forEach((tr, arrIdx) => {
          const cIdx = tr.idx !== undefined ? tr.idx : arrIdx;
          const isSel = selectedCand && selectedCand.who === who && selectedCand.candIdx === cIdx;
          if (!showFan && !isSel) return;
          const pts = (tr.pts || []).map(normPt);
          if (pts.length < 2) return;
          if (isSel) {
              const selLine = makeLine(pts, 0x22d3ee, { opacity: 1.0 });
              selLine.userData = { candIdx: cIdx, who };
              dynGroup.add(selLine);
              pickables.push(selLine);
              pts.slice(1, -1).forEach((p) => {
                dynGroup.add(makeSprite(p, dotTex, dims === 3 ? 0.068 : 0.048, 0x22d3ee));
              });
              const endCross = makeSprite(pts[pts.length - 1], crossTexSel, dims === 3 ? 0.145 : 0.105, 0xffffff);
              endCross.userData = { candIdx: cIdx, who };
              dynGroup.add(endCross);
              pickables.push(endCross);
            } else if (tr.winner) {
              const wLine = makeThickPolyline(pts, imagHex, {
                radius: dims === 3 ? 0.0085 : 0.0055,
                opacity: 0.96,
                renderOrder: 12,
              });
              wLine.children.forEach((seg) => {
                seg.userData = { candIdx: cIdx, who };
                pickables.push(seg);
              });
              dynGroup.add(wLine);
              pts.slice(1).forEach((p) => {
                const sp = makeSprite(p, dotTex, dims === 3 ? 0.072 : 0.052, imagHex);
                sp.userData = { candIdx: cIdx, who };
                sp.renderOrder = 18;
                dynGroup.add(sp);
                pickables.push(sp);
              });
            } else if (tr.is_mode) {
              // Deterministic Flow mode (#0) when overridden by ValueNet
              const mLine = makeLine(pts, 0xa855f7, { dashed: true, opacity: fCur.is_replan ? 0.92 : 0.55 });
              mLine.userData = { candIdx: cIdx, who };
              dynGroup.add(mLine);
              pickables.push(mLine);
              pts.slice(1).forEach((p) => {
                const sp = makeSprite(p, dotTex, dims === 3 ? 0.06 : 0.044, 0xa855f7);
                sp.userData = { candIdx: cIdx, who };
                dynGroup.add(sp);
                pickables.push(sp);
              });
            } else {
              const hasImg = Boolean(tr.img);
              const isHigh = Boolean(fCur.switched ?? fCur.system2);
              const op = fCur.is_replan
                ? (hasImg ? (isHigh ? 0.42 : 0.56) : (isHigh ? 0.22 : 0.34))
                : (hasImg ? 0.22 : 0.09);
              const colLine = hasImg ? 0x93c5fd : 0x64748b;
              const lObj = makeLine(pts, colLine, { opacity: op });
              lObj.userData = { candIdx: cIdx, who };
              dynGroup.add(lObj);
              pickables.push(lObj);
              const epDot = makeSprite(
                pts[pts.length - 1],
                dotTex,
                hasImg ? (dims === 3 ? 0.058 : 0.042) : (dims === 3 ? 0.036 : 0.025),
                hasImg ? 0x7dd3fc : 0x94a3b8
              );
              epDot.userData = { candIdx: cIdx, who };
              dynGroup.add(epDot);
              pickables.push(epDot);
            }
        });
      }
      // Real trajectory so far
      const rTrail = ep.frames.filter((fr) => fr.t <= fCur.t).map((fr) => normPt(fr.z_real_pca));
      if (rTrail.length >= 2) {
        dynGroup.add(makeLine(rTrail, realHex, { opacity: 0.98 }));
      }
      const zr = normPt(fCur.z_real_pca);
      const zi = normPt(fCur.z_imag_pca);

      // Drift segment connecting z_real(t) <-> z_imag(t)
      if (showDrift && fCur.beat_type === "contrast") {
        dynGroup.add(makeLine([zr, zi], 0xf43f5e, { opacity: 0.98 }));
        dynGroup.add(makeSprite(zi, crossTex, dims === 3 ? 0.12 : 0.085, 0xffffff));
      }
      // Current real dot (white halo + colored dot)
      dynGroup.add(makeSprite(zr, dotTex, dims === 3 ? 0.125 : 0.09, 0xffffff));
      dynGroup.add(makeSprite(zr, dotTex, dims === 3 ? 0.09 : 0.062, realHex));
    };

    drawEp(epA, frameA, 0x60a5fa, 0xf97316, crossTexA, "A");
    if (epB && frameB) {
      drawEp(epB, frameB, 0x34d399, 0xe879f9, crossTexB, "B");
    }

    // Shared goal marker
    const gPos = normPt(goalPt);
    dynGroup.add(makeSprite(gPos, starTex, dims === 3 ? 0.19 : 0.145, 0xffffff));

    renderOnce();
  }

  function setDims(d) {
    if (dims === d && camera) return;
    setupCamera(d);
    if (lastArgs) update(lastArgs);
  }

  function resetView() {
    setupCamera(dims);
    if (lastArgs) update(lastArgs);
  }

  function resize() {
    if (!camera) return;
    const w = Math.max(1, canvas.clientWidth || 420);
    const h = Math.max(1, canvas.clientHeight || 340);
    renderer.setSize(w, h, false);
    if (camera.isPerspectiveCamera) {
      camera.aspect = w / h;
    } else {
      const asp = w / h;
      const half = 1.25;
      camera.left = -half * asp;
      camera.right = half * asp;
      camera.top = half;
      camera.bottom = -half;
    }
    camera.updateProjectionMatrix();
    renderOnce();
  }

  function getAngles() {
    if (!camera || dims !== 3) return { yaw: -52, pitch: 24 };
    const p = camera.position.clone().sub(controls.target);
    const r = Math.max(p.length(), 1e-6);
    const pitch = (Math.asin(clamp(p.y / r, -1, 1)) * 180) / Math.PI;
    const yaw = (Math.atan2(p.x, p.z) * 180) / Math.PI;
    return { yaw: Math.round(yaw), pitch: Math.round(pitch) };
  }

  // Smooth orbit animation loop only when damping is active in 3D
  let rafId = null;
  function tick() {
    rafId = requestAnimationFrame(tick);
    if (controls && canvas.offsetParent !== null) {
      controls.update();
    }
  }
  tick();

  function setBgOpacity(op) {
    const val = clamp(Number(op), 0, 1);
    if (lastArgs) lastArgs.bgOpacity = val;
    bgGroup.children.forEach((child) => {
      if (child.material) {
        child.material.opacity = val;
        child.material.needsUpdate = true;
      }
      child.visible = val > 0;
    });
    renderOnce();
  }

  return { update, setDims, setBgOpacity, resetView, resize, getAngles, dispose: () => cancelAnimationFrame(rafId) };
}

/* ==================== 2D CANVAS HELPERS ==================== */
function drawGhostFrameCanvas(canvas, imgReal, imgImag, opts) {
  const ctx = canvas.getContext("2d");
  const W = 224;
  const H = 224;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  ctx.clearRect(0, 0, W, H);
  if (!imgReal || !imgReal.complete || !imgReal.naturalWidth) {
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, W, H);
    return;
  }
  ctx.drawImage(imgReal, 0, 0, W, H);

  if (opts.showGhost && opts.isContrast && imgImag && imgImag.complete && imgImag.naturalWidth) {
    const a = clamp(Number(opts.ghostAlpha) || 0.52, 0, 1);
    const mode = opts.ghostMode || "tint";
    const rData = ctx.getImageData(0, 0, W, H);
    const tmp = document.createElement("canvas");
    tmp.width = W; tmp.height = H;
    const tctx = tmp.getContext("2d");
    tctx.drawImage(imgImag, 0, 0, W, H);
    const gData = tctx.getImageData(0, 0, W, H);
    const rd = rData.data;
    const gd = gData.data;

    for (let i = 0; i < rd.length; i += 4) {
      const rr = rd[i] / 255, rg = rd[i + 1] / 255, rb = rd[i + 2] / 255;
      const gr = gd[i] / 255, gg = gd[i + 1] / 255, gb = gd[i + 2] / 255;
      if (mode === "blend") {
        rd[i] = Math.round(((1 - a) * rr + a * gr) * 255);
        rd[i + 1] = Math.round(((1 - a) * rg + a * gg) * 255);
        rd[i + 2] = Math.round(((1 - a) * rb + a * gb) * 255);
      } else {
        const diff = (Math.abs(gr - rr) + Math.abs(gg - rg) + Math.abs(gb - rb)) / 3;
        if (mode === "diff") {
          const heat = clamp(diff * 4.5, 0, 1);
          rd[i] = Math.round(clamp(rr * (1 - 0.55 * a) + heat * (0.2 + 0.9 * a), 0, 1) * 255);
          rd[i + 1] = Math.round(clamp(rg * (1 - 0.55 * a) + heat * 0.45 * (0.2 + 0.9 * a), 0, 1) * 255);
          rd[i + 2] = Math.round(clamp(rb * (1 - 0.55 * a), 0, 1) * 255);
        } else {
          // Vivid amber-orange ghost highlighting divergence
          const mask = clamp((diff - 0.04) / 0.18, 0, 1);
          const w = clamp(0.10 * a + a * mask, 0, 0.78);
          const tr = 0.45 * gr + 0.55 * (0.35 * gr + 0.65 * 1.0);
          const tg = 0.45 * gg + 0.55 * (0.35 * gg + 0.65 * 0.42);
          const tb = 0.45 * gb + 0.55 * (0.35 * gb + 0.65 * 0.05);
          rd[i] = Math.round(((1 - w) * rr + w * tr) * 255);
          rd[i + 1] = Math.round(((1 - w) * rg + w * tg) * 255);
          rd[i + 2] = Math.round(((1 - w) * rb + w * tb) * 255);
        }
      }
    }
    ctx.putImageData(rData, 0, 0);
  }

  // Goal thumbnail inset
  if (opts.showGoal && opts.imgGoal && opts.imgGoal.complete && opts.imgGoal.naturalWidth) {
    const s = 60;
    const x = W - s - 6;
    const y = 6;
    ctx.drawImage(opts.imgGoal, x, y, s, s);
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, s, s);
    ctx.fillStyle = "rgba(250,204,21,0.92)";
    ctx.fillRect(x + 2, y + 2, 30, 13);
    ctx.fillStyle = "#0b111c";
    ctx.font = "bold 9px Inter, sans-serif";
    ctx.fillText("META", x + 5, y + 11.5);
  }
}

function drawMatrixCanvas(canvas, vec, scale, mode = "rdbu", shape = [12, 16]) {
  const rows = Number(shape?.[0]) || 12;
  const cols = Number(shape?.[1]) || 16;
  const cw = Math.max(6, Math.round(192 / cols));
  const ch = Math.max(4, Math.round(72 / rows));
  if (canvas.width !== cols * cw || canvas.height !== rows * ch) {
    canvas.width = cols * cw;
    canvas.height = rows * ch;
  }
  const ctx = canvas.getContext("2d");
  if (!vec || vec.length < rows * cols) {
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const sc = Math.max(scale, 1e-4);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const v = vec[r * cols + c];
      const [cr, cg, cb] = mode === "inferno" ? infernoColor(v / sc) : rdbuColor(v / sc);
      ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
      ctx.fillRect(c * cw, r * ch, cw, ch);
    }
  }
}

function setupHiDPICanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(180, Math.round(rect.width || canvas.clientWidth || 360));
  const h = Math.max(100, Math.round(rect.height || canvas.clientHeight || 150));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0c1320";
  ctx.fillRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawLineChart(canvas, { series = [], bands = [], hline = null, curT = 0, xMax = 10, logY = false }) {
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  const pad = { l: 42, r: 12, t: 12, b: 22 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  let yMin = Infinity, yMax = -Infinity;
  series.forEach((s) => s.pts.forEach(([, y]) => {
    const val = logY ? Math.log10(Math.max(y, 1)) : y;
    if (Number.isFinite(val)) {
      yMin = Math.min(yMin, val);
      yMax = Math.max(yMax, val);
    }
  }));
  if (hline && Number.isFinite(hline.y)) {
    yMin = Math.min(yMin, hline.y);
    yMax = Math.max(yMax, hline.y);
  }
  if (!Number.isFinite(yMin)) { yMin = 0; yMax = 1; }
  if (!logY) yMin = Math.min(0, yMin);
  if (Math.abs(yMax - yMin) < 1e-4) yMax = yMin + 1;
  else yMax += (yMax - yMin) * 0.12;

  const sx = (x) => pad.l + (clamp(x, 0, Math.max(xMax, 1)) / Math.max(xMax, 1)) * pw;
  const sy = (y) => {
    const val = logY ? Math.log10(Math.max(y, 1)) : y;
    return pad.t + (1 - (val - yMin) / (yMax - yMin)) * ph;
  };

  // System 1 / System 2 background bands
  bands.forEach((b) => {
    ctx.fillStyle = b.sys2 ? "rgba(244,63,94,0.14)" : "rgba(96,165,250,0.08)";
    const x0 = sx(b.t0);
    const x1 = sx(b.t1);
    ctx.fillRect(x0, pad.t, Math.max(0, x1 - x0), ph);
  });

  // Grid
  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8b9bb4";
  ctx.font = "10px ui-monospace, monospace";
  for (let i = 0; i <= 3; i += 1) {
    const f = i / 3;
    const yv = yMin + f * (yMax - yMin);
    const py = pad.t + (1 - f) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    const lbl = logY ? `1e${yv.toFixed(1)}` : yv.toFixed(yv >= 10 ? 0 : 1);
    ctx.fillText(lbl, 4, py + 3);
  }
  ctx.fillText("0", pad.l - 2, h - 6);
  ctx.fillText(`t=${Math.round(xMax)}`, w - pad.r - 36, h - 6);

  // Horizontal threshold tau (right-aligned pill so it never overlaps t=0 curve)
  if (hline) {
    const py = sy(hline.y);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = hline.color || "#f43f5e";
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.restore();
    if (hline.label) {
      ctx.font = "bold 10px ui-monospace, monospace";
      const tw = ctx.measureText(hline.label).width;
      const lx = w - pad.r - tw - 6;
      const ly = Math.max(pad.t + 12, py - 5);
      ctx.fillStyle = "rgba(12,19,32,0.88)";
      ctx.fillRect(lx - 3, ly - 10, tw + 6, 13);
      ctx.fillStyle = hline.color || "#f43f5e";
      ctx.fillText(hline.label, lx, ly);
    }
  }

  // Series
  series.forEach((s) => {
    if (!s.pts.length) return;
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    if (s.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    s.pts.forEach(([x, y], idx) => {
      const px = sx(x);
      const py = sy(y);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  });

  // Playhead
  const pxCur = sx(curT);
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(pxCur, pad.t); ctx.lineTo(pxCur, pad.t + ph); ctx.stroke();
}

function drawGuardedChart(canvas, plansArr, guardMargin, curT) {
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  const pad = { l: 38, r: 12, t: 14, b: 22 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const n = Math.max(plansArr.length, 1);
  const slotW = pw / n;
  const barW = Math.min(20, Math.max(4, slotW * 0.58));

  const vals = plansArr.map((p) => Math.max(0, Number(p.delta_j || 0)));
  const margin = Math.max(0, Number(guardMargin || 0));
  const yMax = Math.max(margin * 1.45, ...vals, 0.8) * 1.12;

  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.fillStyle = "#8b9bb4";
  ctx.font = "10px ui-monospace, monospace";
  for (let i = 0; i <= 3; i += 1) {
    const f = i / 3;
    const yv = f * yMax;
    const py = pad.t + (1 - f) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.fillText(yv.toFixed(yv >= 10 ? 0 : 1), 4, py + 3);
  }

  // Guard margin threshold line delta
  if (margin > 0) {
    const py = pad.t + (1 - clamp(margin / yMax, 0, 1)) * ph;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.restore();
    const lbl = `δ=${margin.toFixed(2)}`;
    ctx.font = "bold 10px ui-monospace, monospace";
    const tw = ctx.measureText(lbl).width;
    const lx = w - pad.r - tw - 6;
    const ly = Math.max(pad.t + 11, py - 4);
    ctx.fillStyle = "rgba(12,19,32,0.88)";
    ctx.fillRect(lx - 3, ly - 10, tw + 6, 13);
    ctx.fillStyle = "#f43f5e";
    ctx.fillText(lbl, lx, ly);
  }

  plansArr.forEach((p, idx) => {
    const cx = pad.l + (idx + 0.5) * slotW;
    const isPast = p.t_start <= curT;
    const v = Math.max(0, Number(p.delta_j || 0));
    const bh = Math.max(v > 0 ? 2 : 1, (v / yMax) * ph);
    ctx.globalAlpha = isPast ? 1.0 : 0.25;
    ctx.fillStyle = p.switched ? "#f43f5e" : "#60a5fa";
    ctx.fillRect(cx - barW / 2, pad.t + ph - bh, barW, bh);
    ctx.globalAlpha = 1.0;
    if (n <= 18 || idx % 2 === 0) {
      ctx.fillStyle = "#8b9bb4";
      ctx.font = "10px ui-monospace, monospace";
      ctx.fillText(String(idx + 1), cx - 3, h - 6);
    }
  });
}

function drawHorizonChart(canvas, plansArr, curT) {
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  const pad = { l: 32, r: 12, t: 14, b: 22 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const n = Math.max(plansArr.length, 1);
  const slotW = pw / n;
  const barW = Math.min(18, Math.max(4, slotW * 0.34));

  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.fillStyle = "#8b9bb4";
  ctx.font = "10px ui-monospace, monospace";
  for (let v = 1; v <= 5; v += 2) {
    const py = pad.t + (1 - v / 5.5) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.fillText(String(v), 12, py + 3);
  }

  plansArr.forEach((p, idx) => {
    const cx = pad.l + (idx + 0.5) * slotW;
    const isPast = p.t_start <= curT;
    ctx.globalAlpha = isPast ? 1.0 : 0.25;
    const hStar = (p.t_star / 5.5) * ph;
    const hExec = (p.n_exec / 5.5) * ph;
    ctx.fillStyle = "#fbbf24";
    ctx.fillRect(cx - barW - 1, pad.t + ph - hStar, barW, hStar);
    ctx.fillStyle = (p.switched ?? p.system2) ? "#f43f5e" : "#60a5fa";
    ctx.fillRect(cx + 1, pad.t + ph - hExec, barW, hExec);
    ctx.globalAlpha = 1.0;
    if (n <= 18 || idx % 2 === 0) {
      ctx.fillStyle = "#8b9bb4";
      ctx.fillText(String(idx + 1), cx - 3, h - 6);
    }
  });
}

/* ==================== MAIN CONTROLLER ==================== */
export function createPlanningController() {
  const st = {
    initialized: false,
    catalog: null,
    task: "pusht",
    bench: "",
    epIdx: -1,
    plannerA: "",
    plannerB: "",
    compare: false,
    pca: null,
    epA: null,
    epB: null,
    timelineT: [0],
    pos: 0,
    playing: false,
    timer: null,
    fps: 2,
    loop: true,
    showGhost: true,
    ghostAlpha: 0.52,
    ghostMode: "tint",
    showFan: true,
    showGoal: true,
    showDrift: true,
    bgOpacity: 0.35,
    pcaDims: 2,
    selectedCand: null, // { who: "A"|"B", planId: str, candIdx: int }
    previewCandGhost: false,
    imgCache: new Map(),
    viewer: null,
    loadSeq: 0,
  };

  const staticBase = (typeof window !== "undefined" && window.PLANNING_STATIC_BASE)
    ? String(window.PLANNING_STATIC_BASE).replace(/\/+$/, "")
    : "";
  const isStatic = Boolean(staticBase);

  const catalogUrl = () => (isStatic ? `${staticBase}/index.json` : "/api/planning/catalog");
  const pcaUrl = (task) => (
    isStatic
      ? `${staticBase}/${encodeURIComponent(task)}/pca.json`
      : `/api/planning/pca?task=${encodeURIComponent(task)}`
  );
  const episodeUrl = (task, bench, epIdx, planner) => (
    isStatic
      ? `${staticBase}/${encodeURIComponent(task)}/episodes/${encodeURIComponent(bench)}_ep${epIdx}_${encodeURIComponent(planner)}.json`
      : `/api/planning/episode?task=${encodeURIComponent(task)}&bench=${encodeURIComponent(bench)}&ep=${epIdx}&planner=${encodeURIComponent(planner)}`
  );
  const frameUrl = (task, filename) => (
    isStatic
      ? `${staticBase}/${encodeURIComponent(task)}/frames/${encodeURIComponent(filename)}`
      : `/api/planning/frame/${encodeURIComponent(task)}/${encodeURIComponent(filename)}`
  );

  function getImg(task, filename) {
    if (!filename) return null;
    const key = `${task}/${filename}`;
    if (st.imgCache.has(key)) return st.imgCache.get(key);
    const img = new Image();
    img.src = frameUrl(task, filename);
    img.onload = () => renderFrame();
    st.imgCache.set(key, img);
    return img;
  }

  function frameAtT(epData, tVal) {
    if (!epData || !epData.frames?.length) return null;
    let chosen = epData.frames[0];
    for (const f of epData.frames) {
      if (f.t <= tVal) chosen = f;
      else break;
    }
    return chosen;
  }

  function taskObj() {
    return (st.catalog?.tasks || []).find((t) => t.id === st.task) || null;
  }

  function benchObj() {
    return (taskObj()?.benchmarks || []).find((b) => b.id === st.bench) || null;
  }

  function isV2Bundle() {
    if (st.catalog?.schema === "guarded_flow_v" || Number(st.catalog?.version || 1) >= 2) return true;
    if (st.epA?.schema === "guarded_flow_v" || Number(st.epA?.version || 1) >= 2) return true;
    if (st.pca?.schema === "guarded_flow_v" || Number(st.pca?.version || 1) >= 2) return true;
    return false;
  }

  function plannerShort(p) {
    if (p?.short) return p.short;
    const id = typeof p === "string" ? p : p?.id || "";
    const map = {
      guarded_flow_v: "G",
      flow_only: "F",
      intact_posthoc: "I",
      intact_guarded_a: "IA",
      cem: "C",
      adaptive: "P",
      intact: "I",
      pi_solo: "π",
    };
    return map[id] || id.slice(0, 2).toUpperCase();
  }

  function formatReason(reason) {
    const map = {
      mode_best: "Modo Flow óptimo",
      guarded_mode: "Modo guardado (< δ)",
      mode_overridden: "Modo superado",
      value: "Switch por Value (≥ δ)",
      direct: "Directo (sin búsqueda)",
      guarded_a: "INTACT Guarded A",
      intact_ref: "Referencia INTACT",
      cem_best: "Media CEM",
      fixed: "CEM fijo",
      candidate: "Candidato",
    };
    return map[reason] || reason || "—";
  }

  function populateSelectors() {
    const tasks = st.catalog?.tasks || [];
    const tSel = $("plan-task");
    tSel.innerHTML = "";
    tasks.forEach((t) => {
      const o = document.createElement("option");
      o.value = t.id;
      o.textContent = t.label;
      tSel.appendChild(o);
    });
    if (!tasks.some((t) => t.id === st.task) && tasks.length) st.task = tasks[0].id;
    tSel.value = st.task;

    const benches = taskObj()?.benchmarks || [];
    const bSel = $("plan-bench");
    bSel.innerHTML = "";
    benches.forEach((b) => {
      const o = document.createElement("option");
      o.value = b.id;
      o.textContent = b.label;
      bSel.appendChild(o);
    });
    if (!benches.some((b) => b.id === st.bench) && benches.length) st.bench = benches[0].id;
    bSel.value = st.bench;

    const planners = taskObj()?.planners || [];
    const eps = benchObj()?.episodes || [];
    const eSel = $("plan-ep");
    eSel.innerHTML = "";
    const badgePlanners = planners.length
      ? planners
      : ["guarded_flow_v", "flow_only", "intact_posthoc", "cem", "adaptive", "intact"].map((id) => ({ id }));
    eps.forEach((ep) => {
      const pm = ep.planners || {};
      const badges = badgePlanners
        .filter((p) => pm[p.id])
        .map((p) => `${plannerShort(p)}:${pm[p.id].success ? "✓" : "✗"}`)
        .join(" ");
      const o = document.createElement("option");
      o.value = String(ep.ep_idx);
      o.textContent = badges ? `${ep.label}  [${badges}]` : ep.label;
      eSel.appendChild(o);
    });

    if (!planners.some((p) => p.id === st.plannerA) && planners.length) {
      const prefA = planners.find((p) => p.id === "guarded_flow_v")
        || planners.find((p) => p.id === "adaptive")
        || planners[0];
      st.plannerA = prefA.id;
    }
    if ((!planners.some((p) => p.id === st.plannerB) || st.plannerB === st.plannerA) && planners.length) {
      const prefB = planners.find((p) => p.id === "cem" && p.id !== st.plannerA)
        || planners.find((p) => p.id === "flow_only" && p.id !== st.plannerA)
        || planners.find((p) => p.id !== st.plannerA)
        || planners[0];
      st.plannerB = prefB.id;
    }

    if (!eps.some((e) => e.ep_idx === st.epIdx) && eps.length) {
      const primary = st.plannerA;
      // Prefer an episode where the primary planner succeeds and contrasts with a baseline or uses Value switch
      const pref = eps.find((e) => {
        const pm = e.planners || {};
        const pOk = pm[primary]?.success;
        const hasSwitch = (pm[primary]?.switch_plans || 0) > 0;
        const anyFail = Object.entries(pm).some(([k, v]) => k !== primary && !v.success);
        return pOk && hasSwitch && anyFail;
      }) || eps.find((e) => {
        const pm = e.planners || {};
        return pm[primary]?.success && Object.entries(pm).some(([k, v]) => k !== primary && !v.success);
      }) || eps.find((e) => e.ep_idx === 2) || eps[0];
      st.epIdx = pref.ep_idx;
    }
    eSel.value = String(st.epIdx);

    for (const [id, key] of [["plan-a", "plannerA"], ["plan-b", "plannerB"]]) {
      const sel = $(id);
      sel.innerHTML = "";
      planners.forEach((p) => {
        const o = document.createElement("option");
        o.value = p.id;
        o.textContent = p.label;
        sel.appendChild(o);
      });
      sel.value = st[key];
    }
  }

  async function loadCurrentEpisodes() {
    if (!st.task || !st.bench) return;
    const seq = ++st.loadSeq;
    $("plan-status").textContent = "Cargando episodio…";
    try {
      const fetches = [
        fetch(pcaUrl(st.task)).then((r) => { if (!r.ok) throw new Error(`PCA ${r.status}`); return r.json(); }),
        fetch(episodeUrl(st.task, st.bench, st.epIdx, st.plannerA)).then((r) => { if (!r.ok) throw new Error(`Episodio A ${r.status}`); return r.json(); }),
      ];
      if (st.compare) {
        fetches.push(fetch(episodeUrl(st.task, st.bench, st.epIdx, st.plannerB)).then((r) => { if (!r.ok) throw new Error(`Episodio B ${r.status}`); return r.json(); }));
      }
      const res = await Promise.all(fetches);
      if (seq !== st.loadSeq) return;
      st.pca = res[0];
      st.epA = res[1];
      st.epB = st.compare ? res[2] : null;

      // Preload frame images for instant scrubbing
      getImg(st.task, st.epA.goal_img);
      [st.epA, st.epB].filter(Boolean).forEach((ep) => {
        ep.frames.forEach((f) => {
          getImg(st.task, f.img_real);
          if (f.beat_type === "contrast") getImg(st.task, f.img_imag);
        });
      });

      // Build unified timeline
      if (st.compare && st.epB) {
        const ts = new Set();
        st.epA.frames.forEach((f) => ts.add(f.t));
        st.epB.frames.forEach((f) => ts.add(f.t));
        st.timelineT = Array.from(ts).sort((a, b) => a - b);
      } else {
        st.timelineT = st.epA.frames.map((f) => f.t);
      }
      st.pos = 0;
      st.selectedCand = null;
      st.previewCandGhost = false;
      const sl = $("plan-scrubber");
      sl.max = String(Math.max(0, st.timelineT.length - 1));
      sl.value = "0";

      const ev = st.pca?.ev_ratio || [0, 0, 0];
      $("plan-pca-meta").textContent = `PC1 ${(ev[0] * 100).toFixed(0)}% · PC2 ${(ev[1] * 100).toFixed(0)}% · PC3 ${(ev[2] * 100).toFixed(0)}%`;
      $("plan-status").textContent = `${st.task} · ${st.bench} · ep ${st.epIdx}`;
      renderKPIs();
      renderFrame();
    } catch (err) {
      $("plan-status").textContent = `Error: ${err.message}`;
    }
  }

  function renderKPIs() {
    const strip = $("plan-kpis");
    strip.innerHTML = "";
    const makeCard = (label, value, sub, accent = "") => {
      const el = document.createElement("div");
      el.className = "kpi-card";
      if (accent) el.style.borderColor = accent;
      el.innerHTML = `<div class="kpi-label">${label}</div><div class="kpi-value">${value}</div><div class="kpi-sub">${sub}</div>`;
      return el;
    };
    if (!st.epA) return;
    const isV2 = isV2Bundle();
    const sa = st.epA.summary;
    const fA = st.compare
      ? frameAtT(st.epA, st.timelineT[st.pos] ?? 0)
      : st.epA.frames[Math.min(st.pos, st.epA.frames.length - 1)];
    if (st.compare && st.epB) {
      const sb = st.epB.summary;
      let ratio = "—";
      if (sb.wm_calls > 0 && sa.wm_calls > 0) {
        ratio = sa.wm_calls < sb.wm_calls
          ? `${(sb.wm_calls / sa.wm_calls).toFixed(1)}× menos A`
          : `${(sa.wm_calls / sb.wm_calls).toFixed(1)}× menos B`;
      } else if (sa.wm_calls === 0 && sb.wm_calls > 0) {
        ratio = "A usa 0 llamadas WM";
      } else if (sb.wm_calls === 0 && sa.wm_calls > 0) {
        ratio = "B usa 0 llamadas WM";
      }
      strip.appendChild(makeCard(`A: ${sa.label}`, sa.success ? "✓ META" : "✗ FAIL", `${sa.actions} acc · d=${sa.end_dist}${sa.dist_unit} · ${sa.plans} planes`, sa.success ? "rgba(52,211,153,0.45)" : "rgba(244,63,94,0.45)"));
      strip.appendChild(makeCard(`B: ${sb.label}`, sb.success ? "✓ META" : "✗ FAIL", `${sb.actions} acc · d=${sb.end_dist}${sb.dist_unit} · ${sb.plans} planes`, sb.success ? "rgba(52,211,153,0.45)" : "rgba(244,63,94,0.45)"));
      strip.appendChild(makeCard("Llamadas WM (A vs B)", `${sa.wm_calls.toLocaleString()} / ${sb.wm_calls.toLocaleString()}`, ratio));
      if (isV2) {
        strip.appendChild(
          makeCard(
            "Modo / Switch (A vs B)",
            `${sa.mode_plans ?? 0}m·${sa.switch_plans ?? 0}s / ${sb.mode_plans ?? 0}m·${sb.switch_plans ?? 0}s`,
            `tiempo ${sa.plan_sec}s / ${sb.plan_sec}s`,
          )
        );
      } else {
        strip.appendChild(makeCard("Sistema 2 (A / B)", `${sa.sys2_plans} / ${sb.sys2_plans}`, `τ=${fmtNum(sa.tau, 2)} (${sa.risk_label}) · tiempo ${sa.plan_sec}s / ${sb.plan_sec}s`));
      }
    } else {
      strip.appendChild(makeCard("Resultado", sa.success ? "✓ META" : "✗ FAIL", `${sa.actions}/${sa.budget} acc · d_fin=${sa.end_dist}${sa.dist_unit}`, sa.success ? "rgba(52,211,153,0.45)" : "rgba(244,63,94,0.45)"));
      strip.appendChild(makeCard("Llamadas WM", sa.wm_calls.toLocaleString(), `${sa.plans} planes · ${sa.plan_sec}s total`));
      if (isV2) {
        const isGuarded = sa.kind === "guarded" || Number(sa.guard_margin || 0) > 0;
        const thirdSub = isGuarded
          ? `δ=${fmtNum(sa.guard_margin, 2)} · H_eval=${sa.eval_horizon ?? 2} · K=${sa.num_samples ?? 16}`
          : `H=${sa.eval_horizon ?? 5} · modo ${Math.round((sa.mode_frac ?? 1) * 100)}%`;
        strip.appendChild(makeCard("Guarded Modo / Switch", `${sa.mode_plans ?? 0} / ${sa.switch_plans ?? 0}`, thirdSub));
        strip.appendChild(
          makeCard(
            "Brecha actual ||ẑ - z||",
            fmtNum(fA?.drift_l2, 2),
            `cos=${fmtNum(fA?.latent_cos, 3)} · ΔJ=${fmtNum(fA?.delta_j, 2)} · t*=${fA?.t_star ?? "—"}`,
          )
        );
      } else {
        strip.appendChild(makeCard("Sistema 1 / Sistema 2", `${sa.sys1_plans} / ${sa.sys2_plans}`, `τ = ${fmtNum(sa.tau, 2)} (${sa.risk_label})`));
        strip.appendChild(makeCard("Brecha actual ||ẑ - z||", fmtNum(fA?.drift_l2, 2), `cos=${fmtNum(fA?.latent_cos, 3)} · t*=${fA?.t_star ?? "—"} exec=${fA?.n_exec ?? "—"}`));
      }
    }
  }

  function badgeInfo(ep, f) {
    const pk = ep.summary.planner;
    const isV2 = isV2Bundle();
    const isHigh = isV2 ? Boolean(f.switched) : Boolean(f.system2);
    if (f.is_replan) {
      if (pk === "cem") return { text: `CEM 300×30 (H=${f.t_star})`, col: "#64748b" };
      if (pk === "intact" || pk === "intact_posthoc") return { text: `INTACT Direct (H=${f.t_star})`, col: "#8b5cf6" };
      if (pk === "intact_guarded_a") return { text: `INTACT Guarded A (H=${f.t_star})`, col: "#a855f7" };
      if (pk === "pi_solo" || pk === "flow_only") return { text: `Flow solo (K=1, 0 WM)`, col: "#0ea5e9" };
      if (isV2) {
        return f.switched
          ? { text: `VALUE SWITCH (ΔJ=${fmtNum(f.delta_j, 2)}, t*=${f.t_star})`, col: "#f43f5e" }
          : { text: `GUARDED MODO (K=${f.num_cands}, t*=${f.t_star})`, col: "#3b82f6" };
      }
      return f.system2
        ? { text: `SISTEMA 2 (K=${f.num_cands}, t*=${f.t_star})`, col: "#f43f5e" }
        : { text: `SISTEMA 1 (K=${f.num_cands}, t*=${f.t_star})`, col: "#3b82f6" };
    }
    return { text: st.showGhost ? `REAL vs FANTASMA (t=${f.t})` : `OPEN-LOOP (t=${f.t})`, col: isHigh ? "#f97316" : "#10b981" };
  }

  function renderFrame() {
    if (!st.epA || !st.pca) return;
    const tVal = st.timelineT[st.pos] ?? 0;
    const fA = st.compare ? frameAtT(st.epA, tVal) : st.epA.frames[Math.min(st.pos, st.epA.frames.length - 1)];
    const fB = st.compare && st.epB ? frameAtT(st.epB, tVal) : null;
    if (!fA) return;

    // Layout visibility for Single vs Compare
    const isV2 = isV2Bundle();
    const isGuardedA = st.epA.summary.kind === "guarded" || Number(st.epA.summary.guard_margin || 0) > 0;
    $("plan-panel-b").hidden = !st.compare;
    $("plan-vec-panel").hidden = st.compare;

    if (isV2) {
      $("plan-chart-1-sub").textContent = st.compare
        ? "Azul = Plan A · verde = Plan B · bandas = Modo/Switch de A"
        : "Azul = V(z_real) · naranja = V(ẑ_imag) · bandas = Modo/Switch";
      $("plan-chart-2-title").textContent = "Brecha latente ||ẑ - z_real||";
      $("plan-chart-2-sub").textContent = st.compare
        ? "Error real del World Model congelado (A vs B)"
        : "Divergencia entre predicción del WM congelado y observación real";
      $("plan-chart-3-title").textContent = st.compare
        ? "Llamadas WM acumuladas (A vs B, escala log)"
        : (isGuardedA ? "Regla Guarded por replan (ΔJ = J₀ − J_best vs δ)" : "Horizonte por replan (t* vs n_exec)");
      $("plan-chart-3-sub").textContent = st.compare
        ? "Azul = Plan A · verde = Plan B (menor = menos rollouts)"
        : (isGuardedA ? "Azul = Modo Flow guardado · rojo = Value Switch (ΔJ ≥ δ)" : "Amarillo = t* imaginado · azul = n_exec");
    } else {
      $("plan-chart-1-sub").textContent = "Bandas: azul = Sistema 1 · rojo = Sistema 2";
      $("plan-chart-2-title").textContent = st.compare ? "Brecha latente ||ẑ - z_real||" : "Riesgo predicho vs Brecha real";
      $("plan-chart-2-sub").textContent = "Cruzar umbral τ dispara re-anclaje Sistema 2";
      $("plan-chart-3-title").textContent = st.compare
        ? "Llamadas WM acumuladas (A vs B, escala log)"
        : "Horizonte adaptativo por replan (t* vs n_exec)";
      $("plan-chart-3-sub").textContent = st.compare
        ? "Azul = Plan A · verde = Plan B (menor = menos rollouts)"
        : "Amarillo = t* imaginado · azul = Sys1 · rojo = Sys2";
    }

    // Look up active clicked candidate if it belongs to the currently visible plan
    let activeCand = null;
    let activeCandWho = null;
    if (st.selectedCand) {
      const epSel = st.selectedCand.who === "B" ? st.epB : st.epA;
      const fSel = st.selectedCand.who === "B" ? fB : fA;
      if (epSel && fSel && fSel.plan_id === st.selectedCand.planId) {
        const plSel = (epSel.plans || {})[fSel.plan_id];
        const found = (plSel?.fan || []).find((c, i) => (c.idx !== undefined ? c.idx : i) === st.selectedCand.candIdx);
        if (found) {
          activeCand = found;
          activeCandWho = st.selectedCand.who;
        }
      }
      if (!activeCand) {
        st.selectedCand = null;
        st.previewCandGhost = false;
      }
    }

    // Draw Planner A canvas (optionally previewing clicked candidate's imagined ghost!)
    const imgGoal = getImg(st.task, st.epA.goal_img);
    const imgRA = getImg(st.task, fA.img_real);
    const candOverlayA = st.previewCandGhost && activeCand && activeCandWho === "A" && activeCand.img;
    const imgIA = candOverlayA ? getImg(st.task, activeCand.img) : getImg(st.task, fA.img_imag);
    drawGhostFrameCanvas($("plan-canvas-a"), imgRA, imgIA, {
      showGhost: candOverlayA ? true : st.showGhost,
      isContrast: candOverlayA ? true : fA.beat_type === "contrast",
      ghostAlpha: candOverlayA ? Math.max(st.ghostAlpha, 0.58) : st.ghostAlpha,
      ghostMode: st.ghostMode,
      showGoal: st.showGoal,
      imgGoal,
    });
    const bA = candOverlayA
      ? { text: `RAMA #${activeCand.idx} (${activeCand.winner ? "Ganador" : "Alternativa"})`, col: "#0891b2" }
      : badgeInfo(st.epA, fA);
    $("plan-badge-a").textContent = bA.text;
    $("plan-badge-a").style.background = bA.col;
    $("plan-panel-a").style.borderColor = bA.col;
    $("plan-title-a").textContent = `A: ${st.epA.summary.label}`;
    const fmtCalls = (n) => (n >= 10000 ? `${(n / 1000).toFixed(0)}k` : n.toLocaleString());
    $("plan-meta-a").textContent = `t=${fA.t} · d=${fA.dist}${st.epA.summary.dist_unit} · ${fmtCalls(fA.cum_wm_calls)} calls${fA.ok_now ? " · ✓" : ""}`;

    // Draw Planner B canvas when comparing
    if (st.compare && st.epB && fB) {
      const imgRB = getImg(st.task, fB.img_real);
      const candOverlayB = st.previewCandGhost && activeCand && activeCandWho === "B" && activeCand.img;
      const imgIB = candOverlayB ? getImg(st.task, activeCand.img) : getImg(st.task, fB.img_imag);
      drawGhostFrameCanvas($("plan-canvas-b"), imgRB, imgIB, {
        showGhost: candOverlayB ? true : st.showGhost,
        isContrast: candOverlayB ? true : fB.beat_type === "contrast",
        ghostAlpha: candOverlayB ? Math.max(st.ghostAlpha, 0.58) : st.ghostAlpha,
        ghostMode: st.ghostMode,
        showGoal: st.showGoal,
        imgGoal,
      });
      const bB = candOverlayB
        ? { text: `RAMA #${activeCand.idx} (${activeCand.winner ? "Ganador" : "Alternativa"})`, col: "#0891b2" }
        : badgeInfo(st.epB, fB);
      $("plan-badge-b").textContent = bB.text;
      $("plan-badge-b").style.background = bB.col;
      $("plan-panel-b").style.borderColor = bB.col;
      $("plan-title-b").textContent = `B: ${st.epB.summary.label}`;
      $("plan-meta-b").textContent = `t=${fB.t} · d=${fB.dist}${st.epB.summary.dist_unit} · ${fmtCalls(fB.cum_wm_calls)} calls${fB.ok_now ? " · ✓" : ""}`;
    }

    // Dynamic PCA legend (show only items actually rendered right now)
    const legendEl = $("plan-pca-legend");
    if (legendEl) {
      const hasContrastA = fA.beat_type === "contrast";
      const hasContrastB = Boolean(st.compare && fB && fB.beat_type === "contrast");
      const fanA = (st.epA?.plans?.[fA.plan_id]?.fan) || [];
      const fanB = (st.compare && fB && st.epB?.plans?.[fB.plan_id]?.fan) || [];
      const hasModeOverride = Boolean(
        st.showFan && (
          fanA.some((c) => c.is_mode && !c.winner) ||
          fanB.some((c) => c.is_mode && !c.winner)
        )
      );
      const items = [];
      items.push(["#60a5fa", st.compare ? "A real" : "Real"]);
      if ((st.showFan && fanA.length > 0) || hasContrastA) items.push(["#f97316", st.compare ? "A ganador (imag)" : "Ganador (imag)"]);
      if (hasModeOverride) items.push(["#a855f7", "Modo Flow #0"]);
      if (activeCand) items.push(["#22d3ee", activeCand.winner ? "Inspeccionada (★ ganador)" : "Inspeccionada (alt.)"]);
      if (st.compare && st.epB && fB) {
        items.push(["#34d399", "B real"]);
        if ((st.showFan && fanB.length > 0) || hasContrastB) items.push(["#e879f9", "B ganador (imag)"]);
      }
      if (st.showDrift && (hasContrastA || hasContrastB)) items.push(["#f43f5e", "Brecha"]);
      items.push(["#facc15", "Meta z_g"]);
      legendEl.innerHTML = items
        .map(([col, lbl]) => `<span><i class="swatch" style="background:${col}"></i>${lbl}</span>`)
        .join("");
    }

    // Fixed candidate inspector strip (buttons & thumbnail slot never shift)
    const curFanA = (st.epA?.plans?.[fA.plan_id]?.fan) || [];
    const thumb = $("plan-cand-thumb");
    const noImg = $("plan-cand-noimg");
    const prevBtn = $("btn-cand-prev");
    const nextBtn = $("btn-cand-next");
    const gBtn = $("btn-cand-ghost");
    const clearBtn = $("btn-cand-clear");

    if (activeCand) {
      const epSel = activeCandWho === "B" ? st.epB : st.epA;
      const fSel = activeCandWho === "B" ? fB : fA;
      const fanSel = (epSel?.plans?.[fSel?.plan_id]?.fan) || [];
      const posIdx = fanSel.findIndex((c, i) => (c.idx !== undefined ? c.idx : i) === activeCand.idx);
      const posTxt = fanSel.length ? `${posIdx + 1}/${fanSel.length}` : "";
      const tags = [];
      if (activeCand.winner) tags.push("★ Ganador");
      if (activeCand.is_mode) tags.push("◆ Modo Flow #0");
      if (!tags.length) tags.push("Alternativa");
      $("plan-cand-title").textContent = `${activeCandWho}: #${activeCand.idx} (${posTxt}) · ${tags.join(" · ")} · t*=${activeCand.t_stop ?? activeCand.pts.length - 1}`;
      $("plan-cand-title").style.color = "#22d3ee";
      const vTxt = activeCand.v_leaf != null ? ` · V=${fmtNum(activeCand.v_leaf, 2)}` : "";
      const extraTxt = isV2 && activeCand.delta_vs_mode != null
        ? ` · ΔJ=${Number(activeCand.delta_vs_mode) >= 0 ? "+" : ""}${fmtNum(activeCand.delta_vs_mode, 2)}`
        : (activeCand.r_leaf != null ? ` · r=${fmtNum(activeCand.r_leaf, 2)}` : "");
      $("plan-cand-metrics").textContent = `J=${fmtNum(activeCand.cost, 2)}${vTxt}${extraTxt} · ${formatReason(activeCand.reason)}`;
      if (activeCand.img) {
        thumb.hidden = false;
        noImg.hidden = true;
        thumb.src = frameUrl(st.task, activeCand.img);
      } else {
        thumb.hidden = true;
        noImg.hidden = false;
        noImg.textContent = "Sin img";
      }
      prevBtn.disabled = fanSel.length === 0;
      nextBtn.disabled = fanSel.length === 0;
      gBtn.disabled = false;
      gBtn.classList.toggle("active", Boolean(st.previewCandGhost));
      gBtn.textContent = st.previewCandGhost ? "Fantasma ON" : "Ver fantasma";
      clearBtn.disabled = false;
    } else {
      const nOpt = curFanA.length;
      $("plan-cand-title").textContent = nOpt > 0 ? `Opciones imaginadas (${nOpt})` : "Sin opciones imaginadas";
      $("plan-cand-title").style.color = "var(--muted)";
      $("plan-cand-metrics").textContent = nOpt > 0 ? "Usa ← → para recorrer o haz clic en una rama." : "Este paso no tiene abanico.";
      thumb.hidden = true;
      noImg.hidden = false;
      noImg.textContent = "Sin img";
      prevBtn.disabled = nOpt === 0;
      nextBtn.disabled = nOpt === 0;
      gBtn.disabled = true;
      gBtn.classList.remove("active");
      gBtn.textContent = "Ver fantasma";
      clearBtn.disabled = true;
    }

    // Latent vector heatmap + side-by-side mini thumbnails (Single mode)
    if (!st.compare) {
      const matShape = st.pca?.latent_shape || [12, 16];
      const zScale = Math.max(0.5, ...st.epA.frames.flatMap((fr) => fr.z_real_192.slice(0, 20).map(Math.abs))) * 1.4;
      const diffVec = fA.z_real_192.map((v, i) => Math.abs((fA.z_imag_192[i] || 0) - v));
      const dScale = Math.max(0.4, ...diffVec) * 1.05;
      drawMatrixCanvas($("plan-vec-real"), fA.z_real_192, zScale, "rdbu", matShape);
      drawMatrixCanvas($("plan-vec-imag"), fA.z_imag_192, zScale, "rdbu", matShape);
      drawMatrixCanvas($("plan-vec-diff"), diffVec, dScale, "inferno", matShape);
      $("plan-vec-imag-lbl").textContent = `ẑ_imag (cos=${fmtNum(fA.latent_cos, 3)})`;
      $("plan-vec-diff-lbl").textContent = `|ẑ - z| (L2=${fmtNum(fA.drift_l2, 2)})`;
      const vecSub = $("plan-vec-sub");
      if (vecSub) vecSub.textContent = `cos=${fmtNum(fA.latent_cos, 3)} · L2=${fmtNum(fA.drift_l2, 2)}`;

      const miniR = $("plan-mini-real");
      const miniI = $("plan-mini-imag");
      miniR.src = frameUrl(st.task, fA.img_real);
      if (st.previewCandGhost && activeCand && activeCandWho === "A" && activeCand.img) {
        miniI.src = frameUrl(st.task, activeCand.img);
        $("plan-mini-imag-lbl").textContent = `Rama #${activeCand.idx} (NN cos=${fmtNum(activeCand.imag_cos, 2)})`;
      } else {
        miniI.src = frameUrl(st.task, fA.img_imag);
        $("plan-mini-imag-lbl").textContent = `Imaginado (NN cos=${fmtNum(fA.imag_cos, 2)})`;
      }
    }

    // Update Three.js 2D / 3D PCA viewer
    if (!st.viewer) {
      st.viewer = createPlanningPCAViewer($("plan-pca-canvas"), {
        onSelectCandidate: (candIdx, who) => {
          stopPlay();
          const curT = st.timelineT[st.pos] ?? 0;
          const curFA = st.compare ? frameAtT(st.epA, curT) : st.epA?.frames[Math.min(st.pos, (st.epA?.frames?.length || 1) - 1)];
          const curFB = st.compare && st.epB ? frameAtT(st.epB, curT) : null;
          const fTarget = who === "B" ? curFB : curFA;
          if (!fTarget) return;
          st.selectedCand = { who, planId: fTarget.plan_id, candIdx };
          const epT = who === "B" ? st.epB : st.epA;
          const fanArr = (epT?.plans?.[fTarget.plan_id]?.fan) || [];
          const hit = fanArr.find((c, i) => (c.idx !== undefined ? c.idx : i) === candIdx);
          if (hit?.img) {
            getImg(st.task, hit.img);
            st.previewCandGhost = true;
          }
          renderFrame();
        },
      });
      st.viewer.setDims(st.pcaDims);
    }
    st.viewer.update({
      bgPts: st.pca.bg_3d || [],
      bgOpacity: st.bgOpacity,
      goalPt: st.epA.goal_pca,
      epA: st.epA,
      frameA: fA,
      epB: st.compare ? st.epB : null,
      frameB: st.compare ? fB : null,
      showFan: st.showFan,
      showDrift: st.showDrift,
      selectedCand: st.selectedCand,
    });

    // Update live synchronized charts only when expanded (avoids 0-size canvas draws & speeds scrubbing)
    const chartsDetails = $("plan-charts-details");
    if (!chartsDetails || chartsDetails.open) {
      const xMax = Math.max(st.timelineT[st.timelineT.length - 1] || 10, 20);
      const bands = [];
      for (let i = 0; i < st.epA.frames.length - 1; i += 1) {
        const f0 = st.epA.frames[i];
        const f1 = st.epA.frames[i + 1];
        if (f1.t > f0.t) bands.push({ t0: f0.t, t1: f1.t, sys2: isV2 ? Boolean(f0.switched) : Boolean(f0.system2) });
      }

      if (st.compare && st.epB && fB) {
        drawLineChart($("plan-chart-v"), {
          bands,
          curT: tVal,
          xMax,
          series: [
            { color: "#60a5fa", pts: st.epA.frames.map((f) => [f.t, f.v_real]) },
            { color: "#34d399", pts: st.epB.frames.map((f) => [f.t, f.v_real]) },
          ],
        });
        drawLineChart($("plan-chart-r"), {
          bands,
          curT: tVal,
          xMax,
          hline: (!isV2 && st.pca.tau) ? { y: st.pca.tau, color: "#f43f5e", label: `τ=${fmtNum(st.pca.tau, 2)}` } : null,
          series: [
            { color: "#60a5fa", pts: st.epA.frames.map((f) => [f.t, f.drift_l2]) },
            { color: "#34d399", pts: st.epB.frames.map((f) => [f.t, f.drift_l2]) },
          ],
        });
        drawLineChart($("plan-chart-h"), {
          curT: tVal,
          xMax,
          logY: true,
          series: [
            { color: "#60a5fa", pts: st.epA.frames.map((f) => [f.t, Math.max(1, f.cum_wm_calls)]) },
            { color: "#34d399", pts: st.epB.frames.map((f) => [f.t, Math.max(1, f.cum_wm_calls)]) },
          ],
        });
      } else {
        drawLineChart($("plan-chart-v"), {
          bands,
          curT: tVal,
          xMax,
          series: [
            { color: "#60a5fa", pts: st.epA.frames.map((f) => [f.t, f.v_real]) },
            { color: "#f97316", dashed: true, pts: st.epA.frames.map((f) => [f.t, f.v_imag]) },
          ],
        });
        if (isV2) {
          drawLineChart($("plan-chart-r"), {
            bands,
            curT: tVal,
            xMax,
            series: [
              { color: "#e2e8f0", width: 2.0, pts: st.epA.frames.map((f) => [f.t, f.drift_l2]) },
            ],
          });
          const plansArr = Object.values(st.epA.plans || {}).sort((a, b) => a.t_start - b.t_start);
          if (isGuardedA) {
            drawGuardedChart($("plan-chart-h"), plansArr, st.epA.summary.guard_margin ?? st.pca.guard_margin ?? 0.5, tVal);
          } else {
            drawHorizonChart($("plan-chart-h"), plansArr, tVal);
          }
        } else {
          drawLineChart($("plan-chart-r"), {
            bands,
            curT: tVal,
            xMax,
            hline: { y: st.pca.tau, color: "#f43f5e", label: `τ=${fmtNum(st.pca.tau, 2)} (Sys1→Sys2)` },
            series: [
              { color: "#f43f5e", pts: st.epA.frames.map((f) => [f.t, f.r_pred]) },
              { color: "#e2e8f0", dashed: true, width: 1.6, pts: st.epA.frames.map((f) => [f.t, f.drift_l2]) },
            ],
          });
          const plansArr = Object.values(st.epA.plans || {}).sort((a, b) => a.t_start - b.t_start);
          drawHorizonChart($("plan-chart-h"), plansArr, tVal);
        }
      }
    }

    // Update dock readout
    $("plan-scrubber").value = String(st.pos);
    $("plan-t-label").textContent = `t=${tVal} (${st.pos + 1}/${st.timelineT.length})`;
    renderKPIs();
  }

  function stopPlay() {
    st.playing = false;
    if (st.timer) {
      clearInterval(st.timer);
      st.timer = null;
    }
    $("btn-plan-play").textContent = "▶";
  }

  function startPlay() {
    if (!st.timelineT.length) return;
    stopPlay();
    st.playing = true;
    $("btn-plan-play").textContent = "❚❚";
    st.timer = setInterval(() => {
      if (st.pos + 1 < st.timelineT.length) {
        st.pos += 1;
        renderFrame();
      } else if (st.loop) {
        st.pos = 0;
        renderFrame();
      } else {
        stopPlay();
      }
    }, Math.round(1000 / st.fps));
  }

  async function exportGif() {
    const btn = $("btn-plan-gif-go");
    const status = $("plan-gif-status");
    btn.disabled = true;
    status.textContent = "Generando GIF en servidor…";
    const ang = st.viewer ? st.viewer.getAngles() : { yaw: -52, pitch: 24 };
    try {
      const resp = await fetch("/api/planning/export_gif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task: st.task,
          bench: st.bench,
          ep_idx: st.epIdx,
          planner_a: st.plannerA,
          compare: st.compare,
          planner_b: st.compare ? st.plannerB : null,
          show_ghost: st.showGhost,
          ghost_alpha: st.ghostAlpha,
          ghost_mode: st.ghostMode,
          pca_dims: Number($("gif-pca-dims").value || st.pcaDims),
          yaw: ang.yaw,
          pitch: ang.pitch,
          show_fan: st.showFan,
          show_latent_map: $("gif-show-map").checked,
          show_charts: $("gif-show-charts").checked,
          fps: Number($("gif-fps").value || 2),
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `${resp.status} ${resp.statusText}`);
      }
      const blob = await resp.blob();
      const cd = resp.headers.get("Content-Disposition") || "";
      const m = cd.match(/filename="([^"]+)"/);
      const fname = m ? m[1] : `${st.task}_${st.bench}_ep${st.epIdx}.gif`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = fname;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
      status.textContent = `Descargado: ${fname}`;
    } catch (err) {
      status.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  function bindEvents() {
    $("plan-task").addEventListener("change", (e) => {
      stopPlay();
      st.task = e.target.value;
      st.bench = "";
      st.epIdx = -1;
      populateSelectors();
      loadCurrentEpisodes();
    });
    $("plan-bench").addEventListener("change", (e) => {
      stopPlay();
      st.bench = e.target.value;
      st.epIdx = -1;
      populateSelectors();
      loadCurrentEpisodes();
    });
    $("plan-ep").addEventListener("change", (e) => {
      stopPlay();
      st.epIdx = Number(e.target.value);
      loadCurrentEpisodes();
    });
    $("plan-a").addEventListener("change", (e) => {
      stopPlay();
      st.plannerA = e.target.value;
      loadCurrentEpisodes();
    });
    $("plan-b").addEventListener("change", (e) => {
      stopPlay();
      st.plannerB = e.target.value;
      if (st.compare) loadCurrentEpisodes();
    });
    $("plan-compare").addEventListener("change", (e) => {
      stopPlay();
      st.compare = e.target.checked;
      $("plan-b-wrap").hidden = !st.compare;
      loadCurrentEpisodes();
    });
    $("plan-ghost").addEventListener("change", (e) => {
      st.showGhost = e.target.checked;
      renderFrame();
    });
    $("plan-ghost-mode").addEventListener("change", (e) => {
      st.ghostMode = e.target.value;
      renderFrame();
    });
    $("plan-ghost-alpha").addEventListener("input", (e) => {
      st.ghostAlpha = Number(e.target.value);
      renderFrame();
    });
    $("plan-fan").addEventListener("change", (e) => {
      st.showFan = e.target.checked;
      renderFrame();
    });
    $("plan-goal").addEventListener("change", (e) => {
      st.showGoal = e.target.checked;
      renderFrame();
    });
    $("plan-drift").addEventListener("change", (e) => {
      st.showDrift = e.target.checked;
      renderFrame();
    });
    const pcaOpInput = $("plan-pca-opacity");
    const pcaOpVal = $("plan-pca-opacity-val");
    const syncPcaOpacityUI = () => {
      const pct = Math.round(clamp(st.bgOpacity, 0, 1) * 100);
      if (pcaOpInput) pcaOpInput.value = String(pct);
      if (pcaOpVal) pcaOpVal.textContent = `${pct}%`;
    };
    const onPcaOpacityInput = (e) => {
      st.bgOpacity = clamp(Number(e.target.value) / 100, 0, 1);
      syncPcaOpacityUI();
      if (st.viewer) st.viewer.setBgOpacity(st.bgOpacity);
    };
    if (pcaOpInput) {
      syncPcaOpacityUI();
      pcaOpInput.addEventListener("input", onPcaOpacityInput);
      pcaOpInput.addEventListener("change", onPcaOpacityInput);
    }
    document.querySelectorAll(".plan-dim-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const d = Number(btn.dataset.pdims);
        st.pcaDims = d;
        document.querySelectorAll(".plan-dim-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("gif-pca-dims").value = String(d);
        if (st.viewer) st.viewer.setDims(d);
      });
    });
    $("btn-plan-reset-cam").addEventListener("click", () => {
      if (st.viewer) st.viewer.resetView();
    });
    $("btn-plan-play").addEventListener("click", () => (st.playing ? stopPlay() : startPlay()));
    $("btn-plan-prev").addEventListener("click", () => {
      stopPlay();
      st.pos = Math.max(0, st.pos - 1);
      renderFrame();
    });
    $("btn-plan-next").addEventListener("click", () => {
      stopPlay();
      st.pos = Math.min(Math.max(0, st.timelineT.length - 1), st.pos + 1);
      renderFrame();
    });
    $("plan-scrubber").addEventListener("input", (e) => {
      stopPlay();
      st.pos = Number(e.target.value);
      renderFrame();
    });
    $("plan-speed").addEventListener("change", (e) => {
      st.fps = Number(e.target.value);
      if (st.playing) startPlay();
    });
    $("plan-loop").addEventListener("change", (e) => {
      st.loop = e.target.checked;
    });
    const chartsDetailsEl = $("plan-charts-details");
    if (chartsDetailsEl) {
      chartsDetailsEl.addEventListener("toggle", () => {
        if (chartsDetailsEl.open) requestAnimationFrame(() => renderFrame());
      });
    }

    // GIF popover
    const gifPop = $("plan-gif-popover");
    const gifBtn = $("btn-plan-gif");
    gifBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      $("gif-pca-dims").value = String(st.pcaDims);
      gifPop.hidden = !gifPop.hidden;
    });
    document.addEventListener("click", (e) => {
      if (!gifPop.hidden && !gifPop.contains(e.target) && e.target !== gifBtn) {
        gifPop.hidden = true;
      }
    });
    $("btn-plan-gif-go").addEventListener("click", exportGif);

    const stepCand = (dir) => {
      stopPlay();
      if (!st.selectedCand) {
        const curT = st.timelineT[st.pos] ?? 0;
        const curFA = st.compare ? frameAtT(st.epA, curT) : st.epA?.frames[Math.min(st.pos, (st.epA?.frames?.length || 1) - 1)];
        const fanArr = (curFA && st.epA?.plans?.[curFA.plan_id]?.fan) || [];
        if (!fanArr.length) return;
        const startPos = dir < 0 ? fanArr.length - 1 : 0;
        const startObj = fanArr[startPos];
        const startIdx = startObj.idx !== undefined ? startObj.idx : startPos;
        st.selectedCand = { who: "A", planId: curFA.plan_id, candIdx: startIdx };
        if (startObj?.img) {
          getImg(st.task, startObj.img);
          st.previewCandGhost = true;
        }
        renderFrame();
        return;
      }
      const epSel = st.selectedCand.who === "B" ? st.epB : st.epA;
      const fanArr = (epSel?.plans?.[st.selectedCand.planId]?.fan) || [];
      if (!fanArr.length) return;
      const ids = fanArr.map((c, i) => (c.idx !== undefined ? c.idx : i));
      const curPos = Math.max(0, ids.indexOf(st.selectedCand.candIdx));
      const nextPos = (curPos + dir + ids.length) % ids.length;
      st.selectedCand.candIdx = ids[nextPos];
      const nextObj = fanArr[nextPos];
      if (nextObj?.img) getImg(st.task, nextObj.img);
      renderFrame();
    };
    $("btn-cand-prev").addEventListener("click", () => stepCand(-1));
    $("btn-cand-next").addEventListener("click", () => stepCand(1));
    $("btn-cand-ghost").addEventListener("click", () => {
      st.previewCandGhost = !st.previewCandGhost;
      renderFrame();
    });
    $("btn-cand-clear").addEventListener("click", () => {
      st.selectedCand = null;
      st.previewCandGhost = false;
      renderFrame();
    });
  }

  async function init() {
    if (st.initialized) return;
    st.initialized = true;
    bindEvents();
    if (isStatic) {
      const gifAnchor = $("btn-plan-gif")?.closest(".popover-anchor");
      if (gifAnchor) gifAnchor.hidden = true;
    }
    try {
      const resp = await fetch(catalogUrl());
      if (!resp.ok) throw new Error("Sin bundle de planificación disponible");
      st.catalog = await resp.json();
      $("plan-empty").hidden = true;
      $("plan-workspace").hidden = false;
      populateSelectors();
      await loadCurrentEpisodes();
    } catch (err) {
      $("plan-empty").hidden = false;
      $("plan-workspace").hidden = true;
      $("plan-empty-msg").textContent = err.message;
    }
  }

  return {
    async activate() {
      await init();
      const pcaOpInput = $("plan-pca-opacity");
      const pcaOpVal = $("plan-pca-opacity-val");
      const pct = Math.round(clamp(st.bgOpacity, 0, 1) * 100);
      if (pcaOpInput) pcaOpInput.value = String(pct);
      if (pcaOpVal) pcaOpVal.textContent = `${pct}%`;
      requestAnimationFrame(() => {
        if (st.viewer) st.viewer.resize();
        renderFrame();
      });
    },
    resize() {
      if (st.viewer) st.viewer.resize();
      renderFrame();
    },
    handleKey(e) {
      if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return false;
      if (e.key === "Escape" && st.selectedCand) {
        st.selectedCand = null;
        st.previewCandGhost = false;
        renderFrame();
        return true;
      }
      if (e.key === " ") {
        e.preventDefault();
        st.playing ? stopPlay() : startPlay();
        return true;
      }
      if (e.key === "ArrowRight") {
        stopPlay();
        st.pos = Math.min(Math.max(0, st.timelineT.length - 1), st.pos + 1);
        renderFrame();
        return true;
      }
      if (e.key === "ArrowLeft") {
        stopPlay();
        st.pos = Math.max(0, st.pos - 1);
        renderFrame();
        return true;
      }
      return false;
    },
    stop: stopPlay,
  };
}
