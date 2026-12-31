/**
 * Shared Three.js 2D / 3D Latent Space Viewer for Planner and Explorer workspaces.
 * Adapts cleanly to Dark Observatory & Paper Light themes, locks bounds to task cloud
 * (p1..p99), renders score-weighted candidate fans, and supports click raycasting.
 */
import * as THREE from "../vendor/three.module.js";
import { OrbitControls } from "../vendor/OrbitControls.js";
import { getPalette } from "../core/colors.js";

function makeCircleTex() {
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

function makeRingTex() {
  const c = document.createElement("canvas");
  c.width = c.height = 96;
  const g = c.getContext("2d");
  g.strokeStyle = "#ffffff";
  g.lineWidth = 10;
  g.beginPath();
  g.arc(48, 48, 34, 0, Math.PI * 2);
  g.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeStarTex(fill = "#eab308") {
  const c = document.createElement("canvas");
  c.width = c.height = 96;
  const g = c.getContext("2d");
  g.translate(48, 48);
  g.beginPath();
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? 40 : 17;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    if (i === 0) g.moveTo(Math.cos(a) * r, Math.sin(a) * r);
    else g.lineTo(Math.cos(a) * r, Math.sin(a) * r);
  }
  g.closePath();
  g.fillStyle = fill;
  g.fill();
  g.lineWidth = 4;
  g.strokeStyle = "#0f172a";
  g.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function percentile(arr, p) {
  if (!arr.length) return 0;
  const s = Float32Array.from(arr).sort();
  const idx = Math.max(0, Math.min(s.length - 1, Math.floor((p / 100) * (s.length - 1))));
  return s[idx];
}

function makeTubeOrLine(pts, colorHex, radius = 0.015, opacity = 1.0) {
  if (pts.length < 2) return null;
  if (radius > 0.004 && pts.length >= 2) {
    const curve = new THREE.CatmullRomCurve3(pts);
    const geom = new THREE.TubeGeometry(curve, Math.max(8, pts.length * 4), radius, 7, false);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorHex),
      transparent: opacity < 1,
      opacity,
    });
    return new THREE.Mesh(geom, mat);
  }
  const geom = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({
    color: new THREE.Color(colorHex),
    transparent: opacity < 1,
    opacity,
  });
  return new THREE.Line(geom, mat);
}

export class PlannerLatentViewer {
  constructor(canvas, { onSelectCandidate }) {
    this.canvas = canvas;
    this.onSelectCandidate = onSelectCandidate;
    this.dims = 2;
    this.bgOpacity = 0.35;
    this.bounds = { cx: 0, cy: 0, cz: 0, scale: 1 };
    this.dotTex = makeCircleTex();
    this.ringTex = makeRingTex();
    this.starTex = makeStarTex();
    this._bgBuiltDims = null;
    this._bgBuiltRaw = null;
    this.raycaster = new THREE.Raycaster();
    this.raycaster.params.Line.threshold = 0.06;
    this.clickableMeshes = [];

    this.scene = new THREE.Scene();
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 100);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    this.bgGroup = new THREE.Group();
    this.dynGroup = new THREE.Group();
    this.scene.add(this.bgGroup);
    this.scene.add(this.dynGroup);

    this.applyTheme();
    this.resetCamera();
    this._bindEvents();
    this._loop();
  }

  applyTheme() {
    const pal = getPalette();
    this.renderer.setClearColor(new THREE.Color(pal.bg), 1);
    if (this._bgMat) {
      this._bgMat.color = new THREE.Color(pal.light ? "#64748b" : "#94a3b8");
      this._bgMat.needsUpdate = true;
    }
  }

  setDims(dims) {
    this.dims = dims === 3 ? 3 : 2;
    this.controls.enableRotate = this.dims === 3;
    this.resetCamera();
  }

  setBgOpacity(opacity) {
    this.bgOpacity = Math.max(0, Math.min(1, Number(opacity)));
    if (this._bgMat) {
      this._bgMat.opacity = this.bgOpacity;
      this._bgMat.visible = this.bgOpacity > 0.005;
      this._bgMat.needsUpdate = true;
    }
  }

  resetCamera() {
    this.controls.target.set(0, 0, 0);
    if (this.dims === 2) {
      this.camera.position.set(0, 0, 3.05);
      this.camera.up.set(0, 1, 0);
      this.controls.enableRotate = false;
    } else {
      this.camera.position.set(2.1, 1.75, 2.35);
      this.camera.up.set(0, 1, 0);
      this.controls.enableRotate = true;
    }
    this.controls.update();
  }

  _clearGroup(grp) {
    while (grp.children.length) {
      const obj = grp.children.pop();
      obj.geometry?.dispose?.();
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose?.());
      else obj.material?.dispose?.();
    }
  }

  setBackgroundCloud(flatFloat32) {
    this._clearGroup(this.bgGroup);
    this._bgMat = null;
    this._rawBg = flatFloat32;
    this._bgBuiltRaw = flatFloat32;
    this._bgBuiltDims = this.dims;
    const n = Math.floor((flatFloat32?.length || 0) / 3);
    if (!n) return;

    const xs = new Float32Array(n);
    const ys = new Float32Array(n);
    const zs = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = flatFloat32[i * 3];
      ys[i] = flatFloat32[i * 3 + 1];
      zs[i] = flatFloat32[i * 3 + 2];
    }
    const x1 = percentile(xs, 1), x99 = percentile(xs, 99);
    const y1 = percentile(ys, 1), y99 = percentile(ys, 99);
    const z1 = percentile(zs, 1), z99 = percentile(zs, 99);
    const cx = (x1 + x99) / 2;
    const cy = (y1 + y99) / 2;
    const cz = (z1 + z99) / 2;
    const span = Math.max(x99 - x1, y99 - y1, z99 - z1, 1e-4);
    this.bounds = { cx, cy, cz, scale: 2.0 / span };

    const pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      pos[i * 3] = (xs[i] - cx) * this.bounds.scale;
      pos[i * 3 + 1] = (ys[i] - cy) * this.bounds.scale;
      pos[i * 3 + 2] = this.dims === 3 ? (zs[i] - cz) * this.bounds.scale : -0.02;
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const pal = getPalette();
    this._bgMat = new THREE.PointsMaterial({
      color: new THREE.Color(pal.light ? "#64748b" : "#94a3b8"),
      size: 0.045,
      map: this.dotTex,
      transparent: true,
      opacity: this.bgOpacity,
      depthWrite: false,
    });
    this._bgMat.visible = this.bgOpacity > 0.005;
    this.bgGroup.add(new THREE.Points(geom, this._bgMat));
  }

  _normPt(p, zLift = 0) {
    const { cx, cy, cz, scale } = this.bounds;
    const x = ((Number(p?.[0]) || 0) - cx) * scale;
    const y = ((Number(p?.[1]) || 0) - cy) * scale;
    const z = this.dims === 3 ? ((Number(p?.[2]) || 0) - cz) * scale : zLift;
    return new THREE.Vector3(x, y, z);
  }

  updateFrame(epA, frameIdx, opts = {}, epB = null) {
    if (
      this._rawBg &&
      (this._bgBuiltDims !== this.dims || this._bgBuiltRaw !== this._rawBg)
    ) {
      this.setBackgroundCloud(this._rawBg);
    }
    this._clearGroup(this.dynGroup);
    this.clickableMeshes = [];
    if (!epA || !epA.frames?.length) return;

    const pal = getPalette();
    const framesA = epA.frames;
    const idx = Math.max(0, Math.min(frameIdx, framesA.length - 1));
    const curA = framesA[idx];

    // Locate active (or most recent) replan fan frame once per update.
    let replanFrame = curA.cands?.length ? curA : null;
    if (!replanFrame) {
      for (let i = idx; i >= 0; i--) {
        if (framesA[i].cands?.length) {
          replanFrame = framesA[i];
          break;
        }
      }
    }

    // 1) Real trajectory trail A (solid cyan)
    const realPtsA = [];
    for (let i = 0; i <= idx; i++) {
      if (framesA[i].z_3d) realPtsA.push(this._normPt(framesA[i].z_3d, 0.01));
    }
    if (realPtsA.length >= 2) {
      const m = makeTubeOrLine(realPtsA, pal.real, 0.011, 0.95);
      if (m) this.dynGroup.add(m);
    }

    // 1b) Actual Future Reality (dotted cyan trail of what really happens next)
    if (opts.showFuture !== false) {
      const chosenCand =
        (replanFrame?.cands || []).find((c) => c.chosen) || null;
      const chosenPtsLen = (chosenCand?.pts_3d || []).length;
      const futureLen = Math.max(5, chosenPtsLen);
      const end = Math.min(idx + futureLen, framesA.length - 1);
      const futurePts = [];
      for (let i = idx; i <= end; i++) {
        if (framesA[i].z_3d) futurePts.push(this._normPt(framesA[i].z_3d, 0.012));
      }
      if (futurePts.length >= 2) {
        const futureGeom = new THREE.BufferGeometry().setFromPoints(futurePts);
        const futureMat = new THREE.LineDashedMaterial({
          color: new THREE.Color(pal.real),
          dashSize: 0.035,
          gapSize: 0.03,
          transparent: true,
          opacity: 0.72,
        });
        const futureLine = new THREE.Line(futureGeom, futureMat);
        futureLine.computeLineDistances();
        this.dynGroup.add(futureLine);
      }
    }

    // Current real dot A
    if (curA.z_3d) {
      const sp = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: this.dotTex, color: new THREE.Color(pal.real) })
      );
      sp.position.copy(this._normPt(curA.z_3d, 0.05));
      sp.scale.set(0.085, 0.085, 1);
      this.dynGroup.add(sp);
    }

    // 2) Drift gap line between z_real and z_imag
    if (opts.showDrift && curA.z_3d && curA.z_imag_3d) {
      const pR = this._normPt(curA.z_3d, 0.03);
      const pI = this._normPt(curA.z_imag_3d, 0.03);
      const gapGeom = new THREE.BufferGeometry().setFromPoints([pR, pI]);
      const gapMat = new THREE.LineDashedMaterial({
        color: new THREE.Color(pal.alert),
        dashSize: 0.04,
        gapSize: 0.03,
      });
      const line = new THREE.Line(gapGeom, gapMat);
      line.computeLineDistances();
      this.dynGroup.add(line);

      const spI = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: this.dotTex, color: new THREE.Color(pal.imag) })
      );
      spI.position.copy(pI);
      spI.scale.set(0.068, 0.068, 1);
      this.dynGroup.add(spI);
    }

    // 3) Candidate fan at current replan (or most recent replan)
    if (opts.showFan && replanFrame?.cands?.length) {
      const cands = replanFrame.cands;
      const anchorPt = replanFrame.z_3d ? this._normPt(replanFrame.z_3d, 0.015) : null;
      const scores = cands.map((c) => Number(c.score ?? c.value ?? 0));
      const sMin = Math.min(...scores);
      const sMax = Math.max(...scores);
      const sSpan = Math.max(sMax - sMin, 1e-6);

      cands.forEach((cand, ci) => {
        const rawPts = cand.pts_3d || [];
        if (!rawPts.length) return;
        const pts = anchorPt ? [anchorPt] : [];
        for (const p of rawPts) pts.push(this._normPt(p, 0.02));
        if (pts.length < 2) return;

        const isSelected = opts.selectedCand === ci;
        const isChosen = Boolean(cand.chosen || cand.winner);
        const isMode0 = Boolean(cand.is_mode0) && opts.showMode0;
        const rankFrac = (scores[ci] - sMin) / sSpan;

        let col = pal.light ? "#94a3b8" : "#64748b";
        let rad = 0.004;
        let op = 0.22 + 0.35 * rankFrac;

        if (isMode0 && !isChosen) {
          col = pal.mode0;
          rad = 0.011;
          op = 0.88;
        }
        if (isChosen) {
          col = pal.imag;
          rad = 0.014;
          op = 0.96;
        }
        if (isSelected) {
          col = pal.ok;
          rad = 0.017;
          op = 1.0;
        }

        const mesh = makeTubeOrLine(pts, col, rad, op);
        if (mesh) {
          mesh.userData.candIdx = ci;
          this.dynGroup.add(mesh);
          this.clickableMeshes.push(mesh);
        }

        // Terminal endpoint dot (clickable target)
        const endDot = new THREE.Sprite(
          new THREE.SpriteMaterial({
            map: this.dotTex,
            color: new THREE.Color(col),
            transparent: true,
            opacity: isChosen || isSelected ? 1.0 : 0.55,
          })
        );
        endDot.position.copy(pts[pts.length - 1]);
        endDot.scale.set(isSelected ? 0.075 : isChosen ? 0.064 : 0.04, isSelected ? 0.075 : isChosen ? 0.064 : 0.04, 1);
        endDot.userData.candIdx = ci;
        this.dynGroup.add(endDot);
        this.clickableMeshes.push(endDot);

        // Highlight the candidate terminal closest to the goal (if not the chosen one)
        const closestIdx =
          opts.closestToGoalCand !== null && opts.closestToGoalCand !== undefined
            ? Number(opts.closestToGoalCand)
            : null;
        if (closestIdx === ci && !isChosen) {
          const ring = new THREE.Sprite(
            new THREE.SpriteMaterial({
              map: this.ringTex,
              color: new THREE.Color(pal.real),
              transparent: true,
              opacity: 1,
              depthTest: false,
            })
          );
          ring.position.copy(pts[pts.length - 1]);
          ring.scale.set(0.13, 0.13, 1);
          ring.renderOrder = 20;
          ring.userData.candIdx = ci;
          this.dynGroup.add(ring);
          this.clickableMeshes.push(ring);
        }
      });
    }

    // 4) Compare Planner B real trajectory (distinct rose categorical color)
    if (epB && epB.frames?.length) {
      const idxB = Math.max(0, Math.min(frameIdx, epB.frames.length - 1));
      const ptsB = [];
      for (let i = 0; i <= idxB; i++) {
        if (epB.frames[i].z_3d) ptsB.push(this._normPt(epB.frames[i].z_3d, 0.018));
      }
      if (ptsB.length >= 2) {
        const mB = makeTubeOrLine(ptsB, pal.runs[1], 0.011, 0.9);
        if (mB) this.dynGroup.add(mB);
      }
      const curB = epB.frames[idxB];
      if (curB?.z_3d) {
        const spB = new THREE.Sprite(
          new THREE.SpriteMaterial({ map: this.dotTex, color: new THREE.Color(pal.runs[1]) })
        );
        spB.position.copy(this._normPt(curB.z_3d, 0.055));
        spB.scale.set(0.08, 0.08, 1);
        this.dynGroup.add(spB);
      }
    }

    // 5) Goal star marker
    const gPt = curA.goal_3d || epA.goal_3d;
    if (opts.showGoal && gPt) {
      const star = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.starTex }));
      star.position.copy(this._normPt(gPt, 0.07));
      star.scale.set(0.14, 0.14, 1);
      this.dynGroup.add(star);
    }
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    const w = Math.max(200, Math.round(r.width || this.canvas.clientWidth || 400));
    const h = Math.max(200, Math.round(r.height || this.canvas.clientHeight || 340));
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _bindEvents() {
    this.canvas.addEventListener("click", (ev) => {
      if (!this.clickableMeshes.length || typeof this.onSelectCandidate !== "function") return;
      const r = this.canvas.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((ev.clientX - r.left) / Math.max(r.width, 1)) * 2 - 1,
        -((ev.clientY - r.top) / Math.max(r.height, 1)) * 2 + 1
      );
      this.raycaster.setFromCamera(ndc, this.camera);
      const hits = this.raycaster.intersectObjects(this.clickableMeshes, false);
      if (hits.length) {
        const ci = hits[0].object.userData.candIdx;
        if (typeof ci === "number") this.onSelectCandidate(ci);
      }
    });
    window.addEventListener("resize", () => this.resize());
  }

  _loop() {
    this._raf = requestAnimationFrame(() => this._loop());
    const r = this.canvas.getBoundingClientRect();
    if (r.width > 10 && r.height > 10) {
      if (
        Math.abs(this.renderer.domElement.width - Math.round(r.width * this.renderer.getPixelRatio())) > 4 ||
        Math.abs(this.renderer.domElement.height - Math.round(r.height * this.renderer.getPixelRatio())) > 4
      ) {
        this.resize();
      }
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    }
  }
}
