import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

function parseFlatCoords(coords, rows, dims) {
  const points = [];
  const source = Array.isArray(coords) ? coords : [];
  if (source.length && Array.isArray(source[0])) {
    for (let index = 0; index < rows.length; index++) {
      const entry = source[index] || [];
      points.push([
        Number(entry[0]) || 0,
        Number(entry[1]) || 0,
        dims === 3 ? Number(entry[2]) || 0 : 0,
      ]);
    }
    return points;
  }
  for (let index = 0; index < rows.length; index++) {
    const base = index * dims;
    points.push([
      Number(source[base]) || 0,
      Number(source[base + 1]) || 0,
      dims === 3 ? Number(source[base + 2]) || 0 : 0,
    ]);
  }
  return points;
}

export function createViewer(
  canvas,
  { onPointClick, onLassoSelect, onHover, onCameraChange } = {}
) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const groups = {
    trajectories: new THREE.Group(),
    points: new THREE.Group(),
    path: new THREE.Group(),
    selection: new THREE.Group(),
    current: new THREE.Group(),
    vectors: new THREE.Group(),
  };
  Object.values(groups).forEach((group) => scene.add(group));

  const state = {
    rows: [],
    dims: 2,
    rawPoints: [],
    worldPoints: [],
    rawTrajectories: [],
    indexByRow: new Map(),
    bounds: { cx: 0, cy: 0, cz: 0, span: 1 },
    sharedBounds: null,
    displacement: null,
    colors: [],
    selection: new Set(),
    currentRow: null,
    camera: null,
    controls: null,
    width: 640,
    height: 480,
    pointerDown: false,
    pointerStart: { x: 0, y: 0 },
    hoverRow: null,
    // Temporal path overlay: ordered rows (oldest -> current), trail length, dim the rest
    path: { rows: [], trail: 15, dimOthers: true },
  };
  let ready = false;

  // Round sprite for path markers (the base cloud keeps its square points)
  const dotTexture = (() => {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d");
    g.fillStyle = "#ffffff";
    g.beginPath();
    g.arc(32, 32, 29, 0, Math.PI * 2);
    g.fill();
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  })();

  let pointsObject = null;
  let selectedObject = null;
  let currentObject = null;

  function makePointsObject(size, sizeAttenuation) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(0), 3)
    );
    geometry.setAttribute(
      "color",
      new THREE.BufferAttribute(new Float32Array(0), 3)
    );
    const material = new THREE.PointsMaterial({
      size,
      sizeAttenuation,
      vertexColors: true,
      transparent: true,
      depthWrite: false,
    });
    return new THREE.Points(geometry, material);
  }

  function clearGroup(group) {
    while (group.children.length) {
      const child = group.children.pop();
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
      }
    }
  }

  function computeBounds(points) {
    if (!points.length) return { cx: 0, cy: 0, cz: 0, span: 1 };
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;
    points.forEach(([x, y, z]) => {
      minX = Math.min(minX, x); maxX = Math.max(maxX, x);
      minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
    });
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-9) / 2;
    return {
      cx: (minX + maxX) / 2,
      cy: (minY + maxY) / 2,
      cz: (minZ + maxZ) / 2,
      span: span || 1,
    };
  }

  function resolveBounds() {
    return state.sharedBounds
      ? { ...state.sharedBounds }
      : computeBounds(state.rawPoints);
  }

  function toWorld(point, dims = state.dims) {
    const b = state.bounds;
    return [
      (point[0] - b.cx) / b.span,
      (point[1] - b.cy) / b.span,
      dims === 3 ? (point[2] - b.cz) / b.span : 0,
    ];
  }

  function resize() {
    const width = Math.max(1, canvas.clientWidth || 640);
    const height = Math.max(1, canvas.clientHeight || 480);
    state.width = width;
    state.height = height;
    renderer.setSize(width, height, false);
    if (state.camera && state.camera.isPerspectiveCamera) {
      state.camera.aspect = width / height;
      state.camera.updateProjectionMatrix();
    } else if (state.camera) {
      const aspect = width / height;
      state.camera.left = -1.2 * aspect;
      state.camera.right = 1.2 * aspect;
      state.camera.top = 1.2;
      state.camera.bottom = -1.2;
      state.camera.updateProjectionMatrix();
    }
    render();
    notifyCameraChange();
  }

  function render() {
    if (state.camera) renderer.render(scene, state.camera);
  }

  function notifyCameraChange() {
    if (ready && onCameraChange) onCameraChange();
  }

  function handleControlsChange() {
    render();
    notifyCameraChange();
  }

  function applyCamera(dims) {
    if (state.controls) state.controls.dispose();
    const aspect = state.width / Math.max(1, state.height);
    if (dims === 3) {
      state.camera = new THREE.PerspectiveCamera(42, aspect, 0.01, 100);
      state.camera.position.set(2.2, 1.5, 2.4);
    } else {
      state.camera = new THREE.OrthographicCamera(
        -1.2 * aspect,
        1.2 * aspect,
        1.2,
        -1.2,
        -10,
        10
      );
      state.camera.position.set(0, 0, 3);
    }
    state.controls = new OrbitControls(state.camera, canvas);
    state.controls.enableDamping = false;
    state.controls.enableRotate = dims === 3;
    state.controls.enablePan = true;
    state.controls.target.set(0, 0, 0);
    state.controls.addEventListener("change", handleControlsChange);
    state.controls.update();
    state.cameraDims = dims;
  }

  function rebuildPoints() {
    if (pointsObject) {
      groups.points.remove(pointsObject);
      pointsObject.geometry.dispose();
      pointsObject.material.dispose();
    }
    const positions = new Float32Array(state.worldPoints.length * 3);
    const colors = new Float32Array(state.worldPoints.length * 3);
    state.worldPoints.forEach((point, index) => {
      positions.set(point, index * 3);
      const color = new THREE.Color(state.colors[index] || "#60a5fa");
      colors[index * 3] = color.r;
      colors[index * 3 + 1] = color.g;
      colors[index * 3 + 2] = color.b;
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const material = new THREE.PointsMaterial({
      size: state.dims === 3 ? 0.035 : 5,
      sizeAttenuation: state.dims === 3,
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
    });
    pointsObject = new THREE.Points(geometry, material);
    groups.points.add(pointsObject);
  }

  function rebuildSelection() {
    clearGroup(groups.selection);
    const positions = [];
    state.rows.forEach((row, index) => {
      if (state.selection.has(row)) positions.push(...state.worldPoints[index]);
    });
    if (!positions.length) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(positions), 3)
    );
    const material = new THREE.PointsMaterial({
      color: "#ffd166",
      size: state.dims === 3 ? 0.065 : 9,
      sizeAttenuation: state.dims === 3,
      transparent: true,
      depthWrite: false,
    });
    selectedObject = new THREE.Points(geometry, material);
    groups.selection.add(selectedObject);
  }

  function rebuildCurrent() {
    clearGroup(groups.current);
    if (state.currentRow === null) return;
    const index = state.indexByRow.get(state.currentRow);
    if (index === undefined) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(state.worldPoints[index]), 3)
    );
    const material = new THREE.PointsMaterial({
      color: "#ffffff",
      size: state.dims === 3 ? 0.085 : 12,
      sizeAttenuation: state.dims === 3,
      transparent: true,
      depthWrite: false,
    });
    currentObject = new THREE.Points(geometry, material);
    groups.current.add(currentObject);
  }

  // Head = strong red; older frames fade towards a pale red and transparency.
  const PATH_HEAD = new THREE.Color("#ff2d2d");
  const PATH_TAIL = new THREE.Color("#ffb3a1");

  function rebuildPath() {
    clearGroup(groups.path);
    const rows = state.path.rows || [];
    if (pointsObject) {
      pointsObject.material.opacity = rows.length && state.path.dimOthers ? 0.22 : 0.92;
    }
    if (!rows.length) return;
    const n = rows.length;
    const showAll = !Number.isFinite(state.path.trail) || state.path.trail <= 0;
    const span = showAll ? Math.max(1, n - 1) : Math.max(1, state.path.trail);
    const pos = [];
    const col = [];
    for (let i = 0; i < n; i++) {
      const index = state.indexByRow.get(Number(rows[i]));
      if (index === undefined) continue;
      const age = n - 1 - i;
      if (!showAll && age > span) continue;
      const alpha = Math.max(0.15, 1 - 0.85 * (age / span));
      const t = Math.min(1, age / span);
      const c = PATH_HEAD.clone().lerp(PATH_TAIL, t);
      pos.push(...state.worldPoints[index]);
      col.push(c.r, c.g, c.b, alpha);
    }
    if (!pos.length) return;
    const is3d = state.dims === 3;
    const posAttr = () => new THREE.BufferAttribute(new Float32Array(pos), 3);
    const colAttr = () => new THREE.BufferAttribute(new Float32Array(col), 4);

    if (pos.length >= 6) {
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute("position", posAttr());
      lineGeo.setAttribute("color", colAttr());
      const line = new THREE.Line(
        lineGeo,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false })
      );
      groups.path.add(line);
    }
    const dotGeo = new THREE.BufferGeometry();
    dotGeo.setAttribute("position", posAttr());
    dotGeo.setAttribute("color", colAttr());
    groups.path.add(
      new THREE.Points(
        dotGeo,
        new THREE.PointsMaterial({
          size: is3d ? 0.045 : 7,
          sizeAttenuation: is3d,
          vertexColors: true,
          map: dotTexture,
          transparent: true,
          alphaTest: 0.02,
          depthWrite: false,
        })
      )
    );
    // Current frame: white halo + strong red core
    const head = pos.slice(-3);
    [["#ffffff", is3d ? 0.1 : 17, 0.95], ["#ff2d2d", is3d ? 0.075 : 12, 1]].forEach(([color, size, opacity]) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(head), 3));
      groups.path.add(
        new THREE.Points(
          g,
          new THREE.PointsMaterial({
            color,
            size,
            sizeAttenuation: is3d,
            map: dotTexture,
            transparent: true,
            opacity,
            alphaTest: 0.02,
            depthWrite: false,
          })
        )
      );
    });
  }

  function rebuildTrajectories() {
    clearGroup(groups.trajectories);
    state.rawTrajectories.forEach((trajectory) => {
      const coords = Array.isArray(trajectory.coords) ? trajectory.coords : [];
      if (coords.length < 2) return;
      const points = coords.map((entry) =>
        new THREE.Vector3(
          ...toWorld(
            [
              Number(entry[0]) || 0,
              Number(entry[1]) || 0,
              Number(entry[2]) || 0,
            ],
            state.dims
          )
        )
      );
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const dashed = trajectory.exact === false;
      const material = dashed
        ? new THREE.LineDashedMaterial({
            color: "#f87171",
            dashSize: 0.06,
            gapSize: 0.04,
            transparent: true,
            opacity: 0.8,
          })
        : new THREE.LineBasicMaterial({
            color: "#94c5ff",
            transparent: true,
            opacity: 0.65,
          });
      const line = new THREE.Line(geometry, material);
      if (dashed) line.computeLineDistances();
      groups.trajectories.add(line);
    });
  }

  function coordsLength(source, dims) {
    if (!Array.isArray(source) || !source.length) return 0;
    if (Array.isArray(source[0])) return source.length;
    return Math.floor(source.length / dims);
  }

  function coordsAt(source, index, dims) {
    if (!Array.isArray(source)) return null;
    if (source.length && Array.isArray(source[0])) {
      const entry = source[index];
      if (!Array.isArray(entry)) return null;
      return [
        Number(entry[0]) || 0,
        Number(entry[1]) || 0,
        dims === 3 ? Number(entry[2]) || 0 : 0,
      ];
    }
    const base = index * dims;
    if (base + 1 >= source.length) return null;
    return [
      Number(source[base]) || 0,
      Number(source[base + 1]) || 0,
      dims === 3 ? Number(source[base + 2]) || 0 : 0,
    ];
  }

  function resolveVectorIndex(value, count) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return null;
    let index = Math.trunc(numeric);
    if (state.indexByRow.has(value)) index = state.indexByRow.get(value);
    else if (state.indexByRow.has(numeric)) index = state.indexByRow.get(numeric);
    if (!Number.isInteger(index) || index < 0 || index >= count) return null;
    return index;
  }

  function rebuildVectors() {
    clearGroup(groups.vectors);
    const config = state.displacement;
    if (!config) return;
    const from = Array.isArray(config.fromCoords) ? config.fromCoords : [];
    const to = Array.isArray(config.toCoords) ? config.toCoords : [];
    if (!from.length || !to.length) return;
    const vectorDims = config.dims === 2 || config.dims === 3 ? config.dims : state.dims;
    const count = Math.min(coordsLength(from, vectorDims), coordsLength(to, vectorDims));
    if (!count) return;

    let selected;
    if (Array.isArray(config.indices)) {
      selected = config.indices
        .map((value) => resolveVectorIndex(value, count))
        .filter((index) => index !== null);
    } else {
      selected = [];
      const limit = Math.min(count, 300);
      for (let index = 0; index < limit; index++) selected.push(index);
    }

    const highlightSet = new Set();
    if (Array.isArray(config.highlightIndices)) {
      config.highlightIndices.forEach((value) => {
        const index = resolveVectorIndex(value, count);
        if (index !== null) highlightSet.add(index);
      });
    }

    const normalPositions = [];
    const highlightPositions = [];
    const endpointPositions = [];
    selected.forEach((index) => {
      if (index < 0 || index >= count) return;
      const fromRaw = coordsAt(from, index, vectorDims);
      const toRaw = coordsAt(to, index, vectorDims);
      if (!fromRaw || !toRaw) return;
      const start = toWorld(fromRaw, vectorDims);
      const end = toWorld(toRaw, vectorDims);
      if (highlightSet.has(index)) {
        highlightPositions.push([start, end]);
        endpointPositions.push(...end);
      } else {
        normalPositions.push(...start, ...end);
      }
    });

    if (normalPositions.length) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array(normalPositions), 3)
      );
      const material = new THREE.LineBasicMaterial({
        color: config.color,
        transparent: true,
        opacity: config.opacity,
        depthWrite: false,
      });
      groups.vectors.add(new THREE.LineSegments(geometry, material));
    }

    highlightPositions.forEach(([start, end]) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array([...start, ...end]), 3)
      );
      const material = new THREE.LineBasicMaterial({
        color: config.highlightColor,
        transparent: true,
        opacity: 0.98,
        linewidth: 2,
        depthWrite: false,
      });
      groups.vectors.add(new THREE.Line(geometry, material));
    });

    if (endpointPositions.length) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array(endpointPositions), 3)
      );
      const material = new THREE.PointsMaterial({
        color: config.highlightColor,
        size: state.dims === 3 ? 0.06 : 9,
        sizeAttenuation: state.dims === 3,
        map: dotTexture,
        transparent: true,
        opacity: 0.98,
        alphaTest: 0.02,
        depthWrite: false,
      });
      groups.vectors.add(new THREE.Points(geometry, material));
    }
  }

  function setData({ rows = [], coords = [], dims = 2, colors = [] }) {
    state.rows = Array.from(rows);
    state.dims = dims === 3 ? 3 : 2;
    state.indexByRow = new Map(state.rows.map((row, index) => [row, index]));
    state.rawPoints = parseFlatCoords(coords, state.rows, state.dims);
    state.bounds = resolveBounds();
    state.worldPoints = state.rawPoints.map((point) => toWorld(point, state.dims));
    state.colors = state.rows.map((_, index) => colors[index] || "#60a5fa");
    if (state.cameraDims !== state.dims) applyCamera(state.dims);
    rebuildPoints();
    rebuildPath();
    rebuildSelection();
    rebuildCurrent();
    rebuildTrajectories();
    rebuildVectors();
    render();
    notifyCameraChange();
  }

  function setPath({ rows = [], trail = 15, dimOthers = true } = {}) {
    state.path = { rows: Array.from(rows, Number), trail: Number(trail), dimOthers: !!dimOthers };
    rebuildPath();
    render();
  }

  function clearPath() {
    state.path = { ...state.path, rows: [] };
    rebuildPath();
    render();
  }

  function setTrajectories(items = []) {
    state.rawTrajectories = Array.isArray(items) ? items : [];
    rebuildTrajectories();
    render();
  }

  function setSelection(rows = []) {
    state.selection = new Set(rows.map(Number));
    rebuildSelection();
    render();
  }

  function setCurrent(row) {
    state.currentRow = row === null || row === undefined ? null : Number(row);
    rebuildCurrent();
    render();
  }

  function setDims(dims) {
    state.dims = dims === 3 ? 3 : 2;
    state.bounds = resolveBounds();
    state.worldPoints = state.rawPoints.map((point) => toWorld(point, state.dims));
    rebuildPoints();
    rebuildPath();
    rebuildSelection();
    rebuildCurrent();
    rebuildTrajectories();
    rebuildVectors();
    applyCamera(state.dims);
    render();
    notifyCameraChange();
  }

  function getBounds() {
    return { ...state.bounds };
  }

  function setSharedBounds(bounds) {
    if (bounds === null || bounds === undefined) {
      state.sharedBounds = null;
    } else {
      state.sharedBounds = {
        cx: Number(bounds.cx) || 0,
        cy: Number(bounds.cy) || 0,
        cz: Number(bounds.cz) || 0,
        span: Number(bounds.span) || 1,
      };
    }
    state.bounds = resolveBounds();
    state.worldPoints = state.rawPoints.map((point) => toWorld(point, state.dims));
    rebuildPoints();
    rebuildPath();
    rebuildSelection();
    rebuildCurrent();
    rebuildTrajectories();
    rebuildVectors();
    render();
    notifyCameraChange();
  }

  function setDisplacementVectors({
    fromCoords = [],
    toCoords = [],
    indices = null,
    highlightIndices = [],
    color = "#60a5fa",
    highlightColor = "#f59e0b",
    opacity = 0.55,
    dims = null,
  } = {}) {
    state.displacement = {
      fromCoords: Array.isArray(fromCoords) ? fromCoords : [],
      toCoords: Array.isArray(toCoords) ? toCoords : [],
      indices: Array.isArray(indices) ? indices : null,
      highlightIndices: Array.isArray(highlightIndices) ? highlightIndices : [],
      color,
      highlightColor,
      opacity,
      dims,
    };
    rebuildVectors();
    render();
  }

  function clearDisplacementVectors() {
    state.displacement = null;
    clearGroup(groups.vectors);
    render();
  }

  function screenPosition(row) {
    const index = state.indexByRow.get(Number(row));
    if (index === undefined || !state.camera) return null;
    const vector = new THREE.Vector3(...state.worldPoints[index]).project(state.camera);
    return {
      x: (vector.x * 0.5 + 0.5) * state.width,
      y: (-vector.y * 0.5 + 0.5) * state.height,
      z: vector.z,
    };
  }

  function rowsInScreenRect(rect) {
    const x0 = Math.min(rect.x0, rect.x1);
    const x1 = Math.max(rect.x0, rect.x1);
    const y0 = Math.min(rect.y0, rect.y1);
    const y1 = Math.max(rect.y0, rect.y1);
    const result = [];
    state.rows.forEach((row) => {
      const point = screenPosition(row);
      if (!point) return;
      if (point.x >= x0 && point.x <= x1 && point.y >= y0 && point.y <= y1) {
        result.push(row);
      }
    });
    return result;
  }

  function nearestRow(clientX, clientY, threshold = 12) {
    const bounds = canvas.getBoundingClientRect();
    const x = clientX - bounds.left;
    const y = clientY - bounds.top;
    let best = null;
    let bestDistance = threshold;
    state.rows.forEach((row) => {
      const point = screenPosition(row);
      if (!point) return;
      const distance = Math.hypot(point.x - x, point.y - y);
      if (distance <= bestDistance) {
        bestDistance = distance;
        best = row;
      }
    });
    return best;
  }

  function onPointerDown(event) {
    state.pointerDown = true;
    state.pointerStart = { x: event.clientX, y: event.clientY, shift: event.shiftKey };
  }

  function onPointerMove(event) {
    if (state.pointerDown) {
      if (
        state.pointerStart.shift &&
        Math.hypot(
          event.clientX - state.pointerStart.x,
          event.clientY - state.pointerStart.y
        ) > 6
      ) {
        render();
      }
      return;
    }
    const row = nearestRow(event.clientX, event.clientY);
    if (row !== state.hoverRow) {
      state.hoverRow = row;
      if (onHover) onHover(row, event);
    }
  }

  function onPointerUp(event) {
    if (!state.pointerDown) return;
    state.pointerDown = false;
    const dx = event.clientX - state.pointerStart.x;
    const dy = event.clientY - state.pointerStart.y;
    const moved = Math.hypot(dx, dy);
    if (state.pointerStart.shift && moved > 6) {
      const rows = rowsInScreenRect({
        x0: state.pointerStart.x,
        x1: event.clientX,
        y0: state.pointerStart.y,
        y1: event.clientY,
      });
      if (rows.length && onLassoSelect) onLassoSelect(rows);
      return;
    }
    if (moved <= 5) {
      const row = nearestRow(event.clientX, event.clientY);
      if (row !== null && onPointClick) onPointClick(row, event);
    }
  }

  function onWheel() {
    render();
  }

  function onResize() {
    resize();
  }

  function capturePng() {
    render();
    return canvas.toDataURL("image/png");
  }

  function captureGifFrames({ mode = "rotate", frames = 24 } = {}) {
    const count = Math.max(2, Math.min(200, Math.round(frames)));
    const result = [];
    render();
    if (state.camera && state.controls) {
      const originalPosition = state.camera.position.clone();
      const target = state.controls.target.clone();
      const radius = Math.hypot(
        originalPosition.x - target.x,
        originalPosition.z - target.z
      );
      const startAngle = Math.atan2(
        originalPosition.z - target.z,
        originalPosition.x - target.x
      );
      const zoom = state.camera.zoom;
      for (let index = 0; index < count; index++) {
        const phase = (index / count) * Math.PI * 2;
        if (state.dims === 3) {
          const angle = startAngle + phase;
          state.camera.position.set(
            target.x + radius * Math.cos(angle),
            originalPosition.y,
            target.z + radius * Math.sin(angle)
          );
          state.camera.lookAt(target);
          state.camera.updateProjectionMatrix();
        } else if (state.camera.isOrthographicCamera) {
          state.camera.zoom = zoom * (1 + 0.12 * Math.sin(phase));
          state.camera.updateProjectionMatrix();
        }
        render();
        result.push(canvas.toDataURL("image/png"));
      }
      state.camera.position.copy(originalPosition);
      if (state.camera.isOrthographicCamera) {
        state.camera.zoom = zoom;
        state.camera.updateProjectionMatrix();
      }
      if (state.camera.isPerspectiveCamera) state.camera.lookAt(target);
      state.controls.update();
      render();
    } else {
      result.push(capturePng());
    }
    return result;
  }

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", () => { state.pointerDown = false; });
  canvas.addEventListener("pointerleave", () => {
    if (state.hoverRow !== null) {
      state.hoverRow = null;
      if (onHover) onHover(null);
    }
  });
  canvas.addEventListener("wheel", onWheel, { passive: true });
  const observer = new ResizeObserver(onResize);
  observer.observe(canvas);
  applyCamera(2);
  resize();
  ready = true;

  return {
    setData,
    setPath,
    clearPath,
    setTrajectories,
    setSelection,
    setCurrent,
    setDims,
    getBounds,
    setSharedBounds,
    setDisplacementVectors,
    clearDisplacementVectors,
    resize,
    screenPosition,
    rowsInScreenRect,
    capturePng,
    captureGifFrames,
    dispose() {
      observer.disconnect();
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("wheel", onWheel);
      if (state.controls) state.controls.dispose();
      clearGroup(groups.trajectories);
      clearGroup(groups.points);
      clearGroup(groups.path);
      clearGroup(groups.vectors);
      dotTexture.dispose();
      clearGroup(groups.selection);
      clearGroup(groups.current);
      renderer.dispose();
    },
  };
}
