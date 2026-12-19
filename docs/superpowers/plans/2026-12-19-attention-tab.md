# Attention Tab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dedicated `Attention` workspace tab that visualizes stored CLS attention maps (stored grid over the sample thumbnail; 16×16 in PushT), per-head statistics and mask enrichment without retraining or changing storage.

**Architecture:** One cached read-only backend endpoint (`POST /api/attention`) slices `RunStore.load_attention_query0(step, layer)` for the selected row and normalizes patch attention per head using the stored token layout. A focused `latentlab/web/attention.js` module draws the thumbnail overlay, head small multiples and a block×head summary; `app.js` owns tab state and wiring.

**Tech Stack:** Python 3.10 stdlib HTTP server + NumPy + existing RunStore; vanilla ES modules/canvas in the web UI; pytest + Node `--check` for verification.

**Spec:** `docs/superpowers/specs/2026-12-19-attention-tab-design.md`

## Global Constraints

- Do not modify training code, RunStore schema or stored artifacts; read existing `attention.npz`, `tokens.npz`, thumbnails and masks.
- Use stored `layout` (`num_prefix`, `grid`) and `num_samples`; never hardcode 14×14 or 1 prefix.
- Only CLS/first-query rows `[N, H, T]` are stored; patch probabilities are renormalized over `T - num_prefix`.
- Existing tabs, CLI, report and tests must keep passing.
- A step/layer without attention must produce a clear empty state, not a JS exception or server 500.

## Review Focus

- **Old logs / missing attention:** a step without `attention_layers` should show the empty-state message and keep other controls usable.
- **No images or masks:** render the bare heatmap without a thumbnail and omit/hide the mask-enrichment portion; `mask_enrichment` is `None`.
- **Non-default token layouts:** prefix > 1 or non-square grids (and 16×16 vs 14×14) must use the stored layout for reshape and prefix mass.
- **Out-of-order responses:** rapid sample/head/layer changes must ignore stale `/api/attention` responses (sequence counter).
- **Zero/degenerate attention rows:** zero patch mass or zero prefix mass must not divide by zero or produce NaN JSON.

---

### Task 1: Backend attention endpoint

**Files:**
- Modify: `latentlab/server.py` (imports/backend cache, `ObservatoryBackend.attention`, `POST /api/attention` route)
- Create: `tests/test_attention_api.py`

**Interfaces:**
- Consumes: `RunStore.read_step_summary(step)`, `RunStore.load_attention_query0(step, layer)`, `RunStore.load_masks()`, `latentlab.spatial.cls_attention_on_masks(query0, masks, layout, groups=..., n_boot=...)`, existing `ObservatoryBackend._get_entry`, `_groups_for`, `_cache_put`.
- Produces: `ObservatoryBackend.attention(body: dict) -> dict` with keys:
  `run_id, step, layer, row, num_samples, heads, layout, tokens, maps, prefix_mass, head_stats, mask_enrichment`.
  `maps` is `list[list[float]]` shape `[heads][gh*gw]`, each row normalized to sum 1 over patches (or zeros for zero row); `prefix_mass` is `list[float]` length heads (raw CLS row mass on prefix); `mask_enrichment` is `None` or `cls_attention_on_masks` output; malformed body raises `ValueError`, missing run/step/layer/row raises `KeyError`/`ValueError` as appropriate (HTTP 400/404).

- [ ] **Step 1: Write failing backend tests** in `tests/test_attention_api.py` using a tiny synthetic `RunStore`:
  - Create `N=6`, `H=2`, `T=1+2*3` (`grid=[2,3]`, `num_prefix=1`) attention maps where hand-set query-0 rows have known distributions; call `store.log_step(0, {"h": feats}, attention={"h": maps}, tokens={"h": toks})`; include `set_samples(6, metadata={"episode": [0,0,0,1,1,1]})` and optionally `set_masks`.
  - Assert: `maps` shape `[2, 6]`, patch values equal normalized input/prefix, `prefix_mass` equals raw prefix mass, `head_stats` present, `layout` echoes stored layout, `mask_enrichment` is `None` without masks and not `None` with masks.
  - Add tests for: layer without attention raises `ValueError`/`KeyError`; out-of-range row/layer errors; zero-attention row gives finite zeros; a non-square prefix-2 layout maps to the correct number of patches; HTTP `POST /api/attention` via `create_server` returns 200 and the expected JSON keys.
- [ ] **Step 2: Run tests and confirm failure** (`pytest tests/test_attention_api.py -q` fails with missing method/route).
- [ ] **Step 3: Implement `ObservatoryBackend.attention` and `/api/attention`** in `latentlab/server.py`:
  - Add `_attention_cache: OrderedDict` in `__init__`. Cache the loaded full `query0`, layout, `head_stats` and lazy `mask_enrichment` by `(entry.id, step, layer, summary_timestamp, masks/or meta updated_at)`, then slice `row` from cache. Use existing `_cache_put`.
  - Validate `body` is a dict, `step`/`row` via `_strict_int`, `layer` string; pull `attention_layers[layer]`; require `layout.kind == "grid"` and `layout.grid`; reshape `[prefix+gh*gw]`; compute per-head patch normalization with `np.clip(sum, 1e-12, None)` and zeros for zero rows; compute raw `prefix_mass`; attach `head_stats` (dict) and mask enrichment via `cls_attention_on_masks` (use `self._groups_for(entry)` and `n_boot=100`).
  - Add POST route `if path == "/api/attention": ... backend.attention(body)`; keep GET thumbnails and static files unchanged at first (static file added in Task 2).
- [ ] **Step 4: Run `pytest tests/test_attention_api.py -q`** — all pass.
- [ ] **Step 5: Commit** `git add latentlab/server.py tests/test_attention_api.py && git commit -m "feat: expose stored attention maps via /api/attention"`.

---

### Task 2: Renderer helpers and static Attention tab shell

**Files:**
- Create: `latentlab/web/attention.js`
- Modify: `latentlab/web/index.html`, `latentlab/web/styles.css`, `latentlab/server.py` (`STATIC_FILES["/attention.js"]`)
- Test: `tests/test_attention_ui.py`

**Interfaces:**
- Consumes: API payload from Task 1 (`maps`, `grid`, `layout`, `heads`, `row`, `head_stats`, `mask_enrichment`); `/api/thumb/{row}?run_id=...`; existing `drawMultiLineChart`/`fmt` conventions in `charts.js`.
- Produces: `attention.js` ES module exporting:
  - `attentionColor(t: number): string`
  - `drawAttentionOverlay(canvas: HTMLCanvasElement, opts: {image?: HTMLImageElement|null, maps: number[][], grid: [number, number], head: number|null, alpha?: number}): void`
  - `drawHeadGrid(canvas: HTMLCanvasElement, opts: {maps: number[][], grid: [number, number], selected: number|null}): Array<{x0,y0,x1,y1,head}>`
  - `headStatsRow(headStats: object): string`? (small formatting helper optional)

- [ ] **Step 1: Write `tests/test_attention_ui.py`**:
  - Assert `index.html` contains `id="tab-attention"`, `id="view-attention"`, `id="attention-layer"`, `id="attention-row"`, `id="btn-attn-prev"`, `id="btn-attn-next"`, `id="attention-head-tabs"`, `id="chart-attention-overlay"`, `id="chart-attention-heads"`, `id="chart-attention-blocks"`, `id="attention-head-table"`, `id="attention-empty"`.
  - Assert `styles.css` contains `.attention-` classes used.
  - Run Node syntax check: `node --input-type=module --check < latentlab/web/attention.js` via `subprocess.run`, assert returncode 0.
  - Assert `STATIC_FILES` includes `/attention.js` and `create_server` serves it over HTTP.
- [ ] **Step 2: Run test to verify failure.**
- [ ] **Step 3: Create `attention.js`** with the three pure canvas helpers (use palette ramp dark blue→yellow, draw image with `object-fit` math, draw grid cells with alpha/color and optional selected-head border; no DOM queries inside helpers).
- [ ] **Step 4: Update `index.html`** with nav button `Attention` (after Explore, before Training) and `<main id="view-attention" class="page-scroll" hidden>` containing:
  - controls row: block `<select id="attention-layer">`, sample `<input id="attention-row" type="number" min="0">`, `←`/`→` buttons, head tabs container, opacity range;
  - empty/error banner `#attention-empty`;
  - grid: overlay card with `<canvas id="chart-attention-overlay">` hiding/showing thumbnail `<img id="attention-thumb">` (or canvas handles image), heads card with `<canvas id="chart-attention-heads">`, stats card with `<div id="attention-head-table">` and `<div id="attention-masks-table">`, depth card with `<canvas id="chart-attention-blocks">`.
  - Add CSS in `styles.css` for `.attention-layout`, `.attention-stage`, `.attention-head-tabs`, `.attention-stat-table`, etc.
  - Register `/attention.js` in `server.py` `STATIC_FILES`.
- [ ] **Step 5: Run test** (`pytest tests/test_attention_ui.py -q`) and commit `git add latentlab/web/attention.js latentlab/web/index.html latentlab/web/styles.css latentlab/server.py tests/test_attention_ui.py && git commit -m "feat: add Attention tab shell and canvas renderers"`.

---

### Task 3: Wire tab behavior, API loading, selectors and empty states

**Files:**
- Modify: `latentlab/web/app.js` (import attention helpers; state, `setMode`, `loadStep`, refresh/run switching, event handlers, render functions)
- Test: `tests/test_attention_ui.py` (extend static assertions)

**Interfaces:**
- Consumes: Task 1 `POST /api/attention` body `{run_id, step, layer, row}`; Task 2 DOM ids/helpers; existing `state.summary.attention_layers`, `state.step`, `state.run.num_samples`, `state.activeRunId`, `state.selectedRow`, `api()`, `runQuery()`, `byId()`.
- Produces: user-visible Attention workspace behavior; any run/step switch while tab active reloads attention payload; clicking sample from Explore carries `selectedRow` into Attention tab.

- [ ] **Step 1: Extend `tests/test_attention_ui.py`** with static wiring checks (attention tab click handler, `/api/attention` POST, `attentionSeq`, `setMode("attention")`, sample sync `selectedRow`) and `node --check` on `app.js`.
- [ ] **Step 2: Implement state + rendering in `app.js`:**
  - `state.attention = { layer: null, row: 0, head: null, data: null, seq: 0 }`.
  - `renderAttentionView()`:
    - Read `available = Object.keys(state.summary?.attention_layers || {})`; if empty show `#attention-empty`, hide content, return.
    - Populate layer selector only when options changed; default first layer or preserve valid.
    - Keep row within valid `[0, num_samples - 1]`, initialize from `state.selectedRow` when valid, update input/prev/next disabled state.
    - Head tabs: `Todas` sets head null; clicking head selects; update active class.
    - Fetch payload with request sequence: increment `state.attention.seq`, `await api("/api/attention", {method:"POST", body:{run_id, step, layer, row}})`, ignore stale responses; show loader/error in `#attention-empty` on failure.
    - Draw overlay (`drawAttentionOverlay`) using an `Image` loaded from `runQuery("/api/thumb/{row}")` when `state.run.has_images`; all-heads average when `head === null`; draw head grid and attach click hit map; render head stats table from `data.head_stats` plus `mask_enrichment.objects`; draw depth chart over `available` blocks from `state.summary.attention_layers` (one line per head for `query0_entropy_norm`, fallback `—` when absent).
  - Hook `setMode`: show/hide `#view-attention`, update tab active/aria, `requestAnimationFrame(renderAttentionView)`.
  - Hook `loadStep`, `refreshRun` finish, active run change, and `selectedRow` set by Explore sample inspection: if mode attention re-render; reset attention data when run/step changes.
  - Add events for layer, row input, prev/next, head tabs, opacity slider; space safe numeric validation.
  - If no thumbnails, draw heatmap on dark background; if no masks/data, hide or show "sin máscaras".
- [ ] **Step 3: Run full test suite** (`python3 -m pytest -q` in `visual_latent`) and `node --check` on `app.js` and `attention.js`; all pass.
- [ ] **Step 4: Manual smoke against live PushT run** (server with `runs/pusht_regularizers_token_attention_1000`):
  - `curl -s -X POST localhost:8765/api/attention -H 'Content-Type: application/json' -d '{"step":1000,"layer":"models.0.encoder.layers.8","row":0}'` returns non-empty `maps` shape `[3,196]`.
  - Open `http://127.0.0.1:8765/`, click `Attention`, switch block/sample/head; verify heatmap overlay, head small multiples, stats and depth chart render; reload/step switch works; no console errors.
- [ ] **Step 5: Commit** `git add latentlab/web/app.js tests/test_attention_ui.py && git commit -m "feat: wire visual Attention workspace tab"`.

## Execution Handoff

Native execution is recommended: three tightly coupled tasks (one endpoint, one UI shell/renderer, one wiring pass) with small scope and existing PushT data for manual smoke.
