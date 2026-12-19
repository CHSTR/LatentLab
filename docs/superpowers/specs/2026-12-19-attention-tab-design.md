# Attention tab for latentlab web observatory

## Intent

The token-attention patch stores per-block CLS attention maps, head statistics and object masks, but
the web UI only exposes them as Markdown/JSON report tables. Add a dedicated **Attention** tab so a
user can see, for any logged run/step/sample/block/head, where the CLS looks and how healthy the
attention is.

## Goals

- Add a top-level **Attention** workspace tab (Overview / Flow / Explore / Attention / Training /
  Compare).
- Show a per-sample **CLS attention heatmap** overlaid on the sample thumbnail, using the stored
  attention query-0 rows and the stored token layout (`num_prefix`, `grid`; 16×16 for the current
  PushT ViT at 224 with patch 14, not hardcoded).
- Show all heads as small multiples (click a head to select it) and a selector for
  all-heads-averaged vs individual head.
- Show per-block **head statistics** already stored in the step summary (entropy, CLS-row entropy,
  prefix mass, mean attention distance, head redundancy) plus mask enrichment when masks exist.
- Add a small **block × head** summary chart (CLS entropy / prefix mass / redundancy) for the
  selected step.
- Work without retraining on the existing four PushT token/attention runs; degrade gracefully when
  a step has no attention or a run has no thumbnails/masks.

## Non-goals

- No full `T×T` attention maps for all queries; only the stored first-query (CLS) rows plus the
  precomputed per-head aggregated statistics.
- No attention rollout/filtering animation, no causal attribution, no changes to training code or
  stored artifacts.
- No new metrics; mask enrichment is computed from existing masks if present.

## Constraints / existing data

- `RunStore.load_attention_query0(step, layer)` returns `[N, heads, T]` (e.g. `[512, 3, 257]`).
- Layout lives in `summary["attention_layers"][layer]["layout"]`:
  `{num_prefix: 1, grid: [16, 16]}` for the current PushT ViT. Patch probabilities are renormalized
  over patch keys (`T - num_prefix == gh*gw`).
- Attention exists only for hooked blocks (`models.0.encoder.layers.0/2/5/8` in the current runs).
- Thumbnails are served by `GET /api/thumb/{row}?run_id=...`; masks via `store.load_masks()`.

## Approach chosen

Dedicated **Attention** tab, backed by one new POST endpoint. It gives the heatmap enough space and
keeps run/step selectors consistent with the rest of the UI.

### Backend

`ObservatoryBackend.attention(body)` → `POST /api/attention`

- Body: `{run_id?, step, layer, row}`. Validates step/layer from summary `attention_layers` and
  `row` in `[0, N)`. Returns:
  - `layout`, `heads`, `prefix_mass` (raw CLS row mass on prefix for that sample), `tokens`,
  - `maps`: `[heads][gh*gw]` normalized patch attention per head for the selected row,
  - `head_stats` from the step summary,
  - `mask_enrichment` (per mask/head mean enrichment + bootstrap CI) computed lazily from stored
    masks using `cls_attention_on_masks`, or `null` if no masks/attention row.
- Cached by `(run_id, step, layer, row, summary timestamp, masks updated)`.
- 400/404 with clear message when a step/layer has no stored attention.

No changes to storage schema or training.

### Frontend

- New nav button `Attention` and `<main id="view-attention">` in `index.html`; styles in
  `styles.css`; logic in `app.js` (or a small `attention.js` loaded by `index.html`).
- Page controls: block selector (layers present in `state.summary.attention_layers`), sample
  selector (number input + prev/next + synced `state.selectedRow`), head selector
  (`Todas` / `h0` / `h1` / `h2`).
- Visuals (canvas, reusable existing drawing utilities):
  1. Large thumbnail with a stored-`grid` heatmap overlay at adjustable opacity (simple
     default 0.55) and a color scale; if no thumbnail, show the bare heatmap.
  2. Head small multiples for the selected block/sample; clicking one selects that head.
  3. Table: per-head stats for the selected block (all heads), and mask enrichments if available.
  4. Small block×head chart of CLS-row entropy (and/or prefix mass/redundancy) across the logged
     attention blocks at the current step.
- Empty states explain when a run/step has no attention stored (e.g. old logs) and keep other tabs
  working.
- Run/step switches (top bar) reload the attention payload when the Attention tab is active; the
  live poll refresh does the same.

### Tests / verification

- Backend test with a synthetic `RunStore` containing attention query-0 arrays, layout, masks:
  endpoint returns normalized maps of shape `[H, gh*gw]`, selects row/head correctly, rejects
  unknown layers rows, and returns mask enrichment when masks exist.
- Static route test: `/` includes the Attention tab and new asset (if separate file) is served.
- Manual smoke: curl `/api/attention` against the trained PushT token-attention run and verify the
  tab renders without JS errors (syntax check + server response).
