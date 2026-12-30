# latentlab

**Universal representation observatory for deep learning encoders and latent world-model planners — offline, during training, and in the browser.**

[![Live Demo — Planning Observatory](https://img.shields.io/badge/Live%20Demo-Planning%20Observatory-60a5fa?style=flat-square&logo=github)](https://chstr.github.io/LatentLab/)

`latentlab` plugs into **any PyTorch `nn.Module` encoder** (ViTs, CNNs, Transformers, MLPs, JEPA, CLIP, SimCLR, custom encoders) or any raw NumPy/JAX activation arrays, and also ships an interactive **Planning Observatory** for frozen latent world-model planners (**Guarded Flow+V**, **Flow solo**, **INTACT**, and **CEM**). It helps answer a concrete research question:

> **Is something happening inside the encoder that the final projection (`Z`) hides?**

## What it detects

- **Asymmetric information loss (`Z → L` vs `L → Z`)** — cross-validated multi-output Ridge regression reveals what fraction of each internal layer's variance is invisible from `Z` (`1 − R²(Z→L)`), and highlights *which specific samples* carry hidden internal signal.
- **Unbiased Linear CKA** — Song et al. unbiased HSIC estimator, immune to small $N$, large $D$ inflation (plus explicit $N \le D$ statistical warnings).
- **Rank, non-linear intrinsic dimension (`TwoNN`) & spectral tail** — dimension-invariant `centered_energy_fraction` in `[0, 1]`, normalized effective rank ratio `eff_rank / min(N-1, D)`, **TwoNN non-linear intrinsic dimension** (Facco et al., 2017) & **Manifold Folding Ratio** (`eff_rank / TwoNN ID`) to expose curled low-dimensional manifolds that inflate linear rank, exact $O(ND)$ raw/centered anisotropy (cone effect), dead dimensions, and overlaid **log-log eigenspectra** with power-law decay exponent $\alpha$-ReQ.
- **Regularizer & Chen (2026) diagnostics** — exact SIGReg characteristic-function discrepancy $`R_N`$ (SIGReg-specific diagnostic, compared against a same-`(N, D)` Gaussian reference), readout noise-robustness ($`\sigma_{50}`$ fragile-encoding alert), and factor variance decomposition ($h$-fraction $`\mathbb{E}[\operatorname{Var}(Z \mid A)]`$).
- **Semantic Architecture & Gradient Conflict (`Flow` tab)** — non-invasive Task vs Regularizer gradient conflict ($`\cos(\nabla_{h_l}\mathcal{L}_{\text{task}}, \nabla_{h_l}\mathcal{L}_{\text{reg}})`$ and norm ratio $`\rho_l`$) over the auto-discovered PyTorch DAG (supporting skip connections and branched JEPA predictor/projector heads), exposing active gradient wars, cosmetic projector-absorbed regularizers, and task drowning.
- **Sub-block, token & normalization pathologies** — residual update ratio $`\|\Delta\|/\|x\|`$, input-output cosine, intra-sample token norm outlier ratio (attention sinks / register spikes), token over-smoothing cosine, spatial/token norm maps, and BatchNorm batch-vs-running variance drift.
- **Probe decodability by depth** — cross-validated linear & kNN probes against any attached metadata column (discrete labels or continuous factors) with 95% bootstrap CIs (regression R² and classification balanced accuracy, plus chance level) to prove when intermediate layers encode information discarded by the final head/projector.
- **Held-out cross-run alignment** — `procrustes_retrieval`: fit one rotation on a subset of samples (episode-grouped when an `episode` column exists) and measure top-1/top-10/MRR retrieval of the *unseen* partner, with chance level, a permuted-pairs null, a ridge-vs-rotation **isometry gap**, and retrieval error measured in ground-truth state space. Available per layer in `compare_runs`, in the Compare pair inspector and as a report section.
- **Procrustes-aligned depth scrubbing** — orthogonally aligns 2D/3D projections across layers so you can scrub from input to output smoothly, colored by per-sample hidden error, kNN neighborhood distortion vs `Z`, **true high-D embedding norm**, or any metadata column.
- **Live training evolution (`step × depth`)** — log snapshots from a fixed canary batch inside your training loop without disturbing gradients or `model.training`, and inspect `step × depth` heatmaps live while training runs.
- **Interactive Attention workspace (`Attention` tab)** — inspect per-head CLS attention maps overlaid on sample images, prefix/sink mass, head redundancy, and object mask enrichment via `/api/attention`.
- **Multi-bundle Planning Observatory (`Planning` tab & GitHub Pages)** — visualize and compare frozen latent world-model planners (**Guarded Flow+V**, **Flow solo**, **INTACT Direct / Guarded A**, and **CEM 300×30**, plus legacy v1 `Adaptive Sys1/2` bundles) side-by-side across shared environments (e.g. `LeWM + SADL` vs `LeWM + SADL + SlowSVReg`):
  - Real + imagined **ghost overlay** (`tint`, `blend`, `diff` modes + opacity slider) and side-by-side **A vs B** timeline comparison.
  - **2D / 3D PCA Latent Viewer** (Three.js) with bounds locked to the shared task cloud (`p1..p99` of `bg_3d`), adjustable background-point opacity, dynamic legend, clickable imagined branches with `← →` stepper and fixed `Sin img` placeholder, and a distinct purple line for `FlowPrior` mode `#0` when overridden.
  - Collapsible **192-D latent heatmaps** (`z_real`, `ẑ_imag`, `|ẑ - z|`) and collapsible **diagnostic curves** (`Value V(z, z_g)`, latent drift `||ẑ - z_real||`, `ΔJ vs δ` / cumulative WM calls), plus one-click server-side **animated GIF export** (local mode).

## Quick start

### 1. Run the built-in PyTorch demos (~2 seconds on CPU)

```bash
# Single encoder with bottleneck & hidden internal factors:
python3 -m latentlab demo --output ./demo_run --serve

# 4-way regularizer benchmark (Baseline vs SIGReg vs SVReg vs VICReg):
python3 -m latentlab demo --output ./reg_demo --compare-regularizer --serve

# Chen (2026) arXiv:2612.26987 counterexample (LeJEPA+SIGReg vs SVReg vs Fixed-Target Thm 6):
python3 -m latentlab demo --output ./paper_trap --paper-trap --serve

# Branched JEPA Gradient War demo (Balanced vs Cosmetic Regularizer vs Active Conflict):
python3 -m latentlab demo --output ./grad_war --grad-war --serve
```

Open `http://127.0.0.1:8765/`.

### Compare multiple regularizers (Baseline vs SIGReg vs SVReg vs VICReg…)

Log all runs on the **exact same canary/probe batch**, then pass `--runs` (with `Label=path` syntax) and `--title`:

```bash
python3 -m latentlab serve \
  --title "Encoder Regularizer Benchmark" \
  --runs \
    "Baseline=./runs/baseline" \
    "SIGReg=./runs/sigreg" \
    "SVReg=./runs/svreg" \
    "VICReg=./runs/vicreg"
```

Or run the built-in 4-way PyTorch benchmark immediately:

```bash
python3 -m latentlab demo --output ./reg_bench --compare-regularizer --serve
```

The **Compare (N)** workspace gives you:
- **Multi-run Leaderboard** across all $N$ runs (final effective rank, internal backbone rank %, off-diagonal correlation RMS, |excess kurtosis|, anisotropy, $\alpha$-ReQ, max hidden variance — best value per column highlighted).
- **Overlaid N-run Depth Charts** (`Rank`, `Cone`, `Decorrel.`, `Gaussian`, `Probes`, and **N-way Log-Log Eigenspectrum**), with per-run checkboxes to isolate any subset (e.g. only **SIGReg vs SVReg**).
- **Head-to-Head Pair Inspector**: pick any two runs (`SIGReg` vs `SVReg`, `Baseline` vs `SVReg`, etc.) to inspect their **Cross-Run Unbiased CKA Matrix**, directional retention $R^2(X \leftrightarrow Y)$, kNN overlap, and **held-out Procrustes retrieval** (top-1 vs chance, isometry gap, state error).
- **Top-bar Run Switcher**: jump straight into `Overview`, `Flow`, `Explore`, `Attention`, or `Training` for any of the loaded runs without restarting the server.

### Diagnostic report (Markdown / JSON)

```bash
python3 -m latentlab report \
  --runs "NoReg=./runs/noreg" "SIGReg=./runs/sigreg" "Init=./runs/step0" \
  --probe-targets agent_xy block_pose \
  --group-col episode --state-col agent_xy block_pose \
  --output report.md
```

Outcome metrics decide the ranking; geometry, gradient flow and cross-run alignment explain it. `--group-col` is auto-detected (`episode`, `episode_id`, `traj_id`, …), `--align-ref` picks the alignment reference run and `--no-align` skips that section. Log a `step 0` run: an untrained encoder already sits far above chance on probes, CKA and alignment, so it is the baseline to beat.

### 2. Inspect any PyTorch encoder offline (3 lines)

```python
import latentlab

store = latentlab.inspect(
    model,
    batch,                         # or DataLoader with is_loader=True
    output_dir="./runs/my_encoder",
    layers="auto",                 # or ["blocks.0", "blocks.5", "projector"] / "regex:..."
    metadata={"label": labels},    # optional: enables depth probes & scatter coloring
    images=raw_images,             # optional: enables sample thumbnails
    launch=True,
)
```

### 3. Monitor an encoder *during* training

```python
from latentlab import LatentProbe, RunStore

store = RunStore("./runs/train_exp1", name="vit_bottleneck")
store.set_samples(len(canary_x), metadata={"label": canary_y})

probe = LatentProbe(model, layers="auto", eval_mode=False)

for step, (x, y) in enumerate(train_loader):
    loss = train_step(model, x, y)
    if step % 100 == 0:
        # Runs in no_grad(), restores model.training, never touches gradients
        probe.log_step(store, step=step, batch_or_loader=canary_x, scalars={"loss": loss.item()})
```

In another terminal (even while training is still running — toggle **Live** in the top bar):

```bash
python3 -m latentlab serve --run ./runs/train_exp1
```

### 4. Framework-agnostic (NumPy / JAX / precomputed arrays)

No PyTorch required:

```python
from latentlab import RunStore, serve

store = RunStore("./runs/jax_exp")
store.set_samples(N, metadata={"class": labels})
store.log_step(0, {"block_1": arr1, "block_4": arr4, "Z": arr_z})
serve(store)
```

### 5. Planning Observatory (local & GitHub Pages)

- **Online demo (no setup required):** [chstr.github.io/LatentLab](https://chstr.github.io/LatentLab/) (served from the `gh-pages` branch with curated **PushT**, **TwoRoom**, and **Cube 3D** episodes for both `LeWM + SADL` and `LeWM + SADL + SlowSVReg`). Server-side GIF export is hidden in static mode.
- **Local multi-bundle server** (supports one or more `planning_runs` directories via `--planning-dir` with optional `Label=path` syntax, or via `FVP_PLANNING_DIR`):

```bash
# Single bundle:
python3 -m latentlab serve --planning-dir /path/to/planning_runs --open

# Or mount multiple bundles under one Environment selector:
python3 -m latentlab serve --open \
  --planning-dir \
    "LeWM + SADL=/path/to/planning_runs" \
    "LeWM + SADL + SlowSVReg=/path/to/work_slow_svreg/planning_runs"
```

Compatible with `flow-value-planner` v2 bundles generated via `fvp export` (and backwards-compatible with legacy v1 bundles). Can also be combined with `--run` or `--runs` to inspect encoder diagnostics and planning in the same session.

## Token-level & Attention diagnostics

- **Spatial probes**: `LatentProbe(capture_token_layers="auto")` or `store.log_step(tokens=...)` stores PCA-reduced patch tokens per layer (ViT `[N,T,D]` with CLS/register prefix, or CNN `[N,C,H,W]`). The report compares `pooled` vs `patch_mean` vs a `grid` readout with paired episode-bootstrap CIs, per layer, and flags `spatial_not_pooled` (information present in patches but lost by the readout).
- **Pixel positive control**: the same grouped probe on 32×32 thumbnails of the canary; flags `not_extracted` and `no_signal_anywhere`.
- **Attention per block**: `capture_attention=True` recomputes attention from the q/k projections (HF ViT transformers <5 and ≥5, timm, `nn.MultiheadAttention`) without changing the model or needing `output_attentions`. Per head: normalized entropy, CLS-row entropy, prefix/sink mass, attended distance, head redundancy.
- **CLS attention on objects**: `store.set_masks({...})` with free names (`latentlab.masks` builds them from colors, points or boxes); the report gives per-head enrichment with episode CIs and flags `cls_attends_object` / `cls_ignores_object`.
- CLI: `report --no-spatial --grid-cells N`. See [GUIDE.md](GUIDE.md) (§2.H).

## Changes in 0.2.1

- New `procrustes_retrieval` (held-out, episode-grouped Procrustes retrieval with chance, permuted null, isometry gap, state-space error) wired into `compare_runs`, the server pair inspector, the UI and the report.
- Neighborhood metrics (`neighborhood_preservation`, `knn_neighbors`) and the classification kNN probe use **centered** cosine distances (a shared offset no longer dominates neighborhoods). `center=False` restores the old behaviour.
- Classification probes report bootstrap CIs and chance level; the report flags statistical ties between probe winners.
- `layer_geometry` adds `effective_rank_ln` (rank after per-sample LayerNorm-style standardization) and `sigreg_rn_raw` ($`R_N`$ on the raw latent, as the SIGReg loss sees it); constant-layer and dead-dimension guards are relative to the activation scale.
- Bootstrap geometry CIs are centered on the full-sample estimate (resampling duplicates rows and biases rank-like statistics).
- Token health: `token_dc_fraction` and `token_residual_erank`; the over-smoothing alert ignores embedding layers and distinguishes a shared token offset (`token_dc`) from real over-smoothing.
- Report rules: folding is read against the same-(N, D) Gaussian reference and only called over-regularization with evidence of harm; `reg_dominance` and `grad_amplification` (penetration ≫ 100%) are separate recommendations; hotspot selection uses the normalized rank.
- CLI: `report --probe-targets --group-col --state-col --align-ref --no-align`; `serve --group-col --state-col`.
- Measurement/inference audit fixes: multi-output regression probes standardize each target dimension and report per-component R² (encode circular angles as `sin/cos` columns); TwoNN excludes same-episode neighbors when a group column exists; hidden-variance/directional regressions use nested CV and equal-weight standardized components; token health samples rows across the canary instead of the first 8; collisions of marginal probe CIs are replaced by paired episode-bootstrap contrasts with Holm correction; geometry bootstraps resample episodes; the report shows effective N (episodes), a configuration-differences table and confound warnings, uses `step 0` as a baseline and suppresses its recommendations, adds an all-pairs Procrustes alignment matrix, marks geometry descriptors as descriptive (no winners/arrows), labels missing diagnostics and proxy rankings when held-out outcomes are absent, and drops the analytic $`R_N`$ floor in favour of the same-`(N, D)` Gaussian reference. The PushT monitor captures the post-final-LayerNorm CLS input to the projector and exports scale-aware state components.
- **Episode-grouped cross-validation everywhere** (probes, readout robustness, factor decomposition, `Z ↔ L` retention) when an episode column exists; nested-CV ridge alpha; cluster (episode) bootstrap CIs; ill-posed probe targets (e.g. the episode id itself) are reported instead of scored, and never auto-selected. Per-sample folds on video frames leak near-duplicates and inflate kNN probes.
- Report hotspot: a cone only counts if it persists up to H; rank drops into narrower layers are not counted as collapse.
- Explore: **trajectory player** (`⟿ Trajectory`) that plays the consecutive frames of an episode and traces their path in the 2D/3D projection, current frame in strong red with a fading trail; works across layers, keyboard `Space` / `,` / `.`.

## Install & Tests

```bash
python3 -m pip install -e .
python3 -m pytest -v
```
