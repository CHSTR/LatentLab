# latentlab

**Universal representation observatory for deep learning encoders — offline and during training.**

`latentlab` plugs into **any PyTorch `nn.Module` encoder** (ViTs, CNNs, Transformers, MLPs, JEPA, CLIP, SimCLR, custom encoders) or any raw NumPy/JAX activation arrays, and helps answer a concrete research question:

> **Is something happening inside the encoder that the final projection (`Z`) hides?**

## What it detects

- **Asymmetric information loss (`Z → L` vs `L → Z`)** — cross-validated multi-output Ridge regression reveals what fraction of each internal layer's variance is invisible from `Z` (`1 − R²(Z→L)`), and highlights *which specific samples* carry hidden internal signal.
- **Unbiased Linear CKA** — Song et al. unbiased HSIC estimator, immune to small-$N$, large-$D$ inflation (plus explicit $N \le D$ statistical warnings).
- **Rank, non-linear intrinsic dimension (`TwoNN`) & spectral tail** — dimension-invariant `centered_energy_fraction` in `[0, 1]`, normalized effective rank ratio `eff_rank / min(N-1, D)`, **TwoNN non-linear intrinsic dimension** (Facco et al., 2017) & **Manifold Folding Ratio** (`eff_rank / TwoNN ID`) to expose curled low-dimensional manifolds that inflate linear rank, exact $O(ND)$ raw/centered anisotropy (cone effect), dead dimensions, and overlaid **log-log eigenspectra** with power-law decay exponent $\alpha$-ReQ.
- **Regularizer & Chen (2026) diagnostics** — exact SIGReg characteristic-function discrepancy $R_N$ vs finite-$N$ floor, readout noise-robustness ($\sigma_{50}$ fragile-encoding alert), and factor variance decomposition ($h$-fraction $\mathbb{E}[\operatorname{Var}(Z\mid A)]$).
- **Semantic Architecture & Gradient Conflict (`Flow` tab)** — non-invasive Task vs Regularizer gradient conflict ($\cos(\nabla_{h_l}\mathcal{L}_{\text{task}}, \nabla_{h_l}\mathcal{L}_{\text{reg}})$ and norm ratio $\rho_l$) over the auto-discovered PyTorch DAG (supporting skip connections and branched JEPA predictor/projector heads), exposing active gradient wars, cosmetic projector-absorbed regularizers, and task drowning.
- **Sub-block, token & normalization pathologies** — residual update ratio $\|\Delta\|/\|x\|$, input-output cosine, intra-sample token norm outlier ratio (attention sinks / register spikes), token over-smoothing cosine, spatial/token norm maps, and BatchNorm batch-vs-running variance drift.
- **Probe decodability by depth** — cross-validated linear & kNN probes against any attached metadata column (discrete labels or continuous factors) to prove when intermediate layers encode information discarded by the final head/projector.
- **Procrustes-aligned depth scrubbing** — orthogonally aligns 2D/3D projections across layers so you can scrub from input to output smoothly, colored by per-sample hidden error, kNN neighborhood distortion vs `Z`, **true high-D embedding norm**, or any metadata column.
- **Live training evolution (`step × depth`)** — log snapshots from a fixed canary batch inside your training loop without disturbing gradients or `model.training`, and inspect `step × depth` heatmaps live while training runs.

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
- **Head-to-Head Pair Inspector**: pick any two runs (`SIGReg` vs `SVReg`, `Baseline` vs `SVReg`, etc.) to inspect their **Cross-Run Unbiased CKA Matrix**, directional retention $R^2(X \leftrightarrow Y)$, and kNN overlap.
- **Top-bar Run Switcher**: jump straight into `Overview`, `Explore`, or `Training` for any of the loaded runs without restarting the server.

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

## Install & Tests

```bash
python3 -m pip install -e .
pytest -v
```
