from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from latentlab.probe import LatentProbe
from latentlab.store import RunStore


def run_demo(
    output_dir: str | Path,
    *,
    num_samples: int = 180,
    steps: int = 80,
    log_every: int = 20,
    seed: int = 42,
) -> RunStore:
    """Train a compact PyTorch encoder on multi-factor data and log training snapshots.

    Demonstrates a classic 'what Z hides' scenario:
    - Input carries two orthogonal factors: `class_id` (4 classes) and `nuisance_factor` (continuous).
    - The encoder's residual token blocks preserve BOTH factors (plus a token-norm outlier spike
      in block 2).
    - The final bottleneck projector optimizes only `class_id`, discarding `nuisance_factor`.
    """
    import torch
    import torch.nn as nn

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Generate structured multi-factor dataset (small 16x16 RGB patterns for thumbnail preview too!)
    n = int(num_samples)
    class_id = rng.integers(0, 4, size=n)
    nuisance = rng.uniform(-1.0, 1.0, size=n)
    angle = rng.uniform(0.0, 2.0 * np.pi, size=n)

    # Construct 16x16x3 visual patterns encoding class (color/shape) + nuisance (brightness/position)
    yy, xx = np.mgrid[-1:1:16j, -1:1:16j]
    palette = np.array(
        [
            [0.90, 0.30, 0.38],
            [0.27, 0.68, 0.56],
            [0.25, 0.52, 0.85],
            [0.88, 0.68, 0.22],
        ],
        dtype=np.float32,
    )
    images = np.zeros((n, 16, 16, 3), dtype=np.float32)
    tokens_in = np.zeros((n, 16, 32), dtype=np.float32)
    for i in range(n):
        c = int(class_id[i])
        cx = 0.45 * np.cos(angle[i])
        cy = 0.45 * np.sin(angle[i])
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        blob = np.exp(-dist * dist / (0.12 + 0.08 * (nuisance[i] + 1.0)))
        bg = 0.12 + 0.10 * (nuisance[i] + 1.0)
        img = bg + blob[:, :, None] * palette[c][None, None, :]
        images[i] = np.clip(img, 0.0, 1.0)

        # Sequence representation [16 tokens, 32 dims] with both semantic + nuisance signal
        class_vec = np.zeros(32, dtype=np.float32)
        class_vec[c * 4 : (c + 1) * 4] = 1.6
        nuis_vec = np.zeros(32, dtype=np.float32)
        nuis_vec[16:24] = float(nuisance[i]) * 1.4
        ang_vec = np.zeros(32, dtype=np.float32)
        ang_vec[24:28] = np.cos(angle[i])
        ang_vec[28:32] = np.sin(angle[i])
        tok = (
            class_vec[None, :]
            + nuis_vec[None, :]
            + ang_vec[None, :]
            + rng.normal(0.0, 0.25, size=(16, 32)).astype(np.float32)
        )
        tokens_in[i] = tok

    x_tensor = torch.from_numpy(tokens_in)
    y_tensor = torch.from_numpy(class_id.astype(np.int64))

    class ResidualBlock(nn.Module):
        def __init__(self, dim: int, sink_scale: float = 1.0) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )
            self.sink_scale = sink_scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x + 0.35 * self.mlp(self.norm(x))
            if self.sink_scale != 1.0:
                # Inject a mild register/attention-sink norm spike on token 0
                scale = torch.ones((1, out.shape[1], 1), device=out.device, dtype=out.dtype)
                scale[:, 0, :] = self.sink_scale
                out = out * scale
            return out

    class DemoEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Linear(32, 48)
            self.blocks = nn.Sequential(
                ResidualBlock(48),
                ResidualBlock(48),
                ResidualBlock(48, sink_scale=6.0),
                ResidualBlock(48),
            )
            self.backbone_norm = nn.LayerNorm(48)
            self.projector = nn.Sequential(
                nn.Linear(48, 24),
                nn.BatchNorm1d(24),
                nn.GELU(),
                nn.Linear(24, 3),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem(x)
            h = self.blocks(h)
            h = self.backbone_norm(h).mean(dim=1)
            return self.projector(h)

    model = DemoEncoder()
    classifier = nn.Linear(3, 4)
    # Auxiliary backbone decoder keeps internal blocks rich (like MAE/JEPA/pretrained backbone)
    # while the final projector only optimizes class_id — creating genuine hidden internal signal.
    aux_decoder = nn.Linear(48, 32)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(classifier.parameters()) + list(aux_decoder.parameters()),
        lr=1.2e-2,
        weight_decay=1e-2,
    )
    criterion = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    x_mean_target = x_tensor.mean(dim=1)

    store = RunStore(output_dir, name="demo_bottleneck_encoder")
    store.set_samples(
        n,
        metadata={
            "class_id": class_id.tolist(),
            "nuisance_factor": nuisance.tolist(),
            "angle": angle.tolist(),
        },
        images=images,
    )
    probe = LatentProbe(
        model,
        layers=["stem", "blocks.0", "blocks.1", "blocks.2", "blocks.3", "backbone_norm", "projector.0", "projector.1", "projector.3"],
        pool="mean",
        eval_mode=False,
        capture_tokens=True,
        capture_residuals=True,
    )

    for step in range(0, int(steps) + 1):
        model.train()
        h = model.backbone_norm(model.blocks(model.stem(x_tensor))).mean(dim=1)
        z = model.projector(h)
        logits = classifier(z)
        cls_loss = criterion(logits, y_tensor)
        recon_loss = mse(aux_decoder(h), x_mean_target)
        loss = cls_loss + 2.5 * recon_loss
        if step % int(log_every) == 0 or step == int(steps):
            acc = float((logits.argmax(dim=1) == y_tensor).float().mean().item())
            probe.log_step(
                store,
                step=step,
                batch_or_loader=x_tensor,
                losses_fn=lambda z_out, acts: {
                    "task": criterion(classifier(z_out), y_tensor),
                    "reg": 2.5 * mse(aux_decoder(acts["backbone_norm"].mean(dim=1)), x_mean_target),
                    "task_label": "L_cls",
                    "reg_label": "L_recon",
                },
                scalars={
                    "loss": float(loss.item()),
                    "cls_loss": float(cls_loss.item()),
                    "recon_loss": float(recon_loss.item()),
                    "train_acc": acc,
                },
            )
        if step < int(steps):
            opt.zero_grad()
            loss.backward()
            opt.step()

    return store


def run_regularizer_demo(
    output_dir: str | Path,
    *,
    num_samples: int = 180,
    steps: int = 80,
    log_every: int = 20,
    seed: int = 42,
) -> tuple[RunStore, RunStore]:
    """Train Baseline vs Regularized (+VICReg/SIGReg-style) encoders on the exact same batch."""
    import torch
    import torch.nn as nn

    root = Path(output_dir).expanduser().resolve()
    rng = np.random.default_rng(seed)
    n = int(num_samples)
    class_id = rng.integers(0, 4, size=n)
    nuisance = rng.uniform(-1.0, 1.0, size=n)
    angle = rng.uniform(0.0, 2.0 * np.pi, size=n)

    yy, xx = np.mgrid[-1:1:16j, -1:1:16j]
    palette = np.array(
        [[0.90, 0.30, 0.38], [0.27, 0.68, 0.56], [0.25, 0.52, 0.85], [0.88, 0.68, 0.22]],
        dtype=np.float32,
    )
    images = np.zeros((n, 16, 16, 3), dtype=np.float32)
    x_np = np.zeros((n, 32), dtype=np.float32)
    for i in range(n):
        c = int(class_id[i])
        cx, cy = 0.45 * np.cos(angle[i]), 0.45 * np.sin(angle[i])
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (0.14 + 0.06 * (nuisance[i] + 1.0)))
        images[i] = np.clip(0.12 + 0.08 * (nuisance[i] + 1.0) + blob[:, :, None] * palette[c][None, None, :], 0.0, 1.0)
        x_np[i, c * 4 : (c + 1) * 4] = 1.5
        x_np[i, 16:24] = float(nuisance[i]) * 1.4
        x_np[i, 24:28] = np.cos(angle[i])
        x_np[i, 28:32] = np.sin(angle[i])
        x_np[i] += rng.normal(0.0, 0.25, size=32).astype(np.float32)

    x_tensor = torch.from_numpy(x_np)
    y_tensor = torch.from_numpy(class_id.astype(np.int64))

    class Enc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block_0 = nn.Sequential(nn.Linear(32, 48), nn.LayerNorm(48), nn.GELU())
            self.block_1 = nn.Sequential(nn.Linear(48, 48), nn.LayerNorm(48), nn.GELU())
            self.block_2 = nn.Sequential(nn.Linear(48, 32), nn.LayerNorm(32), nn.GELU())
            self.projector = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h0 = self.block_0(x)
            h1 = h0 + 0.5 * self.block_1(h0)
            h2 = self.block_2(h1)
            return self.projector(h2)

    def sigreg_vicreg_loss(z: torch.Tensor) -> torch.Tensor:
        zc = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        # Variance preservation
        var_loss = torch.relu(1.0 - std).mean()
        # Off-diagonal covariance / decorrelation
        zn = zc / std
        corr = (zn.T @ zn) / float(z.shape[0])
        off = corr - torch.diag(torch.diag(corr))
        cov_loss = (off * off).mean()
        # Marginal Gaussianity (skew -> 0, excess kurtosis -> 0)
        skew = (zn ** 3).mean(dim=0)
        kurt = (zn ** 4).mean(dim=0) - 3.0
        gauss_loss = (skew * skew).mean() + 0.1 * (kurt * kurt).mean()
        return var_loss + 2.0 * cov_loss + 0.5 * gauss_loss

    def train_one(subdir: str, run_name: str, use_reg: bool) -> RunStore:
        torch.manual_seed(seed)
        model = Enc()
        cls_head = nn.Linear(16, 4)
        opt = torch.optim.AdamW(
            list(model.parameters()) + list(cls_head.parameters()),
            lr=1.5e-2,
            weight_decay=1e-2,
        )
        ce = nn.CrossEntropyLoss()
        store = RunStore(root / subdir, name=run_name)
        store.set_samples(
            n,
            metadata={
                "class_id": class_id.tolist(),
                "nuisance_factor": nuisance.tolist(),
                "angle": angle.tolist(),
            },
            images=images,
        )
        probe = LatentProbe(
            model,
            layers=["block_0", "block_1", "block_2", "projector.0", "projector.2"],
            eval_mode=False,
        )
        for step in range(0, int(steps) + 1):
            model.train()
            z = model(x_tensor)
            cls_loss = ce(cls_head(z), y_tensor)
            reg_loss = sigreg_vicreg_loss(z) if use_reg else torch.tensor(0.0)
            loss = cls_loss + (0.8 * reg_loss if use_reg else 0.0)
            if step % int(log_every) == 0 or step == int(steps):
                acc = float((cls_head(z).argmax(dim=1) == y_tensor).float().mean().item())
                probe.log_step(
                    store,
                    step=step,
                    batch_or_loader=x_tensor,
                    scalars={
                        "loss": float(loss.item()),
                        "cls_loss": float(cls_loss.item()),
                        "reg_loss": float(reg_loss.item()),
                        "train_acc": acc,
                    },
                )
            if step < int(steps):
                opt.zero_grad()
                loss.backward()
                opt.step()
        return store

    base_store = train_one("baseline", "baseline_unregularized", use_reg=False)
    reg_store = train_one("regularized", "plus_sigreg_vicreg", use_reg=True)
    return base_store, reg_store


def run_regularizer_benchmark(
    output_dir: str | Path,
    *,
    num_samples: int = 180,
    steps: int = 80,
    log_every: int = 20,
    seed: int = 42,
) -> dict[str, RunStore]:
    """Train 4 identical PyTorch encoders with different regularizers on the same probe batch:
    Baseline (none), +SIGReg (isotropic Gaussian), +SVReg (singular value), and +VICReg (var+cov).
    """
    import torch
    import torch.nn as nn

    root = Path(output_dir).expanduser().resolve()
    rng = np.random.default_rng(seed)
    n = int(num_samples)
    class_id = rng.integers(0, 4, size=n)
    nuisance = rng.uniform(-1.0, 1.0, size=n)
    angle = rng.uniform(0.0, 2.0 * np.pi, size=n)

    yy, xx = np.mgrid[-1:1:16j, -1:1:16j]
    palette = np.array(
        [[0.90, 0.30, 0.38], [0.27, 0.68, 0.56], [0.25, 0.52, 0.85], [0.88, 0.68, 0.22]],
        dtype=np.float32,
    )
    images = np.zeros((n, 16, 16, 3), dtype=np.float32)
    x_np = np.zeros((n, 32), dtype=np.float32)
    for i in range(n):
        c = int(class_id[i])
        cx, cy = 0.45 * np.cos(angle[i]), 0.45 * np.sin(angle[i])
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (0.14 + 0.06 * (nuisance[i] + 1.0)))
        images[i] = np.clip(
            0.12 + 0.08 * (nuisance[i] + 1.0) + blob[:, :, None] * palette[c][None, None, :],
            0.0,
            1.0,
        )
        x_np[i, c * 4 : (c + 1) * 4] = 1.5
        x_np[i, 16:24] = float(nuisance[i]) * 1.4
        x_np[i, 24:28] = np.cos(angle[i])
        x_np[i, 28:32] = np.sin(angle[i])
        x_np[i] += rng.normal(0.0, 0.25, size=32).astype(np.float32)

    x_tensor = torch.from_numpy(x_np)
    y_tensor = torch.from_numpy(class_id.astype(np.int64))

    class RegularizerEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block_0 = nn.Sequential(nn.Linear(32, 48), nn.LayerNorm(48), nn.GELU())
            self.block_1 = nn.Sequential(nn.Linear(48, 48), nn.LayerNorm(48), nn.GELU())
            self.block_2 = nn.Sequential(nn.Linear(48, 32), nn.LayerNorm(32), nn.GELU())
            self.projector = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h0 = self.block_0(x)
            h1 = h0 + 0.5 * self.block_1(h0)
            h2 = self.block_2(h1)
            return self.projector(h2)

    # Fixed random directions for sketched isotropic Gaussian regularizer (SIGReg)
    torch.manual_seed(seed + 100)
    sketch_dirs = torch.randn(16, 48)
    sketch_dirs = sketch_dirs / torch.linalg.norm(sketch_dirs, dim=0, keepdim=True)

    def reg_loss_fn(kind: str, z: torch.Tensor) -> torch.Tensor:
        zc = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        if kind == "none":
            return torch.tensor(0.0, device=z.device)
        if kind == "vicreg":
            var_loss = torch.relu(1.0 - std).mean()
            cov = (zc.T @ zc) / float(z.shape[0])
            off = cov - torch.diag(torch.diag(cov))
            cov_loss = (off * off).mean()
            return 0.6 * var_loss + 1.5 * cov_loss
        if kind == "sigreg":
            # Sketched 1D isotropic Gaussianity (mean=0, var=1, skew=0, excess_kurt=0 along random slices)
            proj = z @ sketch_dirs  # [N, S]
            pm = proj.mean(dim=0)
            pc = proj - pm
            pv = (pc * pc).mean(dim=0)
            pstd = torch.sqrt(pv + 1e-4)
            pn = pc / pstd
            skew = (pn ** 3).mean(dim=0)
            kurt = (pn ** 4).mean(dim=0) - 3.0
            return 0.5 * (pm * pm).mean() + 0.8 * ((pv - 1.0) ** 2).mean() + 0.6 * (skew * skew).mean() + 0.12 * (kurt * kurt).mean()
        if kind == "svreg":
            # Spectral / singular value regularization: flatten & lift singular value spectrum
            s = torch.linalg.svdvals(zc) / float(np.sqrt(z.shape[0]))
            # Maximize log-determinant capacity + match singular values toward unit scale
            return ((s - 1.0) ** 2).mean() - 0.35 * torch.log(s * s + 0.15).mean()
        raise ValueError(f"Unknown regularizer kind: {kind}")

    specs = [
        ("Baseline", "baseline", "none"),
        ("SIGReg", "sigreg", "sigreg"),
        ("SVReg", "svreg", "svreg"),
        ("VICReg", "vicreg", "vicreg"),
    ]
    stores: dict[str, RunStore] = {}
    for label, subdir, kind in specs:
        torch.manual_seed(seed)
        model = RegularizerEncoder()
        cls_head = nn.Linear(16, 4)
        opt = torch.optim.AdamW(
            list(model.parameters()) + list(cls_head.parameters()),
            lr=1.5e-2,
            weight_decay=1e-2,
        )
        ce = nn.CrossEntropyLoss()
        st = RunStore(root / subdir, name=label)
        st.set_samples(
            n,
            metadata={
                "class_id": class_id.tolist(),
                "nuisance_factor": nuisance.tolist(),
                "angle": angle.tolist(),
            },
            images=images,
        )
        probe = LatentProbe(
            model,
            layers=["block_0", "block_1", "block_2", "projector.0", "projector.2"],
            eval_mode=False,
        )
        for step in range(0, int(steps) + 1):
            model.train()
            z = model(x_tensor)
            cls_loss = ce(cls_head(z), y_tensor)
            rloss = reg_loss_fn(kind, z)
            loss = cls_loss + (0.75 * rloss if kind != "none" else 0.0)
            if step % int(log_every) == 0 or step == int(steps):
                acc = float((cls_head(z).argmax(dim=1) == y_tensor).float().mean().item())
                probe.log_step(
                    st,
                    step=step,
                    batch_or_loader=x_tensor,
                    losses_fn=lambda z_out, _k=kind, _lbl=label: {
                        "task": ce(cls_head(z_out), y_tensor),
                        "reg": (0.75 * reg_loss_fn(_k, z_out)) if _k != "none" else torch.tensor(0.0),
                        "task_label": "L_cls",
                        "reg_label": f"L_{_lbl}" if _k != "none" else "No Reg",
                    },
                    scalars={
                        "loss": float(loss.item()),
                        "cls_loss": float(cls_loss.item()),
                        "reg_loss": float(rloss.item()),
                        "train_acc": acc,
                    },
                )
            if step < int(steps):
                opt.zero_grad()
                loss.backward()
                opt.step()
        stores[label] = st

    return stores


def run_paper_trap_demo(
    output_dir: str | Path,
    *,
    num_samples: int = 180,
    steps: int = 80,
    log_every: int = 20,
    seed: int = 42,
) -> dict[str, RunStore]:
    """Reproduce Chen (2026) arXiv:2612.26987 (Theorems 1, 3, 6 & Fig. 2) in PyTorch.

    Stationary two-view process X = (A, B) with independent slow background A (alpha=0.98)
    and faster task B (beta=0.80):
      1) 'LeJEPA + SIGReg'      — two-view alignment + exact SIGReg Eq.(4): Gaussian & full-rank,
                                  yet background A hijacks Z (low h-fraction, fragile under sigma>0).
      2) 'JEPA + SVReg'         — two-view alignment + singular-value spectral regularizer.
      3) 'Fixed-Target (Thm 6)' — adds a fixed future-target head (Thm 6): high h-fraction & robust sigma_50.
    """
    import torch
    import torch.nn as nn

    root = Path(output_dir).expanduser().resolve()
    rng = np.random.default_rng(seed)
    n = int(num_samples)

    # Slow background A (8D Gaussian) and faster task B (4 discrete classes encoded in 8D)
    alpha, beta = 0.98, 0.80
    bg_group = rng.integers(0, 6, size=n)
    bg_centers = rng.normal(0.0, 1.4, size=(6, 8)).astype(np.float32)
    a_t = bg_centers[bg_group] + rng.normal(0.0, 0.55, size=(n, 8)).astype(np.float32)

    task_cls = rng.integers(0, 4, size=n)
    task_proto = np.zeros((4, 8), dtype=np.float32)
    for c in range(4):
        task_proto[c, c * 2 : (c + 1) * 2] = 2.0
    b_t = task_proto[task_cls] + rng.normal(0.0, 0.25, size=(n, 8)).astype(np.float32)

    x_eval_np = np.hstack([a_t, b_t])  # [N, 16]
    x_eval = torch.from_numpy(x_eval_np)

    # Deterministic companion view of the canary batch for Task-vs-Reg gradient diagnostics
    g_eval = np.random.default_rng(seed + 777)
    bg_next = np.where(g_eval.random(n) < alpha, bg_group, g_eval.integers(0, 6, size=n))
    a_t2 = np.where(
        (bg_next == bg_group)[:, None],
        a_t + g_eval.normal(0.0, 0.08, size=(n, 8)).astype(np.float32),
        bg_centers[bg_next] + g_eval.normal(0.0, 0.55, size=(n, 8)).astype(np.float32),
    )
    c_next = np.where(g_eval.random(n) < beta, task_cls, g_eval.integers(0, 4, size=n))
    b_t2 = task_proto[c_next] + g_eval.normal(0.0, 0.25, size=(n, 8)).astype(np.float32)
    x_eval_2 = torch.from_numpy(np.hstack([a_t2, b_t2]))
    y_eval_next = torch.from_numpy(c_next.astype(np.int64))

    # Thumbnail preview encoding bg_group (background color) + task_cls (foreground square position)
    images = np.zeros((n, 16, 16, 3), dtype=np.float32)
    bg_pal = np.array(
        [[0.15, 0.20, 0.35], [0.22, 0.32, 0.22], [0.35, 0.18, 0.22],
         [0.32, 0.28, 0.14], [0.24, 0.18, 0.36], [0.16, 0.30, 0.32]],
        dtype=np.float32,
    )
    fg_pos = [(3, 3), (3, 10), (10, 3), (10, 10)]
    for i in range(n):
        images[i] = bg_pal[bg_group[i]]
        r0, c0 = fg_pos[task_cls[i]]
        images[i, r0 : r0 + 4, c0 : c0 + 4] = [0.95, 0.88, 0.32]

    class TwoViewEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block_0 = nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.GELU())
            self.block_1 = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.GELU())
            self.projector = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h0 = self.block_0(x)
            h1 = h0 + 0.4 * self.block_1(h0)
            return self.projector(h1)

    # Exact Eq. (4) SIGReg grid on [-5, 5]
    j = torch.arange(-8, 9, dtype=torch.float32)
    t_grid = (5.0 / 8.0) * j
    p_grid = torch.exp(-0.5 * t_grid * t_grid)
    w_grid = (5.0 / 8.0) * p_grid
    w_grid[0] *= 0.5
    w_grid[-1] *= 0.5
    torch.manual_seed(seed + 7)
    dirs = torch.randn(8, 32)
    dirs = dirs / (torch.linalg.norm(dirs, dim=0, keepdim=True) + 1e-8)

    def sigreg_eq4(z: torch.Tensor) -> torch.Tensor:
        proj = z @ dirs  # [N, 32]
        phases = t_grid[:, None, None] * proj[None, :, :]
        re = torch.cos(phases).mean(dim=1)
        im = torch.sin(phases).mean(dim=1)
        diff_sq = (re - p_grid[:, None]) ** 2 + im ** 2
        return (z.shape[0] * (w_grid[:, None] * diff_sq).sum(dim=0)).mean()

    def svreg_loss(z: torch.Tensor) -> torch.Tensor:
        zc = z - z.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zc) / float(np.sqrt(z.shape[0]))
        return ((s - 1.0) ** 2).mean() - 0.35 * torch.log(s * s + 0.15).mean()

    def sample_pair(step_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = np.random.default_rng(seed + 1000 + step_idx)
        bg1 = g.integers(0, 6, size=n)
        bg2 = np.where(g.random(n) < alpha, bg1, g.integers(0, 6, size=n))
        a1 = bg_centers[bg1] + g.normal(0.0, 0.55, size=(n, 8)).astype(np.float32)
        keep_a = (bg1 == bg2)[:, None]
        a2 = np.where(keep_a, a1 + g.normal(0.0, 0.08, size=(n, 8)).astype(np.float32),
                      bg_centers[bg2] + g.normal(0.0, 0.55, size=(n, 8)).astype(np.float32))

        c1 = g.integers(0, 4, size=n)
        c2 = np.where(g.random(n) < beta, c1, g.integers(0, 4, size=n))
        b1 = task_proto[c1] + g.normal(0.0, 0.25, size=(n, 8)).astype(np.float32)
        b2 = task_proto[c2] + g.normal(0.0, 0.25, size=(n, 8)).astype(np.float32)
        return (
            torch.from_numpy(np.hstack([a1, b1])),
            torch.from_numpy(np.hstack([a2, b2])),
            torch.from_numpy(c2.astype(np.int64)),
        )

    specs = [
        ("LeJEPA + SIGReg", "lejepa_sigreg", "sigreg"),
        ("JEPA + SVReg", "jepa_svreg", "svreg"),
        ("Fixed-Target (Thm 6)", "fixed_target", "fixed"),
    ]
    stores: dict[str, RunStore] = {}
    for label, subdir, mode in specs:
        torch.manual_seed(seed)
        model = TwoViewEncoder()
        future_head = nn.Linear(8, 4)
        params = list(model.parameters()) + (list(future_head.parameters()) if mode == "fixed" else [])
        opt = torch.optim.AdamW(params, lr=1.5e-2, weight_decay=1e-2)
        ce = nn.CrossEntropyLoss()

        st = RunStore(root / subdir, name=label)
        st.set_samples(
            n,
            metadata={
                "background_A": bg_group.tolist(),
                "task_B": task_cls.tolist(),
                "bg_coord0": np.round(a_t[:, 0], 3).tolist(),
            },
            images=images,
        )
        probe = LatentProbe(model, layers=["block_0", "block_1", "projector.0", "projector.2"], eval_mode=False)

        for step in range(0, int(steps) + 1):
            model.train()
            x1, x2, y_next = sample_pair(step)
            z1, z2 = model(x1), model(x2)
            # Two-view predictive alignment (LeJEPA Eq. 3)
            align_loss = 0.25 * ((z1 - z2) ** 2).mean()
            if mode == "sigreg":
                reg = 0.05 * (0.5 * sigreg_eq4(z1) + 0.5 * sigreg_eq4(z2))
                loss = align_loss + reg
            elif mode == "svreg":
                reg = 0.25 * (0.5 * svreg_loss(z1) + 0.5 * svreg_loss(z2))
                loss = align_loss + reg
            else:
                # Theorem 6 repair: add fixed future-target prediction loss alongside SIGReg
                reg = 0.05 * (0.5 * sigreg_eq4(z1) + 0.5 * sigreg_eq4(z2))
                loss = align_loss + reg + 0.8 * ce(future_head(z1), y_next)

            if step % int(log_every) == 0 or step == int(steps):
                with torch.no_grad():
                    z_eval_2 = model(x_eval_2).detach()

                def _paper_losses(z_out: torch.Tensor, _mode: str = mode, _z2: torch.Tensor = z_eval_2):
                    t_align = 0.25 * ((z_out - _z2) ** 2).mean()
                    if _mode == "sigreg":
                        return {
                            "task": t_align,
                            "reg": 0.05 * sigreg_eq4(z_out),
                            "task_label": "L_align",
                            "reg_label": "L_SIGReg",
                        }
                    if _mode == "svreg":
                        return {
                            "task": t_align,
                            "reg": 0.25 * svreg_loss(z_out),
                            "task_label": "L_align",
                            "reg_label": "L_SVReg",
                        }
                    return {
                        "task": t_align + 0.8 * ce(future_head(z_out), y_eval_next),
                        "reg": 0.05 * sigreg_eq4(z_out),
                        "task_label": "L_align+fut",
                        "reg_label": "L_SIGReg",
                    }

                probe.log_step(
                    st,
                    step=step,
                    batch_or_loader=x_eval,
                    losses_fn=_paper_losses,
                    scalars={
                        "loss": float(loss.item()),
                        "align_loss": float(align_loss.item()),
                        "reg_loss": float(reg.item()),
                    },
                )
            if step < int(steps):
                opt.zero_grad()
                loss.backward()
                opt.step()
        stores[label] = st

    return stores


def run_gradient_war_demo(
    output_dir: str | Path,
    *,
    num_samples: int = 160,
    steps: int = 60,
    log_every: int = 20,
    seed: int = 42,
) -> dict[str, RunStore]:
    """Branched JEPA-style encoder+predictor+projector benchmark contrasting 3 gradient regimes:
      1) 'Balanced (Penetrating)' — orthogonal gradients, healthy backbone penetration.
      2) 'Cosmetic Regularizer'   — bottleneck projector absorbs L_reg; vanishes in backbone.
      3) 'Gradient War (High λ)'  — strong λ directly fights predictive contraction (red nodes).
    """
    import torch
    import torch.nn as nn

    root = Path(output_dir).expanduser().resolve()
    rng = np.random.default_rng(seed)
    n = int(num_samples)
    class_id = rng.integers(0, 4, size=n)
    nuisance = rng.uniform(-1.0, 1.0, size=n)

    x_np = np.zeros((n, 24), dtype=np.float32)
    for i in range(n):
        c = int(class_id[i])
        x_np[i, c * 4 : (c + 1) * 4] = 1.6
        x_np[i, 16:24] = nuisance[i] * 1.1
        x_np[i] += rng.normal(0.0, 0.30, size=24).astype(np.float32)
    x_view1 = torch.from_numpy(x_np)
    x_view2 = torch.from_numpy(x_np + rng.normal(0.0, 0.18, size=x_np.shape).astype(np.float32))
    y_cls = torch.from_numpy(class_id.astype(np.int64))

    class BranchedJEPA(nn.Module):
        def __init__(self, cosmetic: bool = False) -> None:
            super().__init__()
            self.cosmetic = cosmetic
            self.stem = nn.Sequential(nn.Linear(24, 32), nn.LayerNorm(32), nn.GELU())
            self.block_0 = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.GELU())
            self.block_1 = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.GELU())
            # Two parallel branches off backbone output `h1`:
            self.predictor = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 12))
            self.projector = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Linear(24, 12))
            if cosmetic:
                # Tiny gain at projector input mimics near-stop-grad / ill-conditioned whitening head
                with torch.no_grad():
                    self.projector[0].weight.mul_(0.03)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            h_stem = self.stem(x)
            h0 = h_stem + 0.45 * self.block_0(h_stem)
            h1 = h0 + 0.45 * self.block_1(h0)
            p = self.predictor(h1)
            z = self.projector(0.02 * h1 + 0.98 * h1.detach()) if self.cosmetic else self.projector(h1)
            return {"emb": z, "pred": p}

    def svreg_iso(z: torch.Tensor) -> torch.Tensor:
        zc = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
        var_loss = ((std - 1.0) ** 2).mean()
        zn = zc / std
        corr = (zn.T @ zn) / float(z.shape[0])
        off = corr - torch.diag(torch.diag(corr))
        return var_loss + 2.0 * (off * off).mean()

    specs = [
        ("Balanced (Penetrating)", "balanced", False, 1.5),
        ("Cosmetic Regularizer", "cosmetic", True, 1.5),
        ("Gradient War (High λ)", "grad_war", False, 5.5),
    ]
    stores: dict[str, RunStore] = {}
    for label, subdir, is_cosmetic, lam in specs:
        torch.manual_seed(seed)
        model = BranchedJEPA(cosmetic=is_cosmetic)
        cls_head = nn.Linear(12, 4)
        opt = torch.optim.AdamW(
            list(model.parameters()) + list(cls_head.parameters()),
            lr=1.2e-2,
            weight_decay=1e-2,
        )
        ce = nn.CrossEntropyLoss()

        st = RunStore(root / subdir, name=label)
        st.set_samples(
            n,
            metadata={"class_id": class_id.tolist(), "nuisance": nuisance.tolist()},
        )
        probe = LatentProbe(
            model,
            layers=["stem", "block_0", "block_1", "predictor", "projector"],
            eval_mode=False,
        )

        for step in range(0, int(steps) + 1):
            model.train()
            out1 = model(x_view1)
            out2 = model(x_view2)
            # Predictive alignment + classification on predictor branch
            pred_loss = ce(cls_head(out1["pred"]), y_cls) + 0.6 * ((out1["pred"] - out2["pred"].detach()) ** 2).mean()
            # In gradient-war mode, also strongly contract z toward class centroids so L_task directly opposes isotropic expansion!
            if lam > 3.0:
                pred_loss = pred_loss + 1.5 * ((out1["emb"] - out2["emb"].detach()) ** 2).mean() + 0.8 * (out1["emb"] ** 2).mean()
            reg_loss = lam * svreg_iso(out1["emb"])
            total = pred_loss + reg_loss

            if step % int(log_every) == 0 or step == int(steps):
                with torch.no_grad():
                    ref2 = model(x_view2)
                    p2_det = ref2["pred"].detach()
                    z2_det = ref2["emb"].detach()

                def _war_losses(out_d: dict[str, torch.Tensor], _lam=lam, _p2=p2_det, _z2=z2_det):
                    t_loss = ce(cls_head(out_d["pred"]), y_cls) + 0.6 * ((out_d["pred"] - _p2) ** 2).mean()
                    if _lam > 3.0:
                        t_loss = t_loss + 1.5 * ((out_d["emb"] - _z2) ** 2).mean() + 0.8 * (out_d["emb"] ** 2).mean()
                    r_loss = _lam * svreg_iso(out_d["emb"])
                    return {
                        "task": t_loss,
                        "reg": r_loss,
                        "task_label": "L_pred",
                        "reg_label": f"λ={_lam:g}·L_reg",
                    }

                probe.log_step(
                    st,
                    step=step,
                    batch_or_loader=x_view1,
                    losses_fn=_war_losses,
                    scalars={
                        "loss": float(total.item()),
                        "pred_loss": float(pred_loss.item()),
                        "reg_loss": float(reg_loss.item()),
                    },
                )
            if step < int(steps):
                opt.zero_grad()
                total.backward()
                opt.step()
        stores[label] = st

    return stores


def _render_world_frame(
    agent_xy: np.ndarray,
    block_xy: np.ndarray,
    goal_xy: np.ndarray,
    *,
    size: int = 96,
    imagined: bool = False,
) -> np.ndarray:
    """Render a crisp 2D PushT-like synthetic top-down frame [H, W, 3] uint8."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = 16
    img[:, :, 1] = 22
    img[:, :, 2] = 34
    img[::16, :, :] = np.minimum(img[::16, :, :].astype(np.int16) + 10, 255).astype(np.uint8)
    img[:, ::16, :] = np.minimum(img[:, ::16, :].astype(np.int16) + 10, 255).astype(np.uint8)

    def _to_px(pt: np.ndarray) -> tuple[int, int]:
        x = int(np.clip((float(pt[0]) * 0.4 + 0.5) * (size - 16) + 8, 6, size - 7))
        y = int(np.clip((float(pt[1]) * 0.4 + 0.5) * (size - 16) + 8, 6, size - 7))
        return x, y

    yy, xx = np.mgrid[0:size, 0:size]
    gx, gy = _to_px(goal_xy)
    g_ring = np.abs(np.hypot(xx - gx, yy - gy) - 9.0) <= 1.8
    img[g_ring] = (234, 179, 8)

    bx, by = _to_px(block_xy)
    b_box = (np.abs(xx - bx) <= 8) & (np.abs(yy - by) <= 8)
    img[b_box] = (245, 158, 11) if imagined else (56, 189, 248)

    ax, ay = _to_px(agent_xy)
    a_dot = np.hypot(xx - ax, yy - ay) <= 5.5
    img[a_dot] = (251, 146, 60) if imagined else (244, 244, 245)
    return img


def run_world_model_demo(
    output_dir: str | Path,
    *,
    num_episodes: int = 8,
    seq_len: int = 24,
    horizon: int = 10,
    dim: int = 32,
    seed: int = 42,
) -> dict[str, RunStore]:
    """Generate a complete 2-model World-Model benchmark (Encoder taps + Dynamics + Generic Planner)."""
    from latentlab.adapters.planners import CEMLogger, FlowLogger
    from latentlab.experiment import open_experiment

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    E, T, H, D = int(num_episodes), int(seq_len), int(horizon), int(dim)
    agent_xy = np.zeros((E, T, 2), dtype=np.float32)
    block_xy = np.zeros((E, T, 2), dtype=np.float32)
    actions = rng.normal(0.0, 0.14, size=(E, T, 2)).astype(np.float32)
    goals = rng.uniform(-0.8, 0.8, size=(E, 2)).astype(np.float32)
    for e in range(E):
        agent_xy[e, 0] = rng.uniform(-0.9, 0.9, size=2)
        block_xy[e, 0] = rng.uniform(-0.6, 0.6, size=2)
        for t in range(1, T):
            to_goal = goals[e] - block_xy[e, t - 1]
            act = 0.15 * to_goal + rng.normal(0.0, 0.08, size=2)
            actions[e, t - 1] = np.clip(act, -0.35, 0.35)
            agent_xy[e, t] = np.clip(agent_xy[e, t - 1] + actions[e, t - 1], -1.1, 1.1)
            block_xy[e, t] = np.clip(
                block_xy[e, t - 1] + 0.55 * actions[e, t - 1] + rng.normal(0, 0.02, size=2),
                -1.1,
                1.1,
            )

    state_4d = np.concatenate([agent_xy, block_xy], axis=-1)
    flat_state = state_4d.reshape(E * T, 4)
    flat_ep = np.repeat(np.arange(E, dtype=np.int64), T)
    flat_t = np.tile(np.arange(T, dtype=np.int64), E)
    nuisance = rng.normal(0.0, 1.0, size=(E * T, 4)).astype(np.float32)

    flat_imgs = np.stack(
        [
            _render_world_frame(agent_xy[e, t], block_xy[e, t], goals[e], size=64)
            for e in range(E)
            for t in range(T)
        ],
        axis=0,
    )

    Q_state, _ = np.linalg.qr(rng.normal(size=(D, D)))
    Q_state = Q_state.astype(np.float32)
    W_s = Q_state[:, :4]
    W_n = Q_state[:, 4:8]

    stores: dict[str, RunStore] = {}
    configs = [
        ("WM-Baseline", "wm_baseline", 0.38, 0.24, 0.04, 0.45),
        ("WM-SVReg", "wm_svreg", 0.96, 0.055, 0.34, 0.92),
    ]

    for label, slug, proj_keep, drift_rate, act_gain, val_cal in configs:
        exp = open_experiment(out_root / slug, name=label)
        for step_id, progress in ((0, 0.35), (100, 1.0)):
            noise_scale = 0.25 if step_id == 0 else 0.06
            h0 = flat_state @ W_s.T + 0.7 * (nuisance @ W_n.T) + rng.normal(0, 0.18, size=(E * T, D))
            h1 = 1.15 * (flat_state @ W_s.T) + 0.45 * (nuisance @ W_n.T) + rng.normal(0, 0.12, size=(E * T, D))
            h2 = 1.3 * (flat_state @ W_s.T) + 0.2 * (nuisance @ W_n.T) + rng.normal(0, 0.09, size=(E * T, D))
            pre_proj = 1.45 * (flat_state @ W_s.T) + 0.12 * (nuisance @ W_n.T) + rng.normal(0, noise_scale, size=(E * T, D))
            s_scaled = flat_state.copy()
            s_scaled[:, 2:] *= proj_keep if step_id > 0 else 0.5
            cone = (0.85 if slug == "wm_baseline" else 0.05) * np.ones((1, D), dtype=np.float32)
            post_proj = (
                1.4 * (s_scaled @ W_s.T)
                + cone
                + rng.normal(0, noise_scale + (0.14 * (1.0 - proj_keep)), size=(E * T, D))
            )
            exp.log_representations(
                step=step_id,
                taps={
                    "vit.0": h0.astype(np.float32),
                    "vit.1": h1.astype(np.float32),
                    "vit.2": h2.astype(np.float32),
                    "pre_proj": pre_proj.astype(np.float32),
                    "post_proj": post_proj.astype(np.float32),
                },
                roles={"backbone": "pre_proj", "latent": "post_proj"},
                metadata={
                    "episode": flat_ep.tolist(),
                    "t": flat_t.tolist(),
                    "agent_xy": agent_xy.reshape(E * T, 2).tolist(),
                    "block_xy": block_xy.reshape(E * T, 2).tolist(),
                    "class_id": (flat_ep % 4).tolist(),
                }
                if step_id == 0
                else None,
                images=flat_imgs if step_id == 0 else None,
                scalars={"loss": float(1.1 - 0.65 * progress * proj_keep)},
                compute="eager",
            )

        z_real = (1.4 * (state_4d @ W_s.T)).astype(np.float32)
        z_pred = np.zeros((E, T, H, D), dtype=np.float32)
        z_cf = np.zeros((E, T, 4, H, D), dtype=np.float32)
        for e in range(E):
            for t in range(T):
                cur = z_real[e, t].copy()
                shrink = 0.90 if slug == "wm_baseline" else 0.992
                for h_i in range(H):
                    t_tgt = min(T - 1, t + h_i + 1)
                    true_next = z_real[e, t_tgt]
                    err_std = drift_rate * np.sqrt(h_i + 1)
                    cur = shrink * (0.85 * true_next + 0.15 * cur) + rng.normal(0, err_std, size=D).astype(np.float32)
                    z_pred[e, t, h_i] = cur
                    for k_i in range(4):
                        cf_dir = rng.normal(0, 1.0, size=4).astype(np.float32)
                        cf_delta = act_gain * (h_i + 1) * 0.22 * (cf_dir @ W_s.T)
                        z_cf[e, t, k_i, h_i] = cur + cf_delta
        exp.log_rollouts(
            step=100,
            z_real=z_real,
            z_pred=z_pred,
            actions=actions,
            z_counterfactual=z_cf,
            states={"agent_xy": agent_xy, "block_xy": block_xy},
            episode_ids=np.arange(E, dtype=np.int64),
            task="pusht_world",
            compute="eager",
        )

        for ep_i in range(min(4, E)):
            goal_state = np.concatenate([goals[ep_i], goals[ep_i]]).astype(np.float32)
            z_goal = (1.4 * (goal_state @ W_s.T)).astype(np.float32)
            for planner_id, planner_lbl in (("cem", "CEM 300x30"), ("flow_v", "Flow + Value")):
                is_good = (slug == "wm_svreg" and planner_id == "flow_v") or (ep_i % 2 == 0 and slug == "wm_svreg")
                with exp.episode(
                    task="pusht_world",
                    episode_id=ep_i,
                    planner=planner_id,
                    planner_label=planner_lbl,
                    benchmark="pusht_eval",
                    success=bool(is_good),
                    total_return=float(1.0 if is_good else -0.4),
                ) as ep_rec:
                    p_log = CEMLogger(ep_rec) if planner_id == "cem" else FlowLogger(ep_rec)
                    for t in range(min(18, T)):
                        zr = z_real[ep_i, t]
                        zi = z_pred[ep_i, max(0, t - 1), 0] if t > 0 else zr
                        obs_im = _render_world_frame(agent_xy[ep_i, t], block_xy[ep_i, t], goals[ep_i])
                        imag_block = block_xy[ep_i, t] + rng.normal(0, 0.08 if slug == "wm_svreg" else 0.25, size=2)
                        imag_im = _render_world_frame(agent_xy[ep_i, t], imag_block, goals[ep_i], imagined=True)
                        val_t = float(-np.linalg.norm(zr - z_goal))
                        if t % 3 == 0:
                            K, Hc = 8, 5
                            cands = np.zeros((K, Hc, D), dtype=np.float32)
                            for k_i in range(K):
                                step_dir = (z_goal - zr) * (0.14 if k_i == 0 else rng.uniform(-0.05, 0.16))
                                noise_k = rng.normal(0, 0.12, size=D).astype(np.float32)
                                for hc in range(Hc):
                                    cands[k_i, hc] = zr + (hc + 1) * (step_dir + noise_k * 0.45)
                            true_dists = np.linalg.norm(cands[:, -1, :] - z_goal[None, :], axis=1)
                            noise_v = rng.normal(0, 0.08 if val_cal > 0.8 else 1.8, size=K)
                            vals = -true_dists + noise_v
                            chosen = int(np.argmax(vals))
                            if planner_id == "cem":
                                p_log.record_cem(
                                    t,
                                    z_real=zr,
                                    candidates_z=cands,
                                    costs=-vals,
                                    chosen_idx=chosen,
                                    elite_std=float(0.08 if is_good else 0.28),
                                    wm_calls=300 * 5,
                                    z_goal=z_goal,
                                    z_imag=zi,
                                    action=actions[ep_i, t],
                                    value=val_t,
                                    obs_image=obs_im,
                                    imagined_image=imag_im,
                                )
                            else:
                                p_log.record_flow(
                                    t,
                                    z_real=zr,
                                    candidates_z=cands,
                                    values=vals,
                                    chosen_idx=chosen,
                                    mode0_idx=0,
                                    delta_j=float(vals[chosen] - vals[0]),
                                    z_goal=z_goal,
                                    z_imag=zi,
                                    action=actions[ep_i, t],
                                    value=val_t,
                                    obs_image=obs_im,
                                    imagined_image=imag_im,
                                )
                        else:
                            p_log.record_step(
                                t,
                                z_real=zr,
                                z_goal=z_goal,
                                z_imag=zi,
                                action=actions[ep_i, t],
                                value=val_t,
                                obs_image=obs_im,
                                imagined_image=imag_im,
                            )
        exp.compute_attribution()
        stores[label] = exp.store

    return stores

