from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from latentlab.probe import LatentProbe, discover_layers
from latentlab.store import RunStore


def test_probe_handles_mlp_cnn_and_transformer_without_hardcoded_names():
    torch.manual_seed(0)

    # 1. Plain MLP
    mlp = nn.Sequential(nn.Linear(12, 24), nn.ReLU(), nn.Linear(24, 16), nn.ReLU(), nn.Linear(16, 6))
    p_mlp = LatentProbe(mlp, layers="auto")
    res_mlp = p_mlp.capture(torch.randn(20, 12))
    assert len(res_mlp.layers) >= 3
    assert res_mlp.activations[res_mlp.layers[-1]].shape == (20, 6)

    # 2. CNN with BatchNorm2d [B, C, H, W]
    class TinyCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
            self.stage2 = nn.Sequential(nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.ReLU())
            self.head = nn.Linear(12, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stage2(self.stage1(x))
            return self.head(h.mean(dim=(2, 3)))

    cnn = TinyCNN()
    p_cnn = LatentProbe(cnn, layers="auto", include_norms=True)
    res_cnn = p_cnn.capture(torch.randn(16, 3, 8, 8))
    assert "stage1.1" in res_cnn.layers
    assert "stage2.1" in res_cnn.layers
    assert res_cnn.hook_stats["stage2.1"]["shape_kind"] == "spatial_2d"
    assert res_cnn.hook_stats["stage2.1"]["spatial_grid"] == [4, 4]
    assert res_cnn.token_maps["stage2.1"].shape == (16, 16)
    assert "bn_var_ratio" in res_cnn.hook_stats["stage1.1"]

    # 3. Sequence / Transformer-like [B, T, D] with token sink spike
    class TokenBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x + 0.2 * self.lin(x)
            scale = torch.ones((1, y.shape[1], 1))
            scale[:, 0, :] = 9.0
            return y * scale

    class TinySeqEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([TokenBlock(), TokenBlock()])
            self.proj = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.blocks:
                x = b(x)
            return self.proj(x.mean(dim=1))

    seq_enc = TinySeqEncoder()
    p_seq = LatentProbe(seq_enc, layers="auto", pool="mean")
    res_seq = p_seq.capture(torch.randn(18, 10, 16))
    assert "blocks.0" in res_seq.layers
    assert res_seq.hook_stats["blocks.0"]["token_norm_max_ratio"] > 5.0
    assert res_seq.hook_stats["blocks.0"]["residual_update_ratio"] > 0.0
    assert res_seq.token_maps["blocks.0"].shape == (18, 10)


def test_probe_preserves_training_state_and_logs_multistep_run(tmp_path):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 4))
    model.train()
    x = torch.randn(32, 10)
    # Create an active gradient on model weights before probing
    loss = model(x).pow(2).mean()
    loss.backward()
    grad_before = model[0].weight.grad.clone()

    store = RunStore(tmp_path / "run", name="train_test")
    probe = LatentProbe(model, layers=["0", "2"], eval_mode=True)
    probe.log_step(store, step=0, batch_or_loader=x, scalars={"loss": float(loss.item())})
    probe.log_step(store, step=10, batch_or_loader=x, scalars={"loss": 0.42})

    # Model training mode and existing gradients must be completely untouched
    assert model.training is True
    assert torch.allclose(model[0].weight.grad, grad_before)

    assert store.list_steps() == [0, 10]
    evo = store.training_evolution()
    assert evo["steps"] == [0, 10]
    assert len(evo["metrics"]["effective_rank"]) == 2
    assert evo["scalars"]["loss"][1] == pytest.approx(0.42)


def test_numpy_only_runstore_without_torch(tmp_path):
    rng = np.random.default_rng(7)
    store = RunStore(tmp_path / "np_run", name="jax_or_numpy")
    n = 36
    store.set_samples(
        n,
        metadata={"group": [i % 3 for i in range(n)], "score": rng.uniform(0, 1, n).tolist()},
        texts=[f"sample text {i}" for i in range(n)],
        images=rng.integers(0, 255, size=(n, 16, 16, 3), dtype=np.uint8),
    )
    a1 = rng.normal(size=(n, 16)).astype(np.float32)
    a2 = a1[:, :6] @ rng.normal(size=(6, 4)).astype(np.float32)
    summary = store.log_step(0, {"backbone": a1, "head": a2}, scalars={"val_loss": 0.15})

    assert summary["layers"] == ["backbone", "head"]
    assert summary["ref_layer"] == "head"
    assert store.thumb_path(0) is not None
    loaded = store.load_activations(0)
    assert loaded["backbone"].shape == (n, 16)
    assert np.allclose(loaded["head"], a2)


def test_probe_captures_branched_dag_and_noninvasive_gradients(tmp_path):
    torch.manual_seed(5)

    class BranchedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Linear(12, 16)
            self.block_0 = nn.Sequential(nn.Linear(16, 16), nn.GELU())
            self.predictor = nn.Linear(16, 6)
            self.projector = nn.Linear(16, 6)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            h_s = self.stem(x)
            h0 = h_s + 0.5 * self.block_0(h_s)
            return {"pred": self.predictor(h0), "emb": self.projector(h0)}

    model = BranchedModel()
    x = torch.randn(24, 12)
    # Seed existing parameter gradients to verify losses_fn capture does NOT mutate .grad
    pre_loss = model(x)["pred"].pow(2).mean()
    pre_loss.backward()
    grad_before = model.stem.weight.grad.clone()

    probe = LatentProbe(model, layers=["stem", "block_0", "predictor", "projector"], eval_mode=False)
    store = RunStore(tmp_path / "branched", name="branched_jepa")
    summary = probe.log_step(
        store,
        step=0,
        batch_or_loader=x,
        losses_fn=lambda out: {
            "task": out["pred"].pow(2).mean(),
            "reg": (out["emb"].pow(2) - 1.0).pow(2).mean(),
            "task_label": "L_pred",
            "reg_label": "L_reg",
        },
    )

    # Parameter .grad must remain completely untouched
    assert torch.allclose(model.stem.weight.grad, grad_before)

    # Topology captures skip (stem -> predictor / projector) + separate loss terminals
    edges = {(e["source"], e["target"], e["kind"]) for e in summary["graph"]["edges"]}
    assert ("block_0", "predictor", "flow") in edges
    assert ("block_0", "projector", "flow") in edges
    assert ("predictor", "__loss_task__", "loss_task") in edges
    assert ("projector", "__loss_reg__", "loss_reg") in edges
    assert ("predictor", "projector", "flow") not in edges

    # Gradients captured on shared backbone while separate branches stay cleanly separated
    grads = summary["gradients"]
    assert grads["stem"]["grad_cosine"] is not None
    assert grads["predictor"]["task_grad_norm"] > 0.0
    assert grads["predictor"]["reg_grad_norm"] == 0.0
    assert grads["projector"]["reg_grad_norm"] > 0.0
    assert grads["projector"]["task_grad_norm"] == 0.0


def test_probe_captures_pre_bn_std_inside_container_and_vector_metadata(tmp_path):
    torch.manual_seed(9)

    class CollapsedPreBNProjector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(8, 12)
            # Container MLP whose inner Linear shrinks activations to ~1e-3 before BatchNorm1d masks it!
            lin_collapse = nn.Linear(12, 8)
            with torch.no_grad():
                lin_collapse.weight.mul_(1e-4)
                lin_collapse.bias.fill_(2.0)
            self.projector = nn.Sequential(lin_collapse, nn.BatchNorm1d(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.projector(self.encoder(x))

    model = CollapsedPreBNProjector()
    model.train()
    x = torch.randn(64, 8)
    agent_xy = [[float(i) / 64.0, float(64 - i) / 64.0] for i in range(64)]

    probe = LatentProbe(model, layers=["encoder", "projector"], eval_mode=False)
    store = RunStore(tmp_path / "pre_bn_run", name="pre_bn_test")
    summary = probe.log_step(
        store,
        step=0,
        batch_or_loader=x,
        metadata={"agent_xy": agent_xy},
        scalars={"norm_pred_mse": 0.42, "rollout_mse_h5": 0.91},
    )

    hs_proj = summary["hook_stats"]["projector"]
    assert hs_proj["pre_bn_std_median"] is not None
    assert hs_proj["pre_bn_std_median"] < 0.01
    assert hs_proj["pre_bn_dead_frac"] > 0.9
    assert any(a["kind"] == "pre_bn_collapse" for a in summary["anomalies"])

    # Vector metadata preserved as numeric lists (not stringified!)
    meta = store.read_meta()
    assert isinstance(meta["metadata"]["agent_xy"][0], list)
    assert len(meta["metadata"]["agent_xy"][0]) == 2

    # Outcome-first report ordering: better rollout run ranks ahead of worse run
    from latentlab.report import ReportRunInput, build_report

    store_good = RunStore(tmp_path / "good_run", name="good")
    probe.log_step(
        store_good,
        step=100,
        batch_or_loader=x,
        metadata={"agent_xy": agent_xy},
        scalars={"norm_pred_mse": 0.12, "rollout_mse_h5": 0.25},
    )
    store_bad = RunStore(tmp_path / "bad_run", name="bad")
    probe.log_step(
        store_bad,
        step=100,
        batch_or_loader=x,
        metadata={"agent_xy": agent_xy},
        scalars={"norm_pred_mse": 0.65, "rollout_mse_h5": 1.40},
    )
    rep = build_report(
        [
            ReportRunInput(id="bad", label="Bad Model", store=store_bad),
            ReportRunInput(id="good", label="Good Model", store=store_good),
            ReportRunInput(id="s0", label="Init", store=store, step=0),
        ],
        probe_targets=["agent_xy"],
        compute_bootstrap=True,
    )
    assert [r["id"] for r in rep["runs"]] == ["good", "bad", "s0"]
    assert "Ref. Gaussiana N(0,I)" in rep["markdown"]
    assert "Resultados primero" in rep["markdown"]


def test_concurrent_log_step_and_set_masks_do_not_lose_updates(tmp_path, monkeypatch):
    import threading

    import latentlab.store as store_mod

    rng = np.random.default_rng(11)
    n = 24
    store = RunStore(tmp_path / "interleaved", name="interleaved")
    store.set_samples(n, metadata={"episode": [i % 2 for i in range(n)]})
    mask = rng.uniform(0.0, 1.0, size=(n, 8, 8)).astype(np.float32)
    activations = {"block": rng.normal(size=(n, 8)).astype(np.float32)}

    entered = threading.Event()
    release = threading.Event()
    real_geom = store_mod.layer_geometry
    calls = {"count": 0}
    calls_lock = threading.Lock()

    def slow_geom(*args, **kwargs):
        with calls_lock:
            first = calls["count"] == 0
            calls["count"] += 1
        if first:
            entered.set()
            assert release.wait(timeout=10)
        return real_geom(*args, **kwargs)

    monkeypatch.setattr(store_mod, "layer_geometry", slow_geom)

    errors: list[BaseException] = []

    def run_step() -> None:
        try:
            store.log_step(0, activations)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    thread = threading.Thread(target=run_step)
    thread.start()
    assert entered.wait(timeout=10)
    # Interleave set_masks while log_step is still computing metrics
    store.set_masks({"agent": mask})
    release.set()
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert not errors

    meta = store.read_meta()
    assert meta["steps"] == [0]
    assert meta["masks"] == ["agent"]
    assert set(store.load_masks()) == {"agent"}


def test_concurrent_log_step_threads_preserve_all_steps(tmp_path, monkeypatch):
    import threading

    import latentlab.store as store_mod

    rng = np.random.default_rng(13)
    n = 24
    store = RunStore(tmp_path / "two_writers", name="two_writers")
    store.set_samples(n)

    barrier = threading.Barrier(2)
    real_geom = store_mod.layer_geometry
    tls = threading.local()

    def synced_geom(*args, **kwargs):
        if not getattr(tls, "synced", False):
            tls.synced = True
            barrier.wait(timeout=10)
        return real_geom(*args, **kwargs)

    monkeypatch.setattr(store_mod, "layer_geometry", synced_geom)

    errors: list[BaseException] = []

    def run_step(step: int) -> None:
        try:
            store.log_step(
                step,
                {"layer": rng.normal(size=(n, 8)).astype(np.float32)},
                scalars={"loss": float(step)},
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=run_step, args=(s,)) for s in (0, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive()
    assert not errors

    meta = store.read_meta()
    assert meta["steps"] == [0, 5]
    assert store.training_evolution()["steps"] == [0, 5]


def test_set_samples_writes_thumbnails_without_tmp_leftovers(tmp_path):
    rng = np.random.default_rng(3)
    store = RunStore(tmp_path / "thumbs", name="thumbs")
    n = 5
    images = rng.integers(0, 255, size=(n, 20, 20, 3), dtype=np.uint8)
    store.set_samples(n, images=images)

    files = sorted(p.name for p in store.thumbs_dir.iterdir())
    assert files == [f"{idx:06d}.jpg" for idx in range(n)]
    assert not any(".tmp" in name for name in files)
    thumbs = store.load_thumbnails()
    assert thumbs is not None
    assert thumbs.shape[0] == n


def test_training_evolution_skips_missing_and_corrupt_summaries(tmp_path):
    rng = np.random.default_rng(17)
    n = 24
    store = RunStore(tmp_path / "evolution", name="evolution")
    store.set_samples(n)
    for step in (0, 2, 4):
        store.log_step(
            step,
            {"layer": rng.normal(size=(n, 8)).astype(np.float32)},
            scalars={"loss": 1.0 - step / 10.0},
        )

    (store._step_dir(2) / "summary.json").unlink()
    (store._step_dir(4) / "summary.json").write_text("{not valid json", encoding="utf-8")

    evo = store.training_evolution()
    assert evo["steps"] == [0]
    assert evo["skipped_steps"] == [2, 4]
    assert len(evo["metrics"]["effective_rank"]) == 1
    assert evo["scalars"]["loss"] == [pytest.approx(1.0)]

    # With no valid summaries left, return the empty structure plus skipped steps
    (store._step_dir(0) / "summary.json").unlink()
    evo_empty = store.training_evolution()
    assert evo_empty["steps"] == []
    assert evo_empty["layers"] == []
    assert evo_empty["metrics"] == {}
    assert evo_empty["scalars"] == {}
    assert evo_empty["skipped_steps"] == [0, 2, 4]


def test_log_step_without_prior_set_samples_persists_num_samples(tmp_path):
    rng = np.random.default_rng(29)
    n = 16
    store = RunStore(tmp_path / "no_set_samples", name="no_set_samples")
    store.log_step(0, {"layer": rng.normal(size=(n, 6)).astype(np.float32)})
    meta = store.read_meta()
    assert meta["num_samples"] == n
    assert meta["steps"] == [0]


