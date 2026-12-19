"""Token-level (spatial) probes, attention diagnostics, masks and their report section."""
from __future__ import annotations

import json

import numpy as np
import pytest

from latentlab.cli import build_parser
from latentlab.masks import masks_from_boxes, masks_from_colors, masks_from_points
from latentlab.report import ReportRunInput, build_report
from latentlab.spatial import (
    attention_head_stats,
    cls_attention_on_masks,
    infer_token_layout,
    masks_to_grid,
    reduce_tokens_pca,
    spatial_probe_layer,
)
from latentlab.store import RunStore


# ---------------------------------------------------------------- layout / PCA


@pytest.mark.parametrize(
    "t, prefix, grid",
    [(65, 1, [8, 8]), (64, 0, [8, 8]), (197, 1, [14, 14]), (261, 5, [16, 16])],
)
def test_infer_token_layout(t, prefix, grid):
    lay = infer_token_layout(t)
    assert lay["num_prefix"] == prefix and lay["grid"] == grid and lay["kind"] == "grid"


def test_declared_and_sequence_layouts():
    lay = infer_token_layout(1 + 6 * 8, grid=[6, 8])
    assert lay["num_prefix"] == 1 and lay["grid"] == [6, 8] and lay["declared"]
    with pytest.raises(ValueError):
        infer_token_layout(50, grid=[6, 8], num_prefix=0)
    assert infer_token_layout(37 * 3)["kind"] == "sequence"


def test_reduce_tokens_pca_shapes():
    rng = np.random.default_rng(0)
    toks = rng.normal(size=(20, 17, 12))
    red = reduce_tokens_pca(toks, n_components=5)
    assert red["coeffs"].shape == (20, 17, 5) and red["coeffs"].dtype == np.float16
    assert 0 < red["explained_variance"] <= 1


# ---------------------------------------------------------------- spatial probe


def _object_scene(n_ep=40, frames=6, grid=6, k=8, seed=0):
    """Patch tokens mark where an object is; the pooled readout (mean token) is position-blind."""
    rng = np.random.default_rng(seed)
    n = n_ep * frames
    episodes = np.repeat(np.arange(n_ep), frames)
    pos = rng.uniform(0, 1, size=(n, 2))
    base = rng.normal(size=(1, 1 + grid * grid, k)) * 0.1
    toks = np.repeat(base, n, axis=0) + 0.05 * rng.normal(size=(n, 1 + grid * grid, k))
    obj = rng.normal(size=k)
    for i in range(n):
        gy, gx = int(pos[i, 1] * grid * 0.999), int(pos[i, 0] * grid * 0.999)
        toks[i, 1 + gy * grid + gx] += obj
    toks[:, 0] = toks[:, 1:].mean(axis=1)  # CLS = mean of patches
    return toks, pos, episodes


def test_spatial_probe_finds_information_the_pooled_readout_misses():
    toks, pos, episodes = _object_scene()
    lay = infer_token_layout(toks.shape[1])
    res = spatial_probe_layer(toks, pos.tolist(), lay, groups=episodes, grid_cells=3, n_boot=200)
    grid = res["readouts"]["grid"]["linear_score"]
    pooled = res["readouts"]["pooled"]["linear_score"]
    assert grid > 0.4 and pooled < 0.1
    gap = res["grid_minus_pooled"]
    assert gap["ci_low"] > 0 and gap["diff"] > 0.3


# ---------------------------------------------------------------- attention


def test_attention_head_stats_entropy_prefix_and_distance():
    n, t = 6, 1 + 16
    lay = infer_token_layout(t)
    uniform = np.full((n, 1, t, t), 1.0 / t)
    selfish = np.zeros((n, 1, t, t))
    selfish[:, 0, np.arange(t), np.arange(t)] = 1.0
    to_cls = np.zeros((n, 1, t, t))
    to_cls[:, 0, :, 0] = 1.0
    st_u = attention_head_stats(uniform, lay)
    st_s = attention_head_stats(selfish, lay)
    st_c = attention_head_stats(to_cls, lay)
    assert st_u["entropy_norm"][0] == pytest.approx(1.0, abs=1e-6)
    assert st_s["entropy_norm"][0] < 0.01
    assert st_s["mean_distance"][0] == pytest.approx(0.0, abs=1e-9)
    assert st_c["prefix_mass"][0] == pytest.approx(1.0)
    both = np.concatenate([uniform, uniform], axis=1)
    assert attention_head_stats(both, lay)["redundancy"] == pytest.approx(1.0, abs=1e-4)


def test_cls_attention_enrichment_on_masks():
    rng = np.random.default_rng(1)
    n, g = 60, 4
    lay = infer_token_layout(1 + g * g)
    masks = np.zeros((n, 16, 16), dtype=bool)
    cells = rng.integers(0, g * g, size=n)
    for i, c in enumerate(cells):
        r, q = divmod(int(c), g)
        masks[i, r * 4 : (r + 1) * 4, q * 4 : (q + 1) * 4] = True
    attn = np.full((n, 2, 1 + g * g), 1e-3)
    attn[np.arange(n), 0, 1 + cells] = 1.0  # head 0 looks at the object
    attn[:, 1, 1:] = 1.0  # head 1 uniform over patches
    attn /= attn.sum(-1, keepdims=True)
    res = cls_attention_on_masks(attn, {"obj": masks}, lay, groups=np.repeat(np.arange(20), 3), n_boot=100)
    obj = res["objects"]["obj"]
    assert obj["best_head"] == 0 and obj["enrichment"][0] > 10
    assert obj["enrichment"][1] == pytest.approx(1.0, abs=0.05)
    assert obj["enrichment_ci_low"][0] > 5


def test_masks_helpers_and_grid_downsampling():
    imgs = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    imgs[0, :4, :4] = (255, 0, 0)
    m = masks_from_colors(imgs, {"red": (255, 0, 0)}, tol=10)["red"]
    assert m[0].sum() == 16 and m[1].sum() == 0
    grid = masks_to_grid(m, [2, 2])
    assert grid[0, 0, 0] == pytest.approx(1.0) and grid[0, 1, 1] == pytest.approx(0.0)
    disc = masks_from_points(np.array([[0.5, 0.5]]), (16, 16), radius=0.2)
    assert disc.shape == (1, 16, 16) and disc[0, 8, 8]
    box = masks_from_boxes(np.array([[0, 0, 0.5, 0.5]]), (8, 8))
    assert box[0].sum() == 16


# ---------------------------------------------------------------- attention capture (torch)


def test_attention_capture_matches_reference_mha():
    torch = pytest.importorskip("torch")
    from latentlab.attention import compute_attention

    mha = torch.nn.MultiheadAttention(16, 4, batch_first=True).eval()
    x = torch.randn(2, 7, 16)
    ref = mha(x, x, x, need_weights=True, average_attn_weights=False)[1]
    got = compute_attention(mha, "mha", (x, x, x), {}, torch)
    assert torch.allclose(got, ref, atol=1e-5)


def test_attention_capture_old_hf_style_query_key_module():
    torch = pytest.importorskip("torch")
    from latentlab.attention import attention_kind, compute_attention

    class OldSelfAttention(torch.nn.Module):
        def __init__(self, d=12, h=3):
            super().__init__()
            self.num_attention_heads, self.attention_head_size = h, d // h
            self.query, self.key, self.value = (torch.nn.Linear(d, d) for _ in range(3))

        def forward(self, x):
            b, t, d = x.shape
            q = self.query(x).view(b, t, self.num_attention_heads, -1).transpose(1, 2)
            k = self.key(x).view(b, t, self.num_attention_heads, -1).transpose(1, 2)
            self.last = torch.softmax(q @ k.transpose(-1, -2) / self.attention_head_size**0.5, -1)
            return x

    mod = OldSelfAttention()
    x = torch.randn(3, 5, 12)
    mod(x)
    assert attention_kind(mod, torch) == "hf"
    assert torch.allclose(compute_attention(mod, "hf", (x,), {}, torch), mod.last, atol=1e-6)


def test_latentprobe_captures_tokens_and_attention_hf_vit(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.ViTConfig(
        image_size=32, patch_size=8, hidden_size=24, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=48,
    )
    model = transformers.ViTModel(cfg).eval()
    names = dict(model.named_modules())
    blocks = [n for n in names if n.endswith(".0") or n.endswith(".1")]
    blocks = [n for n in blocks if type(names[n]).__name__ == "ViTLayer"]
    if not blocks:
        pytest.skip("unexpected transformers ViT layout")
    from latentlab import LatentProbe

    probe = LatentProbe(
        model, layers=blocks, pool="cls", capture_token_layers="auto", capture_attention=True,
        eval_mode=True, capture_output=False,
    )
    store = RunStore(tmp_path / "vit", name="vit")
    x = torch.randn(10, 3, 32, 32)
    summary = probe.log_step(store, 0, x, forward_fn=lambda m, b: m(pixel_values=b))
    assert set(summary["token_layers"]) == set(blocks)
    assert summary["token_layers"][blocks[0]]["layout"]["grid"] == [4, 4]
    att = summary["attention_layers"][blocks[0]]
    assert att["head_stats"]["num_heads"] == 2
    assert store.load_attention_query0(0, blocks[0]).shape == (10, 2, 17)
    assert store.load_tokens(0, blocks[0]).shape[:2] == (10, 17)


# ---------------------------------------------------------------- store + report


def test_store_masks_roundtrip_and_cnn_tokens(tmp_path):
    rng = np.random.default_rng(2)
    st = RunStore(tmp_path / "r", name="r")
    st.set_samples(6)
    st.set_masks({"a": rng.uniform(size=(6, 8, 8)) > 0.5})
    assert set(st.load_masks()) == {"a"}
    fmap = rng.normal(size=(6, 5, 3, 4)).astype(np.float32)  # [N, C, H, W]
    summ = st.log_step(0, {"conv": fmap.mean(axis=(2, 3))}, tokens={"conv": fmap})
    lay = summ["token_layers"]["conv"]["layout"]
    assert lay["grid"] == [3, 4] and lay["num_prefix"] == 0
    assert st.load_tokens(0, "conv").shape == (6, 12, 5)


def _scene_store(root, name, seed=0):
    rng = np.random.default_rng(seed)
    toks, pos, episodes = _object_scene(seed=seed)
    n, t, k = toks.shape
    imgs = np.zeros((n, 24, 24, 3), dtype=np.uint8)
    masks = np.zeros((n, 24, 24), dtype=bool)
    for i in range(n):
        gy, gx = int(pos[i, 1] * 6 * 0.999), int(pos[i, 0] * 6 * 0.999)
        masks[i, gy * 4 : (gy + 1) * 4, gx * 4 : (gx + 1) * 4] = True
        imgs[i][masks[i]] = (255, 255, 255)
    attn = np.full((n, 2, t, t), 1.0)
    for i in range(n):
        attn[i, 0, :, 1:] += 20 * masks[i].reshape(6, 4, 6, 4).mean(axis=(1, 3)).reshape(-1)
    attn /= attn.sum(-1, keepdims=True)
    st = RunStore(root / name, name=name, model_info={"pool": "cls"})
    st.set_samples(
        n,
        metadata={"episode": episodes.tolist(), "obj_xy": pos.tolist(), "noise": rng.normal(size=n).tolist()},
        images=imgs,
    )
    st.set_masks({"obj": masks})
    st.log_step(10, {"h": toks[:, 0].astype(np.float32)}, tokens={"h": toks}, attention={"h": attn})
    return st


def test_report_spatial_section_flags_and_json(tmp_path):
    stores = [_scene_store(tmp_path, "a", 0), _scene_store(tmp_path, "b", 1)]
    entries = [ReportRunInput(id=s.root.name, label=s.root.name, store=s) for s in stores]
    rep = build_report(entries, probe_targets=["obj_xy", "noise"], align=False, compute_bootstrap=False)
    sec = rep["spatial"]
    assert sec["has_tokens"] and sec["has_attention"] and sec["masks"] == ["obj"]
    assert "obj_xy" in sec["pixel_control"]
    kinds = {(f["kind"], f.get("target")) for f in sec["flags"]}
    assert ("spatial_not_pooled", "obj_xy") in kinds
    assert ("no_signal_anywhere", "noise") in kinds
    assert any(f["kind"] == "cls_attends_object" for f in sec["flags"])
    md = rep["markdown"]
    assert "Control positivo, información espacial y atención por bloque" in md
    assert "Atención del CLS sobre objetos" in md
    json.dumps(rep)
    off = build_report(entries, probe_targets=["obj_xy"], align=False, compute_bootstrap=False, spatial=False)
    assert off["spatial"] is None


def test_cli_spatial_flags():
    args = build_parser().parse_args(["report", "--run", "./a", "--no-spatial", "--grid-cells", "3"])
    assert args.spatial is False and args.grid_cells == 3


def test_token_and_attention_only_layers_are_kept_and_reported(tmp_path):
    """Intermediate blocks often have tokens/attention but no logged pooled vector."""
    toks, pos, episodes = _object_scene()
    n, t, _ = toks.shape
    st = RunStore(tmp_path / "t", name="t")
    st.set_samples(n, metadata={"episode": episodes.tolist(), "obj_xy": pos.tolist()})
    attn = np.full((n, 2, t, t), 1.0 / t)
    summ = st.log_step(
        3, {"H": toks[:, 0].astype(np.float32)},
        tokens={"enc.layers.2": toks, "H": toks}, attention={"enc.layers.2": attn},
    )
    assert set(summ["token_layers"]) == {"enc.layers.2", "H"}
    assert st.load_tokens(3, "enc.layers.2").shape[:2] == (n, t)
    assert st.load_attention_query0(3, "enc.layers.2").shape == (n, 2, t)
    assert st.load_activations(3)["H"].shape[0] == n
    rep = build_report([ReportRunInput(id="t", label="t", store=st)], probe_targets=["obj_xy"],
                       align=False, compute_bootstrap=False)
    run = rep["spatial"]["runs"][0]
    assert list(run["token_layers"]) == ["H", "enc.layers.2"]
    assert run["token_layers"]["enc.layers.2"]["targets"]["obj_xy"]["readouts"]["grid"]["linear_score"] > 0.4
    assert "enc.layers.2" in run["attention_layers"]
