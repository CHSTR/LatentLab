"""Backend tests for the /api/attention endpoint."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from latentlab.server import ObservatoryBackend, create_server
from latentlab.store import RunStore


def _attention_store(root, *, with_masks: bool = False, with_attention: bool = True, zero_row: bool = False):
    n, heads, prefix, gh, gw = 6, 2, 1, 2, 3
    t = prefix + gh * gw
    attn = np.full((n, heads, t, t), 1.0 / t, dtype=np.float32)
    # Row 0 (CLS query) has known distributions for sample 0.
    attn[0, 0, 0, :] = 0.0
    attn[0, 0, 0, 0] = 0.1  # prefix
    attn[0, 0, 0, 1:] = [0.4, 0.2, 0.1, 0.1, 0.05, 0.05]
    attn[0, 1, 0, :] = 0.0
    attn[0, 1, 0, 0] = 0.3
    attn[0, 1, 0, 1:] = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1]
    if zero_row:
        # Degenerate zero row for the last sample/head.
        attn[-1, 0, 0, :] = 0.0

    store = RunStore(root, name="attention-run")
    store.set_samples(
        n,
        metadata={"episode": [0, 0, 0, 1, 1, 1]},
        images=np.zeros((n, 16, 16, 3), dtype=np.uint8),
    )
    if with_masks:
        mask = np.zeros((n, gh, gw), dtype=bool)
        mask[:, 0, 0] = True
        store.set_masks({"obj": mask})
    kwargs = {}
    if with_attention:
        kwargs["attention"] = {"h": attn}
    store.log_step(
        0,
        {"h": np.arange(n * 8, dtype=np.float32).reshape(n, 8)},
        token_layout={"grid": [gh, gw], "num_prefix": prefix},
        **kwargs,
    )
    return store, n, heads, t


def test_attention_backend_normalizes_patches_and_returns_layout(tmp_path):
    store, n, heads, t = _attention_store(tmp_path / "run")
    backend = ObservatoryBackend(store)
    res = backend.attention({"step": 0, "layer": "h", "row": 0})
    assert res["run_id"] == backend.runs[0].id
    assert res["step"] == 0 and res["layer"] == "h" and res["row"] == 0
    assert res["num_samples"] == n and res["heads"] == heads and res["tokens"] == t
    assert res["layout"]["grid"] == [2, 3] and res["layout"]["num_prefix"] == 1
    assert len(res["maps"]) == heads and all(len(m) == 6 for m in res["maps"])
    expected_h0 = np.array([0.4, 0.2, 0.1, 0.1, 0.05, 0.05]) / 0.9
    expected_h1 = np.array([0.2, 0.1, 0.1, 0.1, 0.1, 0.1]) / 0.7
    assert np.allclose(res["maps"][0], expected_h0, atol=1e-3)
    assert np.allclose(res["maps"][1], expected_h1, atol=1e-3)
    assert np.allclose(res["prefix_mass"], [0.1, 0.3], atol=1e-3)
    assert res["head_stats"]["num_heads"] == heads
    assert res["mask_enrichment"] is None


def test_attention_backend_masks_enrichment(tmp_path):
    store, n, heads, t = _attention_store(tmp_path / "run_masks", with_masks=True)
    backend = ObservatoryBackend(store)
    res = backend.attention({"step": 0, "layer": "h", "row": 0})
    assert res["mask_enrichment"] is not None
    obj = res["mask_enrichment"]["objects"]["obj"]
    assert obj["best_head"] == 0
    # Sample 0 puts 0.4/0.9 on the masked patch; other rows are uniform over patches.
    expected0 = ((0.4 / 0.9) + (n - 1) / 6.0) / n / (1.0 / 6.0)
    expected1 = ((0.2 / 0.7) + (n - 1) / 6.0) / n / (1.0 / 6.0)
    assert obj["enrichment"][0] == pytest.approx(expected0, rel=1e-2)
    assert obj["enrichment"][1] == pytest.approx(expected1, rel=1e-2)


def test_attention_backend_zero_row_is_finite(tmp_path):
    store, n, heads, t = _attention_store(
        tmp_path / "run_zero", with_attention=True, zero_row=True,
    )
    res = ObservatoryBackend(store).attention({"step": 0, "layer": "h", "row": n - 1})
    assert np.allclose(res["maps"][0], np.zeros(6))
    assert np.isfinite(res["prefix_mass"]).all()
    assert res["mask_enrichment"] is None


def test_attention_backend_prefixed_grid_layout_with_extra_prefix(tmp_path):
    n, heads, prefix, gh, gw = 4, 2, 2, 2, 2
    t = prefix + gh * gw
    attn = np.full((n, heads, t, t), 1.0 / t, dtype=np.float32)
    attn[0, 1, 0, :] = 0.0
    attn[0, 1, 0, :prefix] = [0.2, 0.1]
    attn[0, 1, 0, prefix:] = [0.1, 0.2, 0.1, 0.3]
    store = RunStore(tmp_path / "prefix2", name="prefix2")
    store.set_samples(n, metadata={"episode": [0, 0, 1, 1]})
    store.log_step(
        0,
        {"h": np.zeros((n, 4), dtype=np.float32)},
        attention={"h": attn},
        token_layout={"grid": [gh, gw], "num_prefix": prefix},
    )
    res = ObservatoryBackend(store).attention({"step": 0, "layer": "h", "row": 0})
    assert res["layout"]["num_prefix"] == 2 and res["layout"]["grid"] == [2, 2]
    assert len(res["maps"][1]) == 4
    assert np.allclose(res["maps"][1], np.array([0.1, 0.2, 0.1, 0.3]) / 0.7, atol=1e-3)
    assert res["prefix_mass"][1] == pytest.approx(0.3, abs=1e-3)


def test_attention_backend_errors_and_missing_attention_layer(tmp_path):
    store, n, _, _ = _attention_store(tmp_path / "run_err")
    backend = ObservatoryBackend(store)
    with pytest.raises(KeyError):
        backend.attention({"step": 0, "layer": "missing", "row": 0})
    with pytest.raises(ValueError):
        backend.attention({"step": 0, "layer": "h", "row": n})
    with pytest.raises(ValueError):
        backend.attention({"step": "0", "layer": "h", "row": 0})

    plain_store, *_ = _attention_store(tmp_path / "plain", with_attention=False)
    plain_backend = ObservatoryBackend(plain_store)
    with pytest.raises(KeyError):
        plain_backend.attention({"step": 0, "layer": "h", "row": 0})


def test_attention_http_endpoint(tmp_path):
    store, n, heads, _ = _attention_store(tmp_path / "run_http", with_masks=True)
    server, _ = create_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(body):
        req = urllib.request.Request(
            base + "/api/attention",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return opener.open(req, timeout=10)

    try:
        with post({"step": 0, "layer": "h", "row": 0}) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["heads"] == heads and len(data["maps"][0]) == 6
        with pytest.raises(urllib.error.HTTPError) as err:
            post({"step": 0, "layer": "missing", "row": 0})
        assert err.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as err:
            post({"step": 0, "layer": "h", "row": n + 3})
        assert err.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
