"""Static checks for the Attention workspace tab and renderer module."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path

from latentlab.server import STATIC_FILES, create_server
from latentlab.store import RunStore

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "latentlab" / "web"


def test_attention_index_has_required_controls_and_sections():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for marker in (
        'id="tab-attention"',
        'id="view-attention"',
        'id="attention-layer"',
        'id="attention-row"',
        'id="btn-attn-prev"',
        'id="btn-attn-next"',
        'id="attention-head-tabs"',
        'id="chart-attention-overlay"',
        'id="chart-attention-heads"',
        'id="chart-attention-blocks"',
        'id="attention-head-table"',
        'id="attention-empty"',
    ):
        assert marker in html, f"missing {marker} in index.html"


def test_attention_styles_and_module_exports():
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    assert ".attention-layout" in css
    assert ".attention-stage" in css
    assert ".attention-head-tabs" in css
    js = (WEB / "attention.js").read_text(encoding="utf-8")
    for name in ("attentionColor", "drawAttentionOverlay", "drawHeadGrid"):
        assert f"export function {name}" in js
    assert "document.getElementById" not in js


def test_attention_js_syntax_and_static_serving(tmp_path):
    node = shutil.which("node")
    assert node is not None
    source = (WEB / "attention.js").read_text(encoding="utf-8")
    proc = subprocess.run(
        [node, "--input-type=module", "--check"],
        input=source,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    assert STATIC_FILES["/attention.js"][0] == "attention.js"
    store = RunStore(tmp_path / "run", name="run")
    server, _ = create_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/attention.js", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
        assert "export function drawAttentionOverlay" in body
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="tab-attention"' in html
    finally:
        server.shutdown()
        server.server_close()


def test_attention_refresh_reloads_same_step_and_seq_is_monotonic():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'else if (state.mode === "attention") renderAttentionView({ forceFetch: true })' in js
    assert "state.attention.seq = 0" not in js
    assert "state.attention.seq += 1" in js
    # Empty/no-sample early returns must invalidate any in-flight response too.
    render_body = js[js.index("async function renderAttentionView") : js.index("/* ==================== NAVIGATION & LOADING")]
    assert render_body.count("state.attention.seq += 1") >= 2


def test_attention_image_loader_does_not_commit_stale_image():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    start = js.index("function loadAttentionImage")
    end = js.index("async function drawAttentionPayload")
    body = js[start:end]
    assert "state.attention.image" not in body
    assert "state.attention.imageKey" not in body


def test_attention_tab_wiring_and_app_syntax():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'from "./attention.js"' in js
    assert "drawAttentionOverlay" in js and "drawHeadGrid" in js
    assert "attention: {" in js or "attention:" in js
    assert 'byId("tab-attention")' in js
    assert 'setMode("attention")' in js
    assert '"/api/attention"' in js
    assert "attention.seq" in js
    assert 'byId("view-attention").hidden' in js
    node = shutil.which("node")
    assert node is not None
    proc = subprocess.run(
        [node, "--input-type=module", "--check"],
        input=js,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
