"""Static & serving checks for the v1.0 5-view modular UI and Attention workspace."""
from __future__ import annotations

import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path

from latentlab.server import STATIC_FILES, create_server
from latentlab.store import RunStore

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "latentlab" / "web"


def test_five_view_shell_and_attention_controls():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for marker in (
        'id="nav-summary"',
        'id="nav-encoder"',
        'id="nav-dynamics"',
        'id="nav-planner"',
        'id="nav-explorer"',
        'id="btn-theme"',
        'id="workspace-root"',
    ):
        assert marker in html, f"missing {marker} in index.html"

    enc_js = (WEB / "views" / "encoder.js").read_text(encoding="utf-8")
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
        assert marker in enc_js, f"missing {marker} in views/encoder.js"


def test_attention_styles_and_module_exports():
    css = (WEB / "styles.css").read_text(encoding="utf-8")
    assert ".attention-layout" in css
    assert ".attention-stage" in css
    assert ".attention-head-tabs" in css

    tokens = (WEB / "styles" / "tokens.css").read_text(encoding="utf-8")
    assert '[data-theme="light"]' in tokens

    js = (WEB / "attention.js").read_text(encoding="utf-8")
    for name in ("attentionColor", "drawAttentionOverlay", "drawHeadGrid"):
        assert f"export function {name}" in js
    assert "document.getElementById" not in js


def test_all_es_modules_syntax_and_static_serving(tmp_path):
    node = shutil.which("node")
    assert node is not None
    js_files = sorted(
        list(WEB.glob("*.js"))
        + list((WEB / "core").glob("*.js"))
        + list((WEB / "charts").glob("*.js"))
        + list((WEB / "views").glob("*.js"))
    )
    assert len(js_files) >= 15
    for path in js_files:
        proc = subprocess.run(
            [node, "--input-type=module", "--check"],
            input=path.read_text(encoding="utf-8"),
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, f"Syntax error in {path.name}: {proc.stderr}"

    assert STATIC_FILES["/attention.js"][0] == "attention.js"
    store = RunStore(tmp_path / "run", name="run")
    server, _ = create_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for asset in (
            "/",
            "/styles.css",
            "/styles/tokens.css",
            "/app.js",
            "/attention.js",
            "/core/store.js",
            "/core/api.js",
            "/charts/line_chart.js",
            "/charts/scrubber.js",
            "/views/summary.js",
            "/views/encoder.js",
            "/views/dynamics.js",
            "/views/planner.js",
            "/views/explorer.js",
        ):
            with urllib.request.urlopen(base + asset, timeout=5) as resp:
                assert resp.status == 200, f"failed to serve {asset}"
                assert len(resp.read()) > 50
    finally:
        server.shutdown()
        server.server_close()


def test_attention_seq_monotonic_and_no_stale_image_commit():
    enc_js = (WEB / "views" / "encoder.js").read_text(encoding="utf-8")
    assert "state.attention.seq = 0" not in enc_js
    assert "state.attention.seq += 1" in enc_js
    assert "if (seq !== state.attention.seq) return" in enc_js
    assert '"/api/attention"' in enc_js
    assert "drawAttentionOverlay" in enc_js and "drawHeadGrid" in enc_js

    # loadAttentionImage must remain pure (no direct state mutation)
    start = enc_js.index("function loadAttentionImage")
    end = enc_js.index("async function drawAttentionPayload")
    body = enc_js[start:end]
    assert "state.attention." not in body
