"""Hardening tests for latentlab.server: planning-only 404s, body validation, evolution cache."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import numpy as np

import latentlab.server as server_module
from latentlab.server import ObservatoryBackend, create_server
from latentlab.store import RunStore


def _make_planning_bundle(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(
        json.dumps({"version": 2, "schema": "guarded_flow_v", "tasks": []}),
        encoding="utf-8",
    )
    return root


def _make_store(tmp_path) -> RunStore:
    rng = np.random.default_rng(0)
    store = RunStore(tmp_path / "run")
    n = 20
    store.set_samples(n, metadata={"class_id": [i % 2 for i in range(n)]})
    for step in (0, 1):
        l1 = rng.normal(size=(n, 4)).astype(np.float32) + step
        l2 = rng.normal(size=(n, 4)).astype(np.float32) - step
        store.log_step(step, {"L1": l1, "L2": l2}, ref_layer="L2")
    return store


def _start(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _status(opener, request) -> int:
    try:
        with opener.open(request, timeout=10) as resp:
            resp.read()
            return resp.status
    except urllib.error.HTTPError as err:
        err.read()
        return err.code


def test_planning_only_endpoints_return_404_not_500(tmp_path):
    bundle = _make_planning_bundle(tmp_path / "planning_runs")
    server, _ = create_server(planning_dir=bundle, host="127.0.0.1", port=0)
    _start(server)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opener = _opener()
    try:
        for path in ("/api/evolution", "/api/step/0", "/api/report", "/api/thumb/0"):
            assert _status(opener, base + path) == 404, path
        req = urllib.request.Request(
            base + "/api/probe",
            data=json.dumps({"step": 0, "target": "class_id"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        assert _status(opener, req) == 404
    finally:
        server.shutdown()
        server.server_close()


def test_post_body_too_large_returns_413(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "MAX_BODY_BYTES", 64)
    store = _make_store(tmp_path)
    server, _ = create_server(store, host="127.0.0.1", port=0)
    _start(server)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opener = _opener()
    try:
        req = urllib.request.Request(
            base + "/api/probe",
            data=json.dumps({"step": 1, "target": "class_id", "padding": "x" * 200}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        assert _status(opener, req) == 413
    finally:
        server.shutdown()
        server.server_close()


def test_post_non_object_json_returns_400(tmp_path):
    store = _make_store(tmp_path)
    server, _ = create_server(store, host="127.0.0.1", port=0)
    _start(server)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opener = _opener()
    try:
        req = urllib.request.Request(
            base + "/api/probe",
            data=json.dumps([1, 2, 3]).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        assert _status(opener, req) == 400
    finally:
        server.shutdown()
        server.server_close()


def test_evolution_cache_reuse_and_invalidation(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    backend = ObservatoryBackend(store)

    calls = {"n": 0}
    original = store.training_evolution

    def counted():
        calls["n"] += 1
        return original()

    monkeypatch.setattr(store, "training_evolution", counted)

    first = backend.evolution()
    second = backend.evolution()
    assert calls["n"] == 1
    assert first == second
    assert first["steps"] == [0, 1]

    rng = np.random.default_rng(1)
    store.log_step(
        2,
        {
            "L1": rng.normal(size=(20, 4)).astype(np.float32),
            "L2": rng.normal(size=(20, 4)).astype(np.float32),
        },
        ref_layer="L2",
    )
    third = backend.evolution()
    assert calls["n"] == 2
    assert third["steps"] == [0, 1, 2]
