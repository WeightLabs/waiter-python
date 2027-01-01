"""Sync and async WaiterClient + BranchSession tests via httpx.MockTransport."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from waiter import AsyncWaiterClient, WaiterAPIError, WaiterClient


def _mock_handler(requests_log: list[tuple[str, str, dict | None]]):
    def handler(request: httpx.Request) -> httpx.Response:
        body = None
        if request.content:
            try:
                body = json.loads(request.content.decode("utf-8"))
            except Exception:
                body = None
        requests_log.append((request.method, request.url.path, body))
        p = request.url.path
        m = request.method
        if m == "GET" and p == "/v1/health":
            return httpx.Response(200, json={"status": "ok", "loaded_models": ["m1"]})
        if m == "GET" and p == "/v1/models":
            return httpx.Response(200, json=[{"model_id": "m1"}])
        if m == "GET" and p == "/v1/model_ops/svd":
            return httpx.Response(200, json={"singular_values": [9.1, 4.2]})
        if m == "POST" and p == "/v1/model_ops/project_vocab":
            return httpx.Response(200, json={"tokens": [{"token": " Paris", "score": 3.5}]})
        if m == "POST" and p == "/v1/branches":
            return httpx.Response(200, json={"branch_id": "br_1", "head_commit_id": "c0", "model_id": body["model_id"]})
        if m == "GET" and p == "/v1/branches/br_1":
            return httpx.Response(200, json={"branch_id": "br_1", "head_commit_id": "c1", "model_id": "m1"})
        if m == "POST" and p == "/v1/branches/br_1/fork":
            return httpx.Response(200, json={"branch_id": "br_2", "head_commit_id": "c1", "model_id": "m1"})
        if m == "GET" and p == "/v1/branches/br_2":
            return httpx.Response(200, json={"branch_id": "br_2", "head_commit_id": "c2", "model_id": "m1"})
        if m == "POST" and p.endswith("/patches"):
            return httpx.Response(200, json={"commit_id": "c2"})
        if m == "POST" and p.endswith("/eval_drift"):
            return httpx.Response(200, json={"kl_div": 0.011})
        if m == "POST" and p.endswith("/sandbox_exec"):
            return httpx.Response(200, json={"committed_commit_id": "c2", "result": {"ok": True}})
        if m == "POST" and p == "/v1/batch/score":
            return httpx.Response(200, json={"results": [{"branch_id": "br_2", "logprob": -0.2}]})
        if m == "GET" and p.endswith("/export"):
            return httpx.Response(200, content=b"DELTA_BYTES")
        if m == "GET" and p == "/v1/error":
            return httpx.Response(402, json={"detail": "insufficient balance"})
        return httpx.Response(404, json={"detail": f"not found: {m} {p}"})

    return httpx.MockTransport(handler)


def test_sync_client_core_flow(tmp_path: Path):
    log: list[tuple[str, str, dict | None]] = []
    with WaiterClient(base_url="https://api.waiter.test", api_key="wtr_test", transport=_mock_handler(log)) as c:
        assert c.health()["status"] == "ok"
        assert c.tensor_svd("m1", "layer.0")["singular_values"] == [9.1, 4.2]
        assert c.project_vocab("m1", [0.1, 0.2])["tokens"][0]["token"] == " Paris"

        br = c.create_branch("m1", name="exp")
        br.apply_memit(layers=[6, 7], facts=[{"prompt": "A", "subject": "A", "target": " B"}])
        fork = br.fork(name="exp-fork")
        fork.exec_python("RESULT = {'ok': True}")
        assert fork.eval_drift()["kl_div"] == 0.011
        scored = c.batch_score([(fork, [{"prompt": "A", "completion": " B"}])])
        assert scored["results"][0]["branch_id"] == "br_2"

        out_file = tmp_path / "delta.safetensors"
        blob = fork.export_safetensors(out_file)
        assert blob == b"DELTA_BYTES"
        assert out_file.read_bytes() == b"DELTA_BYTES"

        with pytest.raises(WaiterAPIError) as exc:
            c._request("GET", "/v1/error")
        assert exc.value.status_code == 402


async def test_async_client_core_flow():
    log: list[tuple[str, str, dict | None]] = []
    async with AsyncWaiterClient(
        base_url="https://api.waiter.test", api_key="wtr_test", transport=_mock_handler(log)
    ) as c:
        assert (await c.health())["status"] == "ok"
        br = await c.create_branch("m1", name="async-exp")
        await br.patch_heads(4, [0, 1])
        drift = await br.eval_drift()
        assert drift["kl_div"] == 0.011
