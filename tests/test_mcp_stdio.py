"""Live stdio JSON-RPC tests for `waiter-mcp` verifying all 23 Core primitives and 3 prompts."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from waiter.mcp import server as mcp_server


def test_mcp_core_registry():
    srv = mcp_server.build_mcp_server("core")
    tools = set(srv._tool_manager._tools.keys())
    prompts = set(srv._prompt_manager._prompts.keys())
    assert len(tools) == len(mcp_server.CORE_MCP_TOOLS) == 23
    assert "waiter_add_hf_model" in tools
    assert "waiter_upload_custom_model" in tools
    assert prompts == {"inspect_and_edit", "causal_localize", "diff_and_compress"}
    with pytest.raises(ValueError, match="Unknown Waiter MCP profile"):
        mcp_server.build_mcp_server("invalid")


def test_mcp_stdio_jsonrpc_handshake():
    env = os.environ.copy()
    env.pop("WAITER_MCP_PROFILE", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "waiter.mcp.server", "--profile", "core"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "prompts/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "prompts/get",
                "params": {
                    "name": "inspect_and_edit",
                    "arguments": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "goal": "test"},
                },
            },
        ]
        for msg in messages:
            proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

        responses: dict[int, dict] = {}
        while len(responses) < 4:
            line = proc.stdout.readline()
            if not line:
                break
            data = json.loads(line)
            if "id" in data:
                responses[data["id"]] = data

        assert len(responses[2]["result"]["tools"]) == 23
        assert len(responses[3]["result"]["prompts"]) == 3
        assert responses[4]["result"]["messages"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
