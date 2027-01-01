"""Public-scope hygiene gate ensuring zero internal codenames or competitor terms leak."""

from __future__ import annotations

from pathlib import Path

from waiter.mcp import server as mcp_server

REPO_ROOT = Path(__file__).resolve().parent.parent

BANNED_PUBLIC_TERMS = [
    "tinker",
    "goodfire",
    "fisher_",
    "/v1/fisher",
    "kfac",
    "k-fac",
    "wiener",
    "waiter_graph",
    "synthesize_model",
    "blind backdoor firewall",
    "waiter_mint_knob",
    "waiter_sanitize_firewall",
]


def test_exact_23_core_mcp_tools():
    assert len(mcp_server.CORE_MCP_TOOLS) == 23
    assert len(set(mcp_server.CORE_MCP_TOOLS)) == 23


def test_zero_internal_or_competitor_terms():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", ".venv", "__pycache__", ".pytest_cache", "dist", "build"} for part in path.parts):
            continue
        if path.name == "test_public_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for term in BANNED_PUBLIC_TERMS:
            assert term not in text, f"Banned term {term!r} leaked into {path.relative_to(REPO_ROOT)}"
