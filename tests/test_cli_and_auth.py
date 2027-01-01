"""Tests for credential precedence, profiles, local .waiter pin, MCP install, skill, and completions."""

from __future__ import annotations

import json
from pathlib import Path

from waiter import cli
from waiter.client import config as cfg


def test_credentials_profiles_and_local_branch(monkeypatch, tmp_path: Path, capsys):
    monkeypatch.setenv("WAITER_CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.delenv("WAITER_API_KEY", raising=False)
    monkeypatch.delenv("WAITER_URL", raising=False)
    monkeypatch.delenv("WAITER_BRANCH", raising=False)
    monkeypatch.chdir(tmp_path)

    saved = cfg.save_config(url="https://waiter.weightlabs.ai", api_key="wtr_cfg_1", email="a@example.com")
    assert saved.is_file()
    url, key, src = cfg.resolve_credentials()
    assert (url, key, src) == ("https://waiter.weightlabs.ai", "wtr_cfg_1", "config")

    monkeypatch.setenv("WAITER_API_KEY", "wtr_env_1")
    _, key2, src2 = cfg.resolve_credentials()
    assert (key2, src2) == ("wtr_env_1", "env")

    _, key3, src3 = cfg.resolve_credentials(api_key="wtr_flag_1")
    assert (key3, src3) == ("wtr_flag_1", "flag")

    # Local .waiter overrides profile default branch
    assert cli.main(["use", "br_profile", "--json"]) == 0
    capsys.readouterr()
    assert cfg.get_default_branch() == "br_profile"

    assert cli.main(["use", "--local", "br_local", "--json"]) == 0
    capsys.readouterr()
    assert cfg.get_default_branch() == "br_local"

    # MCP config installation (JSON and TOML)
    mcp_json = tmp_path / ".mcp.json"
    assert cli.main(["mcp", "install", "project", "--path", str(mcp_json), "--json"]) == 0
    capsys.readouterr()
    parsed = json.loads(mcp_json.read_text(encoding="utf-8"))
    assert parsed["mcpServers"]["waiter"]["command"] == "waiter-mcp"
    assert parsed["mcpServers"]["waiter"]["args"] == ["--profile", "core"]

    codex_toml = tmp_path / "config.toml"
    assert cli.main(["mcp", "install", "codex", "--path", str(codex_toml), "--json"]) == 0
    capsys.readouterr()
    assert 'command = "waiter-mcp"' in codex_toml.read_text(encoding="utf-8")

    # Skill and completions
    assert cli.main(["skill", "print"]) == 0
    skill_out = capsys.readouterr().out
    assert "Waiter CLI Workflow" in skill_out

    assert cli.main(["completion", "zsh"]) == 0
    assert "compdef _waiter waiter" in capsys.readouterr().out
