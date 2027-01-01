"""Unified credential storage, multi-profile config, and active branch context for Waiter."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_WAITER_URL = "https://waiter.weightlabs.ai"
DEFAULT_PROFILE = "default"


def config_path() -> Path:
    """Return the path to Waiter's local credential configuration file."""
    override = os.environ.get("WAITER_CONFIG_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "waiter" / "config.json"


def load_config() -> dict[str, Any]:
    """Load saved Waiter CLI configuration, returning an empty dict if absent or unreadable."""
    p = config_path()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _write_raw_config(data: dict[str, Any]) -> Path:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix=".waiter-cfg-", dir=str(p.parent))
    try:
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, p)
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return p


def _normalize_store(raw: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]]]:
    profiles: dict[str, dict[str, Any]] = {}
    if isinstance(raw.get("profiles"), dict):
        for k, v in raw["profiles"].items():
            if isinstance(k, str) and isinstance(v, dict):
                profiles[k] = dict(v)
    elif raw.get("api_key") or raw.get("url") or raw.get("default_branch"):
        legacy: dict[str, Any] = {}
        for field in ("url", "api_key", "email", "account_id", "key_id", "default_branch"):
            if raw.get(field) is not None:
                legacy[field] = raw[field]
        if legacy:
            profiles[DEFAULT_PROFILE] = legacy

    active = str(raw.get("active_profile") or "").strip()
    if not active or (profiles and active not in profiles):
        active = DEFAULT_PROFILE if DEFAULT_PROFILE in profiles else (next(iter(profiles), DEFAULT_PROFILE))
    return active, profiles


def _pack_store(active: str, profiles: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "active_profile": active,
        "profiles": profiles,
    }
    cur = profiles.get(active) or {}
    for field in ("url", "api_key", "email", "account_id", "key_id"):
        if cur.get(field):
            out[field] = cur[field]
    return out


def list_profiles() -> tuple[str, dict[str, dict[str, Any]]]:
    """Return ``(active_profile, profiles_dict)``, handling legacy flat configs as ``default``."""
    return _normalize_store(load_config())


def active_profile_name(profile: str | None = None) -> str:
    """Resolve the effective profile name: flag > WAITER_PROFILE > saved active_profile > default."""
    if profile and profile.strip():
        return profile.strip()
    env_prof = os.environ.get("WAITER_PROFILE", "").strip()
    if env_prof:
        return env_prof
    active, _ = list_profiles()
    return active or DEFAULT_PROFILE


def save_config(
    *,
    url: str,
    api_key: str,
    email: str | None = None,
    account_id: str | None = None,
    key_id: str | None = None,
    profile: str | None = None,
    default_branch: str | None = None,
) -> Path:
    """Atomically write Waiter credentials to disk with owner-only (0600) permissions."""
    raw = load_config()
    _, profiles = _normalize_store(raw)
    target = (profile or "").strip() or os.environ.get("WAITER_PROFILE", "").strip() or DEFAULT_PROFILE
    existing = dict(profiles.get(target) or {})
    entry: dict[str, Any] = {
        "url": url.rstrip("/"),
        "api_key": api_key,
    }
    if email:
        entry["email"] = email
    if account_id:
        entry["account_id"] = account_id
    if key_id:
        entry["key_id"] = key_id
    if default_branch is not None:
        if default_branch:
            entry["default_branch"] = default_branch
    elif existing.get("default_branch"):
        entry["default_branch"] = existing["default_branch"]
    profiles[target] = entry
    return _write_raw_config(_pack_store(target, profiles))


def switch_profile(name: str) -> dict[str, Any]:
    """Switch the active CLI profile and return its stored metadata."""
    clean = name.strip()
    _, profiles = list_profiles()
    if clean not in profiles:
        raise KeyError(f"Profile {clean!r} not found")
    _write_raw_config(_pack_store(clean, profiles))
    return dict(profiles[clean])


def remove_profile(name: str | None = None) -> bool:
    """Remove a saved profile (or active profile). Deletes config file if none remain."""
    p = config_path()
    if not p.exists():
        return False
    active, profiles = list_profiles()
    target = (name or "").strip() or active
    if target not in profiles:
        if not name:
            return clear_config()
        return False
    del profiles[target]
    if not profiles:
        return clear_config()
    next_active = active if active in profiles else next(iter(profiles))
    _write_raw_config(_pack_store(next_active, profiles))
    return True


def clear_config() -> bool:
    """Delete the saved Waiter credential file if it exists."""
    p = config_path()
    try:
        p.unlink()
        return True
    except FileNotFoundError:
        return False


def _read_local_branch_file() -> str:
    p = Path.cwd() / ".waiter"
    if not p.is_file():
        return ""
    try:
        text = p.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if not text:
        return ""
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and isinstance(obj.get("branch_id"), str):
                return obj["branch_id"].strip()
        except json.JSONDecodeError:
            return ""
    return text.splitlines()[0].strip()


def set_default_branch(branch_id: str | None, *, profile: str | None = None) -> Path:
    """Persist or clear the default branch ID on the active or specified profile."""
    active, profiles = list_profiles()
    target = (profile or "").strip() or os.environ.get("WAITER_PROFILE", "").strip() or active or DEFAULT_PROFILE
    entry = dict(profiles.get(target) or {})
    if branch_id and branch_id.strip():
        entry["default_branch"] = branch_id.strip()
    else:
        entry.pop("default_branch", None)
    profiles[target] = entry
    return _write_raw_config(_pack_store(active if active in profiles else target, profiles))


def get_default_branch(*, profile: str | None = None) -> str:
    """Resolve active branch ID: WAITER_BRANCH > .waiter in cwd > profile default_branch."""
    env_br = os.environ.get("WAITER_BRANCH", "").strip()
    if env_br:
        return env_br
    local_br = _read_local_branch_file()
    if local_br:
        return local_br
    _, profiles = list_profiles()
    target = active_profile_name(profile)
    entry = profiles.get(target) or {}
    val = entry.get("default_branch")
    return str(val).strip() if isinstance(val, str) and val.strip() else ""


def resolve_credentials(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    profile: str | None = None,
    allow_config: bool = True,
) -> tuple[str, str, str]:
    """Resolve ``(url, api_key, source)`` using standard precedence: flag > env > config > default.

    ``source`` is one of ``"flag"``, ``"env"``, ``"config"``, or ``"none"``.
    """
    prof_entry: dict[str, Any] = {}
    if allow_config:
        raw = load_config()
        active, profiles = _normalize_store(raw)
        target = (profile or "").strip() or os.environ.get("WAITER_PROFILE", "").strip() or active or DEFAULT_PROFILE
        if target in profiles:
            prof_entry = profiles[target]
        elif not profile and not os.environ.get("WAITER_PROFILE"):
            prof_entry = raw

    env_url = os.environ.get("WAITER_URL", "").strip()
    if base_url is not None and base_url.strip():
        resolved_url = base_url.strip()
    elif env_url:
        resolved_url = env_url
    elif isinstance(prof_entry.get("url"), str) and prof_entry["url"].strip():
        resolved_url = prof_entry["url"].strip()
    else:
        resolved_url = DEFAULT_WAITER_URL

    env_key = os.environ.get("WAITER_API_KEY", "").strip()
    if api_key is not None:
        resolved_key = api_key
        source = "flag" if api_key else "none"
    elif env_key:
        resolved_key = env_key
        source = "env"
    elif allow_config and isinstance(prof_entry.get("api_key"), str) and prof_entry["api_key"].strip():
        resolved_key = prof_entry["api_key"].strip()
        source = "config"
    else:
        resolved_key = ""
        source = "none"

    return resolved_url.rstrip("/"), resolved_key, source
