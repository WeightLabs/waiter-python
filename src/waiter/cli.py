"""Command-line interface (`waiter`) for Waiter Core weight-space workflows."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

import httpx

from . import __version__
from .client.config import (
    DEFAULT_PROFILE,
    clear_config,
    config_path,
    get_default_branch,
    list_profiles,
    remove_profile,
    resolve_credentials,
    save_config,
    set_default_branch,
    switch_profile,
)
from .client.sdk import WaiterAPIError, WaiterClient

_TOP_LEVEL_CMDS = (
    "login",
    "logout",
    "whoami",
    "doctor",
    "auth",
    "models",
    "branch",
    "use",
    "tensors",
    "svd",
    "gram",
    "project-vocab",
    "trace",
    "scan",
    "intervene",
    "grad-probe",
    "edit",
    "exec",
    "run",
    "compare",
    "eval-drift",
    "logprobs",
    "keys",
    "mcp",
    "skill",
    "completion",
)

_AGENT_SKILL_MD = """---
name: waiter
description: Inspect, localize, branch, edit, verify, and export open-weight model checkpoints using Waiter Core primitives over waiter-mcp or the waiter CLI.
---

# Waiter CLI Workflow

Use `waiter` with `--json` when running shell commands so responses are machine-readable.

## Auth & Context
- Verify identity and active endpoint: `waiter whoami --json`
- Switch profiles if multiple accounts exist: `waiter auth status --json` / `waiter auth switch <profile>`
- List hosted and private custom models: `waiter models list --json`
- Import a private Hugging Face model: `waiter models add <hf_url_or_repo> --name <label> --json`
- Upload a local SafeTensors model directory: `waiter models upload <dir> --name <label> --json`
- Open a copy-on-write branch and set it active: `waiter branch create <model_id> --name <exp> --use --json`
- Pin active branch in current directory or profile: `waiter use <branch_id> [--local]`

## Safe Branching & Verification
- Always fork before speculative edits: `waiter branch fork --name <alt> --use --json`
- Inspect live behavior vs. frozen base: `waiter compare "<prompt>" --json`
- Measure collateral KL drift after every edit: `waiter eval-drift --json`
- Roll back immediately if drift spikes: `waiter branch revert --json`
- Export verified delta or LoRA adapter: `waiter branch export -o out.safetensors --format delta`

## Inspection, Localization, & Editing
- Tensor inventory & spectra: `waiter tensors <model_id> --json`, `waiter svd <model_id> <param> --json`
- Activation tracing & causal scan: `waiter trace "<prompt>" --json`, `waiter scan "<clean>" --corrupted "<corrupted>" --json`
- Direct edits & GPU Python sandbox: `waiter edit memit --prompt "<p>" --subject "<s>" --target "<t>" --json`, `waiter exec script.py --json`
"""


def _emit_json(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def _make_client(args: argparse.Namespace, *, require_auth: bool = False) -> tuple[WaiterClient, str]:
    url, key, source = resolve_credentials(
        base_url=getattr(args, "url", None),
        api_key=getattr(args, "api_key", None),
        profile=getattr(args, "profile", None),
    )
    if require_auth and not key:
        raise RuntimeError("Not signed in. Run `waiter login` or set WAITER_API_KEY (or pass --api-key).")
    return WaiterClient(base_url=url, api_key=key), source


def _resolve_branch_id(raw: str | None, args: argparse.Namespace) -> str:
    candidate = (raw or "").strip() or (getattr(args, "branch", "") or "").strip()
    if candidate:
        return candidate
    active = get_default_branch(profile=getattr(args, "profile", None))
    if active:
        return active
    raise RuntimeError("No branch specified. Pass a branch_id or run `waiter use <branch_id>`.")


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        if "-" in s:
            a, b = s.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            step = 1 if hi >= lo else -1
            out.extend(range(lo, hi + step, step))
        else:
            out.append(int(s))
    return out


def _mcp_server_entry(include_key: bool = False, profile: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"command": "waiter-mcp", "args": ["--profile", "core"]}
    if include_key:
        url, key, _ = resolve_credentials(profile=profile)
        env: dict[str, str] = {}
        if key:
            env["WAITER_API_KEY"] = key
        if url:
            env["WAITER_URL"] = url
        if env:
            entry["env"] = env
    return entry


def _install_mcp(target: str, custom_path: str | None, include_key: bool, profile: str | None) -> Path:
    if target == "codex":
        dest = Path(custom_path).expanduser() if custom_path else Path.home() / ".codex" / "config.toml"
        dest.parent.mkdir(parents=True, exist_ok=True)
        existing = dest.read_text(encoding="utf-8") if dest.exists() else ""
        if "[mcp_servers.waiter]" in existing:
            return dest
        lines = ["[mcp_servers.waiter]", 'command = "waiter-mcp"', 'args = ["--profile", "core"]']
        if include_key:
            url, key, _ = resolve_credentials(profile=profile)
            if key or url:
                lines.append("")
                lines.append("[mcp_servers.waiter.env]")
                if key:
                    lines.append(f'WAITER_API_KEY = "{key}"')
                if url:
                    lines.append(f'WAITER_URL = "{url}"')
        sep = "\n" if existing and not existing.endswith("\n") else ""
        extra = "\n" if existing else ""
        dest.write_text(f"{existing}{sep}{extra}" + "\n".join(lines) + "\n", encoding="utf-8")
        return dest

    default_paths = {
        "project": Path(".mcp.json"),
        "claude": Path.home() / ".claude.json",
        "cursor": Path.home() / ".cursor" / "mcp.json",
    }
    dest = Path(custom_path).expanduser() if custom_path else default_paths[target]
    dest.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if dest.exists():
        loaded = json.loads(dest.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers
    servers["waiter"] = _mcp_server_entry(include_key=include_key, profile=profile)
    dest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return dest


def _install_skill(target: str, custom_path: str | None) -> Path:
    default_paths = {
        "project": Path(".claude") / "skills" / "waiter" / "SKILL.md",
        "claude": Path.home() / ".claude" / "skills" / "waiter" / "SKILL.md",
        "codex": Path.home() / ".codex" / "skills" / "waiter" / "SKILL.md",
        "cursor": Path(".cursor") / "rules" / "waiter.mdc",
    }
    dest = Path(custom_path).expanduser() if custom_path else default_paths[target]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(_AGENT_SKILL_MD, encoding="utf-8")
    return dest


def _completion_script(shell: str) -> str:
    cmds = " ".join(_TOP_LEVEL_CMDS)
    if shell == "bash":
        return (
            "_waiter_completions() {\n"
            "  local cur=${COMP_WORDS[COMP_CWORD]}\n"
            "  if [[ $COMP_CWORD -eq 1 ]]; then\n"
            f'    COMPREPLY=( $(compgen -W "{cmds}" -- "$cur") )\n'
            "  fi\n"
            "}\n"
            "complete -F _waiter_completions waiter\n"
        )
    if shell == "zsh":
        return (
            "#compdef waiter\n"
            "_waiter() {\n"
            f"  local -a cmds=({cmds})\n"
            "  if (( CURRENT == 2 )); then\n"
            "    _describe 'command' cmds\n"
            "  fi\n"
            "}\n"
            "compdef _waiter waiter\n"
        )
    return "\n".join(f'complete -c waiter -n "__fish_use_subcommand" -a {c}' for c in _TOP_LEVEL_CMDS) + "\n"


def _cmd_login(args: argparse.Namespace) -> int:
    as_json = bool(args.json)
    profile = args.profile or DEFAULT_PROFILE
    url, _, _ = resolve_credentials(base_url=args.url, api_key="", profile=profile, allow_config=False)

    if args.api_key:
        with WaiterClient(base_url=url, api_key=args.api_key) as c:
            acct = c.account()
        email = (acct.get("user") or {}).get("email") or acct.get("email")
        account_id = (acct.get("user") or {}).get("account_id") or acct.get("account_id")
        saved = save_config(url=url, api_key=args.api_key, email=email, account_id=account_id, profile=profile)
        payload = {"ok": True, "profile": profile, "url": url, "email": email, "account_id": account_id, "config_path": str(saved)}
        if as_json:
            _emit_json(payload)
        else:
            print(f"Signed in as {email or account_id} [profile: {profile}] ({url})")
            print(f"Saved credentials to {saved}")
        return 0

    client_name = (args.name or socket.gethostname() or "Waiter CLI").strip()
    with httpx.Client(base_url=url, timeout=30.0) as http:
        start = http.post("/v1/auth/cli/start", json={"client_name": client_name, "origin": url})
        if start.status_code >= 400:
            raise WaiterAPIError(start.status_code, start.text)
        data = start.json()
        device_code = data["device_code"]
        user_code = data["user_code"]
        verification_url = data["verification_url"]
        interval = max(1, int(data.get("interval", 2)))
        expires_in = max(10, int(data.get("expires_in", 600)))

        if not as_json:
            print(f"Verification code: {user_code}")
            print(f"Open in your browser to authorize: {verification_url}")
        if not args.no_browser:
            try:
                webbrowser.open(verification_url)
            except Exception:
                pass
        if not as_json:
            print("Waiting for browser approval... (Press Ctrl-C to cancel)", flush=True)

        deadline = time.monotonic() + expires_in
        while time.monotonic() < deadline:
            time.sleep(interval)
            poll = http.post("/v1/auth/cli/poll", json={"device_code": device_code})
            if poll.status_code >= 400:
                continue
            res = poll.json()
            st = res.get("status")
            if st == "approved":
                saved = save_config(
                    url=url,
                    api_key=res["api_key"],
                    email=res.get("email"),
                    account_id=res.get("account_id"),
                    key_id=res.get("key_id"),
                    profile=profile,
                )
                payload = {
                    "ok": True,
                    "profile": profile,
                    "url": url,
                    "email": res.get("email"),
                    "account_id": res.get("account_id"),
                    "key_id": res.get("key_id"),
                    "config_path": str(saved),
                }
                if as_json:
                    _emit_json(payload)
                else:
                    print(f"Signed in as {res.get('email') or res.get('account_id')} [profile: {profile}] ({url})")
                    print(f"Saved credentials to {saved}")
                return 0
            if st in ("denied", "expired"):
                print(f"Authorization {st}.", file=sys.stderr)
                return 1
    print("Timed out waiting for browser approval.", file=sys.stderr)
    return 1


def _cmd_logout(args: argparse.Namespace) -> int:
    active, profiles = list_profiles()
    target = args.profile or active
    entry = profiles.get(target) or {}
    revoked = False
    if not args.keep_key and entry.get("key_id") and entry.get("api_key"):
        try:
            with WaiterClient(base_url=args.url or entry.get("url"), api_key=entry["api_key"]) as c:
                c.revoke_key(str(entry["key_id"]))
                revoked = True
        except Exception:
            revoked = False
    removed = remove_profile(target) if args.profile else clear_config()
    payload = {"ok": True, "profile": target, "removed": removed, "key_revoked": revoked, "config_path": str(config_path())}
    if args.json:
        _emit_json(payload)
    else:
        print(f"Signed out of profile '{target}'." if removed else "No saved credentials found.")
    return 0


def _cmd_whoami(args: argparse.Namespace) -> int:
    c, source = _make_client(args, require_auth=True)
    with c:
        acct = c.account()
    payload = {"url": c.base_url, "auth_source": source, "account": acct, "default_branch": get_default_branch(profile=args.profile)}
    if args.json:
        _emit_json(payload)
    else:
        email = (acct.get("user") or {}).get("email") or acct.get("email") or "authenticated"
        print(f"{email} ({c.base_url}) [auth: {source}]")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    c, source = _make_client(args, require_auth=False)
    with c:
        health = c.health()
    payload = {"ok": True, "url": c.base_url, "auth_source": source, "version": __version__, "health": health}
    if args.json:
        _emit_json(payload)
    else:
        print(f"Waiter CLI v{__version__} connected to {c.base_url} (auth: {source})")
    return 0


def _cmd_auth(args: argparse.Namespace) -> int:
    if args.auth_cmd == "status":
        active, profiles = list_profiles()
        out = {
            "active_profile": active,
            "config_path": str(config_path()),
            "profiles": {
                k: {field: v.get(field) for field in ("url", "email", "account_id", "default_branch") if v.get(field)}
                for k, v in profiles.items()
            },
        }
        if args.json:
            _emit_json(out)
        else:
            print(f"Active profile: {active} ({config_path()})")
            for name, meta in out["profiles"].items():
                mark = "*" if name == active else " "
                print(f" {mark} {name}: {meta.get('email') or meta.get('account_id') or 'configured'} ({meta.get('url', '')})")
        return 0
    if args.auth_cmd == "switch":
        meta = switch_profile(args.name)
        if args.json:
            _emit_json({"active_profile": args.name, "url": meta.get("url"), "email": meta.get("email")})
        else:
            print(f"Switched active profile to '{args.name}'.")
        return 0
    if args.auth_cmd == "remove":
        ok = remove_profile(args.name)
        if args.json:
            _emit_json({"removed": ok, "profile": args.name})
        else:
            print(f"Removed profile '{args.name}'." if ok else f"Profile '{args.name}' not found.")
        return 0 if ok else 1
    return 1


def _cmd_use(args: argparse.Namespace) -> int:
    if args.clear:
        if args.local:
            local_file = Path.cwd() / ".waiter"
            if local_file.exists():
                local_file.unlink()
        else:
            set_default_branch(None, profile=args.profile)
        if args.json:
            _emit_json({"branch_id": "", "cleared": True, "local": bool(args.local)})
        else:
            print("Cleared active branch.")
        return 0
    if not args.branch_id:
        cur = get_default_branch(profile=args.profile)
        if args.json:
            _emit_json({"branch_id": cur})
        else:
            print(cur or "(no active branch)")
        return 0
    if args.local:
        (Path.cwd() / ".waiter").write_text(args.branch_id.strip() + "\n", encoding="utf-8")
    else:
        set_default_branch(args.branch_id.strip(), profile=args.profile)
    if args.json:
        _emit_json({"branch_id": args.branch_id.strip(), "local": bool(args.local)})
    else:
        print(f"Active branch set to {args.branch_id.strip()}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    c, _ = _make_client(args, require_auth=True)
    with c:
        sub = args.models_cmd or "list"
        if sub == "list":
            res = c.list_models()
        elif sub == "load":
            res = c.load_model(args.model_id, precompute_caches=bool(args.precompute_caches))
        elif sub == "add":
            res = c.add_hf_model(args.source, display_name=args.name, revision=args.revision)
        elif sub == "upload":
            res = c.upload_custom_model(args.directory, display_name=args.name)
        elif sub == "delete":
            res = c.delete_custom_model(args.model_id)
        else:
            raise RuntimeError(f"Unknown models subcommand: {sub}")
    _emit_json(res)
    return 0


def _cmd_branch(args: argparse.Namespace) -> int:
    c, _ = _make_client(args, require_auth=True)
    with c:
        sub = args.branch_cmd
        if sub == "create":
            br = c.create_branch(args.model_id, name=args.name)
            if args.use:
                set_default_branch(br.branch_id, profile=args.profile)
            _emit_json(br.info)
            return 0
        if sub == "list":
            _emit_json(c.list_branches())
            return 0
        bid = _resolve_branch_id(getattr(args, "branch_id", None), args)
        br = c.branch(bid)
        if sub == "get":
            _emit_json(br.info)
        elif sub == "fork":
            forked = br.fork(name=args.name)
            if args.use:
                set_default_branch(forked.branch_id, profile=args.profile)
            _emit_json(forked.info)
        elif sub == "diff":
            _emit_json(br.diff(args.other, top_k_sv=args.top_k))
        elif sub == "revert":
            _emit_json(br.revert())
        elif sub == "reset":
            _emit_json(br.reset(args.commit_id))
        elif sub == "checkout":
            _emit_json(br.checkout(args.commit_id))
        elif sub == "import-lora":
            _emit_json(br.import_lora(args.repo_id, revision=args.revision, scale=args.scale))
        elif sub == "export":
            blob = br.export_safetensors(args.out, fmt=args.format)
            _emit_json({"branch_id": br.branch_id, "out": args.out, "bytes": len(blob), "format": args.format})
        elif sub == "delete":
            _emit_json(br.delete())
        elif sub == "logs":
            _emit_json(br.events(limit=args.limit))
        else:
            raise RuntimeError(f"Unknown branch subcommand: {sub}")
    return 0


def _cmd_keys(args: argparse.Namespace) -> int:
    c, _ = _make_client(args, require_auth=True)
    with c:
        if args.keys_cmd == "list":
            _emit_json(c.list_keys())
        elif args.keys_cmd == "create":
            _emit_json(c.create_key(name=args.name, spend_limit_usd=args.spend_limit))
        elif args.keys_cmd == "revoke":
            _emit_json(c.revoke_key(args.key_id))
    return 0


def _cmd_inspect_or_edit(args: argparse.Namespace) -> int:
    c, _ = _make_client(args, require_auth=True)
    with c:
        cmd = args.cmd
        if cmd == "tensors":
            res = c.list_tensors(args.model_id)
            if args.filter:
                res = [t for t in res if args.filter in str(t.get("name", ""))]
            _emit_json(res)
            return 0
        if cmd == "svd":
            _emit_json(c.tensor_svd(args.model_id, args.param, top_k=args.top_k, include_vectors=args.vectors))
            return 0
        if cmd == "gram":
            _emit_json(c.layer_gram(args.model_id, args.layer, kind=args.kind, top_k_eigs=args.top_k))
            return 0
        if cmd == "project-vocab":
            vec = json.loads(args.vector_json)
            _emit_json(c.project_vocab(args.model_id, vec, top_k=args.top_k))
            return 0

        bid = _resolve_branch_id(getattr(args, "branch_id", None), args)
        br = c.branch(bid)
        if cmd == "trace":
            _emit_json(br.trace([args.prompt], layers=_parse_int_list(args.layers), top_k=args.top_k, logit_lens=args.logit_lens))
        elif cmd == "scan":
            _emit_json(
                br.causal_scan(
                    [args.clean],
                    [args.corrupted],
                    target_token=args.target_token,
                    granularity=args.granularity,
                    layers=_parse_int_list(args.layers),
                )
            )
        elif cmd == "intervene":
            zh = json.loads(args.zero_heads) if args.zero_heads else None
            zn = json.loads(args.zero_neurons) if args.zero_neurons else None
            _emit_json(br.intervene([args.prompt], zero_heads=zh, zero_mlp_neurons=zn))
        elif cmd == "grad-probe":
            examples = json.loads(args.examples_json)
            _emit_json(br.grad_probe(examples, args.params, top_k_svd=args.top_k))
        elif cmd == "exec":
            code = Path(args.script).read_text(encoding="utf-8") if Path(args.script).is_file() else args.script
            _emit_json(br.exec_python(code, auto_commit=not args.no_commit, commit_message=args.message))
        elif cmd == "run":
            _emit_json(br.sample([args.prompt], max_new_tokens=args.max_tokens, temperature=args.temperature))
        elif cmd == "compare":
            branch_out = br.sample([args.prompt], max_new_tokens=args.max_tokens, temperature=0.0)
            drift = br.eval_drift(prompts=[args.prompt])
            _emit_json({"branch_id": br.branch_id, "sample": branch_out, "drift": drift})
        elif cmd == "eval-drift":
            prompts = args.prompt if args.prompt else None
            _emit_json(br.eval_drift(prompts=prompts))
        elif cmd == "logprobs":
            items = json.loads(args.items_json)
            _emit_json(br.logprobs(items, compare_base=args.compare_base))
        elif cmd == "edit":
            if args.edit_cmd == "memit":
                fact = {"prompt": args.prompt, "subject": args.subject, "target": args.target}
                _emit_json(br.apply_memit(layers=_parse_int_list(args.layers), facts=[fact], lambda_cov=args.lambda_cov))
            elif args.edit_cmd == "patch":
                patches = json.loads(args.patches_json)
                if isinstance(patches, dict):
                    patches = [patches]
                _emit_json(br.apply_patches(patches, message=args.message))
            elif args.edit_cmd == "scale":
                _emit_json(br.scale_param(args.param, args.scale, message=args.message))
            elif args.edit_cmd == "heads":
                heads = _parse_int_list(args.heads) or []
                _emit_json(br.patch_heads(args.layer, heads, mode=args.mode, scale=args.scale))
            elif args.edit_cmd == "neurons":
                indices = _parse_int_list(args.indices) or []
                _emit_json(br.patch_neurons(args.layer, indices, component=args.component, mode=args.mode))
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default=None, help="Waiter API base URL (overrides WAITER_URL)")
    common.add_argument("--api-key", default=None, help="Waiter API key (overrides WAITER_API_KEY)")
    common.add_argument("--profile", default=None, help="Named credential profile")
    common.add_argument("--json", action="store_true", help="Emit JSON output")

    parser = argparse.ArgumentParser(prog="waiter", description="Waiter Core CLI for weight-space inspection and editing.")
    parser.add_argument("--version", action="version", version=f"waiter {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_login = sub.add_parser("login", parents=[common], help="Authenticate via browser or --api-key")
    p_login.add_argument("--name", default=None, help="Label for the issued CLI key")
    p_login.add_argument("--no-browser", action="store_true", help="Print verification URL without launching browser")

    p_logout = sub.add_parser("logout", parents=[common], help="Sign out and optionally revoke CLI key")
    p_logout.add_argument("--keep-key", action="store_true", help="Do not revoke the server-side key")

    sub.add_parser("whoami", parents=[common], help="Show authenticated account and active branch")
    sub.add_parser("doctor", parents=[common], help="Verify connectivity and server health")

    p_auth = sub.add_parser("auth", parents=[common], help="Manage saved authentication profiles")
    auth_sub = p_auth.add_subparsers(dest="auth_cmd", required=True)
    auth_sub.add_parser("status", parents=[common], help="List saved profiles")
    p_asw = auth_sub.add_parser("switch", parents=[common], help="Switch active profile")
    p_asw.add_argument("name")
    p_arm = auth_sub.add_parser("remove", parents=[common], help="Remove a saved profile")
    p_arm.add_argument("name")

    p_use = sub.add_parser("use", parents=[common], help="Set or show the active copy-on-write branch")
    p_use.add_argument("branch_id", nargs="?", default=None)
    p_use.add_argument("--local", action="store_true", help="Write branch ID to ./.waiter")
    p_use.add_argument("--clear", action="store_true", help="Clear the active branch")

    p_models = sub.add_parser("models", parents=[common], help="List, warm, import, or upload models")
    md_sub = p_models.add_subparsers(dest="models_cmd")
    md_sub.add_parser("list", parents=[common], help="List hosted and private models")
    p_ml = md_sub.add_parser("load", parents=[common], help="Warm a model and optional caches")
    p_ml.add_argument("model_id")
    p_ml.add_argument("--precompute-caches", action="store_true")
    p_ma = md_sub.add_parser("add", parents=[common], help="Import a Hugging Face SafeTensors CausalLM")
    p_ma.add_argument("source")
    p_ma.add_argument("--name", default=None)
    p_ma.add_argument("--revision", default=None)
    p_mu = md_sub.add_parser("upload", parents=[common], help="Upload a local SafeTensors model directory")
    p_mu.add_argument("directory")
    p_mu.add_argument("--name", default=None)
    p_md = md_sub.add_parser("delete", parents=[common], help="Delete a private custom model")
    p_md.add_argument("model_id")

    p_br = sub.add_parser("branch", parents=[common], help="Manage copy-on-write weight branches")
    br_sub = p_br.add_subparsers(dest="branch_cmd", required=True)
    p_bc = br_sub.add_parser("create", parents=[common], help="Create a copy-on-write branch")
    p_bc.add_argument("model_id")
    p_bc.add_argument("--name", default=None)
    p_bc.add_argument("--use", action="store_true")
    br_sub.add_parser("list", parents=[common], help="List branches")
    for simple in ("get", "revert", "delete"):
        ps = br_sub.add_parser(simple, parents=[common])
        ps.add_argument("branch_id", nargs="?", default=None)
    p_bf = br_sub.add_parser("fork", parents=[common], help="Fork a branch")
    p_bf.add_argument("branch_id", nargs="?", default=None)
    p_bf.add_argument("--name", default=None)
    p_bf.add_argument("--use", action="store_true")
    p_bdiff = br_sub.add_parser("diff", parents=[common], help="Diff a branch against base or sibling")
    p_bdiff.add_argument("branch_id", nargs="?", default=None)
    p_bdiff.add_argument("--other", default=None)
    p_bdiff.add_argument("--top-k", type=int, default=4)
    p_bres = br_sub.add_parser("reset", parents=[common], help="Reset branch to a commit or base")
    p_bres.add_argument("branch_id", nargs="?", default=None)
    p_bres.add_argument("--commit-id", default=None)
    p_bco = br_sub.add_parser("checkout", parents=[common], help="Checkout a branch commit")
    p_bco.add_argument("commit_id")
    p_bco.add_argument("--branch", default=None)
    p_blora = br_sub.add_parser("import-lora", parents=[common], help="Import a Hugging Face LoRA adapter")
    p_blora.add_argument("repo_id")
    p_blora.add_argument("--branch", default=None)
    p_blora.add_argument("--revision", default=None)
    p_blora.add_argument("--scale", type=float, default=1.0)
    p_bexp = br_sub.add_parser("export", parents=[common], help="Export SafeTensors delta or LoRA")
    p_bexp.add_argument("branch_id", nargs="?", default=None)
    p_bexp.add_argument("-o", "--out", required=True)
    p_bexp.add_argument("--format", default="delta", choices=("delta", "lora"))
    p_blog = br_sub.add_parser("logs", parents=[common], help="Show branch event log")
    p_blog.add_argument("branch_id", nargs="?", default=None)
    p_blog.add_argument("--limit", type=int, default=30)

    p_ten = sub.add_parser("tensors", parents=[common], help="List parameter tensors for a model")
    p_ten.add_argument("model_id")
    p_ten.add_argument("--filter", default=None)

    p_svd = sub.add_parser("svd", parents=[common], help="Inspect cached SVD spectrum of a tensor")
    p_svd.add_argument("model_id")
    p_svd.add_argument("param")
    p_svd.add_argument("--top-k", type=int, default=16)
    p_svd.add_argument("--vectors", action="store_true")

    p_gram = sub.add_parser("gram", parents=[common], help="Inspect layer activation covariance spectrum")
    p_gram.add_argument("model_id")
    p_gram.add_argument("layer", type=int)
    p_gram.add_argument("--kind", default="mlp_in")
    p_gram.add_argument("--top-k", type=int, default=16)

    p_pv = sub.add_parser("project-vocab", parents=[common], help="Project a vector into vocabulary space")
    p_pv.add_argument("model_id")
    p_pv.add_argument("vector_json")
    p_pv.add_argument("--top-k", type=int, default=12)

    p_tr = sub.add_parser("trace", parents=[common], help="Trace forward activations on a branch")
    p_tr.add_argument("prompt")
    p_tr.add_argument("--branch", default=None)
    p_tr.add_argument("--layers", default=None)
    p_tr.add_argument("--top-k", type=int, default=8)
    p_tr.add_argument("--logit-lens", action="store_true")

    p_sc = sub.add_parser("scan", parents=[common], help="Run clean-to-corrupted causal scan")
    p_sc.add_argument("clean")
    p_sc.add_argument("--corrupted", required=True)
    p_sc.add_argument("--target-token", default=None)
    p_sc.add_argument("--granularity", default="layer", choices=("layer", "head"))
    p_sc.add_argument("--layers", default=None)
    p_sc.add_argument("--branch", default=None)

    p_iv = sub.add_parser("intervene", parents=[common], help="Run non-destructive ablation preview")
    p_iv.add_argument("prompt")
    p_iv.add_argument("--zero-heads", default=None)
    p_iv.add_argument("--zero-neurons", default=None)
    p_iv.add_argument("--branch", default=None)

    p_gp = sub.add_parser("grad-probe", parents=[common], help="Run single-pass gradient SVD probe")
    p_gp.add_argument("examples_json")
    p_gp.add_argument("--params", nargs="+", required=True)
    p_gp.add_argument("--top-k", type=int, default=8)
    p_gp.add_argument("--branch", default=None)

    p_ed = sub.add_parser("edit", parents=[common], help="Apply closed-form edits to a branch")
    ed_sub = p_ed.add_subparsers(dest="edit_cmd", required=True)
    p_em = ed_sub.add_parser("memit", parents=[common])
    p_em.add_argument("--prompt", required=True)
    p_em.add_argument("--subject", required=True)
    p_em.add_argument("--target", required=True)
    p_em.add_argument("--layers", default="6,7,8")
    p_em.add_argument("--lambda-cov", type=float, default=200.0)
    p_em.add_argument("--branch", default=None)
    p_ep = ed_sub.add_parser("patch", parents=[common])
    p_ep.add_argument("patches_json")
    p_ep.add_argument("--message", default="patch")
    p_ep.add_argument("--branch", default=None)
    p_es = ed_sub.add_parser("scale", parents=[common])
    p_es.add_argument("param")
    p_es.add_argument("scale", type=float)
    p_es.add_argument("--message", default="scalar_scale")
    p_es.add_argument("--branch", default=None)
    p_eh = ed_sub.add_parser("heads", parents=[common])
    p_eh.add_argument("--layer", type=int, required=True)
    p_eh.add_argument("--heads", required=True)
    p_eh.add_argument("--mode", default="zero")
    p_eh.add_argument("--scale", type=float, default=0.0)
    p_eh.add_argument("--branch", default=None)
    p_en = ed_sub.add_parser("neurons", parents=[common])
    p_en.add_argument("--layer", type=int, required=True)
    p_en.add_argument("--indices", required=True)
    p_en.add_argument("--component", default="down")
    p_en.add_argument("--mode", default="zero")
    p_en.add_argument("--branch", default=None)

    p_ex = sub.add_parser("exec", parents=[common], help="Run sandboxed Python on a branch")
    p_ex.add_argument("script", help="Path to Python script or inline Python code")
    p_ex.add_argument("--no-commit", action="store_true")
    p_ex.add_argument("--message", default="sandbox_exec")
    p_ex.add_argument("--branch", default=None)

    p_run = sub.add_parser("run", parents=[common], help="Sample generations from a branch")
    p_run.add_argument("prompt")
    p_run.add_argument("--max-tokens", type=int, default=32)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--branch", default=None)

    p_cmp = sub.add_parser("compare", parents=[common], help="Sample a branch and report drift against base")
    p_cmp.add_argument("prompt")
    p_cmp.add_argument("--max-tokens", type=int, default=32)
    p_cmp.add_argument("--branch", default=None)

    p_dr = sub.add_parser("eval-drift", parents=[common], help="Measure KL divergence against frozen base")
    p_dr.add_argument("--prompt", action="append", default=None)
    p_dr.add_argument("--branch", default=None)

    p_lp = sub.add_parser("logprobs", parents=[common], help="Evaluate teacher-forced logprobs")
    p_lp.add_argument("items_json")
    p_lp.add_argument("--compare-base", action="store_true")
    p_lp.add_argument("--branch", default=None)

    p_keys = sub.add_parser("keys", parents=[common], help="Manage API keys")
    k_sub = p_keys.add_subparsers(dest="keys_cmd", required=True)
    k_sub.add_parser("list", parents=[common])
    p_kc = k_sub.add_parser("create", parents=[common])
    p_kc.add_argument("--name", default="cli")
    p_kc.add_argument("--spend-limit", type=float, default=None)
    p_kr = k_sub.add_parser("revoke", parents=[common])
    p_kr.add_argument("key_id")

    p_mcp = sub.add_parser("mcp", parents=[common], help="Configure waiter-mcp for coding agents")
    mcp_sub = p_mcp.add_subparsers(dest="mcp_cmd", required=True)
    p_mi = mcp_sub.add_parser("install", parents=[common])
    p_mi.add_argument("target", choices=("project", "claude", "codex", "cursor"))
    p_mi.add_argument("--path", default=None)
    p_mi.add_argument("--include-key", action="store_true")

    p_sk = sub.add_parser("skill", parents=[common], help="Print or install the Waiter agent SKILL.md")
    sk_sub = p_sk.add_subparsers(dest="skill_cmd", required=True)
    sk_sub.add_parser("print", parents=[common])
    p_si = sk_sub.add_parser("install", parents=[common])
    p_si.add_argument("target", choices=("project", "claude", "codex", "cursor"))
    p_si.add_argument("--path", default=None)

    p_comp = sub.add_parser("completion", parents=[common], help="Generate shell completion script")
    p_comp.add_argument("shell", choices=("bash", "zsh", "fish"))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "login":
            return _cmd_login(args)
        if args.cmd == "logout":
            return _cmd_logout(args)
        if args.cmd == "whoami":
            return _cmd_whoami(args)
        if args.cmd == "doctor":
            return _cmd_doctor(args)
        if args.cmd == "auth":
            return _cmd_auth(args)
        if args.cmd == "use":
            return _cmd_use(args)
        if args.cmd == "models":
            return _cmd_models(args)
        if args.cmd == "branch":
            return _cmd_branch(args)
        if args.cmd == "keys":
            return _cmd_keys(args)
        if args.cmd == "mcp":
            dest = _install_mcp(args.target, args.path, bool(args.include_key), args.profile)
            if args.json:
                _emit_json({"ok": True, "target": args.target, "path": str(dest)})
            else:
                print(f"Installed waiter-mcp config ({args.target}) to {dest}")
            return 0
        if args.cmd == "skill":
            if args.skill_cmd == "print":
                print(_AGENT_SKILL_MD, end="")
                return 0
            dest = _install_skill(args.target, args.path)
            if args.json:
                _emit_json({"ok": True, "target": args.target, "path": str(dest)})
            else:
                print(f"Installed Waiter agent skill ({args.target}) to {dest}")
            return 0
        if args.cmd == "completion":
            print(_completion_script(args.shell), end="")
            return 0
        return _cmd_inspect_or_edit(args)
    except (RuntimeError, ValueError, KeyError, WaiterAPIError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
