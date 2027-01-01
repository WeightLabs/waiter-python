"""Stdio Model Context Protocol (MCP) server exposing Waiter's 23 Core primitives."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp < 2.0 compatibility
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from ..client.config import resolve_credentials
from ..client.sdk import WaiterClient

_CLIENT_SINGLETON: WaiterClient | None = None


def set_client_for_testing(client: WaiterClient | None) -> None:
    global _CLIENT_SINGLETON
    _CLIENT_SINGLETON = client


def get_client() -> WaiterClient:
    global _CLIENT_SINGLETON
    if _CLIENT_SINGLETON is not None:
        return _CLIENT_SINGLETON
    url, key, _ = resolve_credentials()
    if not key:
        raise RuntimeError(
            "No Waiter API key configured. Run `waiter login` or set WAITER_API_KEY."
        )
    _CLIENT_SINGLETON = WaiterClient(base_url=url, api_key=key)
    return _CLIENT_SINGLETON


# ---- 23 Core MCP Primitives ----


def waiter_list_models() -> list[dict[str, Any]]:
    """List base models currently available on Waiter."""
    return get_client().list_models()


def waiter_add_hf_model(
    repo_id_or_url: str,
    display_name: str = "",
    revision: str = "",
    hf_token: str = "",
) -> dict[str, Any]:
    """Import a private or public Hugging Face SafeTensors CausalLM into your Waiter workspace."""
    return get_client().add_hf_model(
        repo_id_or_url,
        display_name=display_name or None,
        revision=revision or None,
        hf_token=hf_token or None,
    )


def waiter_upload_custom_model(
    local_dir: str,
    display_name: str = "",
) -> dict[str, Any]:
    """Validate and upload a local SafeTensors CausalLM checkpoint directory from your machine into your Waiter workspace."""
    return get_client().upload_custom_model(
        local_dir,
        display_name=display_name or None,
    )


def waiter_list_tensors(model_id: str) -> list[dict[str, Any]]:
    """List parameter tensor names, shapes, dtypes, and layer indices for a loaded base model."""
    return get_client().list_tensors(model_id)


def waiter_tensor_svd(
    model_id: str, param: str, top_k: int = 16, include_vectors: bool = False
) -> dict[str, Any]:
    """Inspect server-cached singular values, spectral/Frobenius norms, and stable rank of a 2D weight tensor."""
    return get_client().tensor_svd(model_id, param, top_k=top_k, include_vectors=include_vectors)


def waiter_layer_gram(
    model_id: str,
    layer: int,
    kind: str = "mlp_in",
    top_k_eigs: int = 16,
    prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect precomputed activation covariance K^T K eigenvalue stats at a transformer layer (or on custom prompts)."""
    return get_client().layer_gram(model_id, layer, kind=kind, top_k_eigs=top_k_eigs, prompts=prompts)


def waiter_project_vocab(
    model_id: str, vector: list[float], apply_final_norm: bool = True, top_k: int = 12
) -> dict[str, Any]:
    """Project a residual-stream vector through final_norm + lm_head to inspect top boosted and suppressed tokens."""
    return get_client().project_vocab(model_id, vector, apply_final_norm=apply_final_norm, top_k=top_k)


def waiter_create_branch(model_id: str, name: str | None = None) -> dict[str, Any]:
    """Create a lightweight copy-on-write weight branch over a shared frozen base model."""
    return get_client().create_branch(model_id, name=name).info


def waiter_get_branch(branch_id: str) -> dict[str, Any]:
    """Inspect commit history, modified tensors, and memory footprint of a branch."""
    return get_client().branch(branch_id).info


def waiter_fork_branch(branch_id: str, name: str | None = None) -> dict[str, Any]:
    """O(1) copy-on-write fork of an existing weight branch for parallel surgical experiments."""
    return get_client().branch(branch_id).fork(name=name).info


def waiter_revert_branch(branch_id: str) -> dict[str, Any]:
    """Revert the most recent weight commit on a branch."""
    return get_client().branch(branch_id).revert()


def waiter_diff_branches(
    branch_id: str, other_branch_id: str | None = None, top_k_sv: int = 4
) -> dict[str, Any]:
    """Diff a branch against the frozen base model or against another branch."""
    return get_client().branch(branch_id).diff(other_branch_id, top_k_sv=top_k_sv)


def waiter_trace(
    branch_id: str, inputs: list[str], layers: list[int] | None = None, top_k: int = 8, logit_lens: bool = False
) -> dict[str, Any]:
    """Trace layer residual RMS, attention/MLP output norms, final top-k logits, and optional logit-lens."""
    return get_client().branch(branch_id).trace(inputs, layers=layers, top_k=top_k, logit_lens=logit_lens)


def waiter_intervene(
    branch_id: str,
    inputs: list[str],
    zero_heads: list[list[int]] | None = None,
    zero_mlp_neurons: list[list[int]] | None = None,
    scale_tensors: dict[str, float] | None = None,
    patch_from_prompts: list[str] | None = None,
    patch_layers: list[int] | None = None,
    patch_token_positions: list[int] | None = None,
) -> dict[str, Any]:
    """Test non-destructive causal ablations and activation patching against a branch."""
    return get_client().branch(branch_id).intervene(
        inputs,
        zero_heads=zero_heads,
        zero_mlp_neurons=zero_mlp_neurons,
        scale_tensors=scale_tensors,
        patch_from_prompts=patch_from_prompts,
        patch_layers=patch_layers,
        patch_token_positions=patch_token_positions,
    )


def waiter_causal_scan(
    branch_id: str,
    clean_prompts: list[str],
    corrupted_prompts: list[str],
    target_token: str | None = None,
    target_token_id: int | None = None,
    granularity: str = "layer",
    layers: list[int] | None = None,
) -> dict[str, Any]:
    """Sweep layers or attention heads in one pass to localize where clean-to-corrupted patching restores target_token."""
    return get_client().branch(branch_id).causal_scan(
        clean_prompts,
        corrupted_prompts,
        target_token=target_token,
        target_token_id=target_token_id,
        granularity=granularity,
        layers=layers,
    )


def waiter_grad_probe(
    branch_id: str, examples_json: str, target_params: list[str], top_k_svd: int = 8
) -> dict[str, Any]:
    """Run a single-pass gradient probe on chosen parameters returning top-k gradient singular vectors."""
    examples = json.loads(examples_json)
    return get_client().branch(branch_id).grad_probe(examples, target_params, top_k_svd=top_k_svd)


def waiter_apply_patch(branch_id: str, patches_json: str, message: str = "patch") -> dict[str, Any]:
    """Apply one or more JSON weight patches (low_rank, nullspace_proj, neuron_patch, head_patch, scalar_scale, memit)."""
    patches = json.loads(patches_json)
    if isinstance(patches, dict):
        patches = [patches]
    return get_client().branch(branch_id).apply_patches(patches, message=message)


def waiter_import_lora(
    branch_id: str,
    repo_id: str,
    revision: str | None = None,
    subfolder: str | None = None,
    scale: float = 1.0,
    message: str | None = None,
) -> dict[str, Any]:
    """Import a Hugging Face PEFT LoRA adapter onto a Waiter branch."""
    return get_client().branch(branch_id).import_lora(
        repo_id, revision=revision, subfolder=subfolder, scale=scale, message=message
    )


def waiter_exec_python(
    branch_id: str, code: str, auto_commit: bool = True, commit_message: str = "sandbox_exec"
) -> dict[str, Any]:
    """Run sandboxed Python near VRAM with zero-copy mmap weight access."""
    return get_client().branch(branch_id).exec_python(
        code, auto_commit=auto_commit, commit_message=commit_message
    )


def waiter_sample(
    branch_id: str, prompts: list[str], max_new_tokens: int = 24, temperature: float = 0.0
) -> dict[str, Any]:
    """Sample completions from a copy-on-write branch."""
    return get_client().branch(branch_id).sample(
        prompts, max_new_tokens=max_new_tokens, temperature=temperature
    )


def waiter_logprobs(
    branch_id: str,
    items_json: str,
    top_k_logprobs: int = 0,
    use_prefix_cache: bool = True,
    compare_base: bool = False,
) -> dict[str, Any]:
    """Score exact teacher-forced logprobs on custom (prompt, target) or multiple-choice items."""
    items = json.loads(items_json)
    return get_client().branch(branch_id).logprobs(
        items, top_k_logprobs=top_k_logprobs, use_prefix_cache=use_prefix_cache, compare_base=compare_base
    )


def waiter_eval_drift(
    branch_id: str, use_prefix_cache: bool = True, prompts: list[str] | None = None
) -> dict[str, Any]:
    """Measure exact base-vs-branch KL divergence, NLL ratio, and top-1 agreement."""
    return get_client().branch(branch_id).eval_drift(use_prefix_cache=use_prefix_cache, prompts=prompts)


def waiter_export_branch(branch_id: str, out_path: str, fmt: str = "delta") -> dict[str, Any]:
    """Export branch deltas or PEFT LoRA weights to a local `.safetensors` file."""
    blob = get_client().branch(branch_id).export_safetensors(Path(out_path), fmt=fmt)
    return {"branch_id": branch_id, "out_path": str(out_path), "bytes": len(blob), "format": fmt}


# ---- 3 Core MCP Playbook Prompts ----


def inspect_and_edit(model_id: str, goal: str) -> str:
    """Core workflow playbook for inspecting weights, editing on a CoW branch, and verifying drift."""
    return (
        f"Inspect and edit {model_id} for goal: {goal}\n"
        "1. Inspect model tensors and spectra with waiter_list_tensors, waiter_tensor_svd, and waiter_project_vocab.\n"
        "2. Create an isolated branch via waiter_create_branch, then localize target layers with waiter_trace, waiter_causal_scan, or waiter_intervene.\n"
        "3. Fork the branch via waiter_fork_branch and apply a closed-form edit with waiter_apply_patch or custom PyTorch in waiter_exec_python.\n"
        "4. Verify target behavior with waiter_logprobs and waiter_sample, and check collateral KL with waiter_eval_drift.\n"
        "5. Revert if drift is too high, or export the verified patch with waiter_export_branch."
    )


def causal_localize(model_id: str, behavior: str) -> str:
    """Core workflow playbook for non-destructive causal localization across layers, heads, and neurons."""
    return (
        f"Localize which components of {model_id} drive: {behavior}\n"
        "1. Create a read-only branch with waiter_create_branch.\n"
        "2. Run waiter_trace (with logit_lens=True) on clean and contrasting prompts.\n"
        "3. Sweep clean-to-corrupted activation patching with waiter_causal_scan across layers or attention heads.\n"
        "4. Confirm necessity with non-destructive ablations via waiter_intervene (zero_heads, zero_mlp_neurons, or scale_tensors) and check exact logprobs with waiter_logprobs."
    )


def diff_and_compress(model_id: str, lora_repo_or_branch: str) -> str:
    """Core workflow playbook for diffing, reading, and low-rank compressing a weight delta."""
    return (
        f"Inspect and compress {lora_repo_or_branch} on {model_id}:\n"
        "1. Create a branch with waiter_create_branch and load the adapter with waiter_import_lora if needed.\n"
        "2. Call waiter_diff_branches to rank modified tensors by Frobenius norm, relative drift, and top singular values.\n"
        "3. Use waiter_exec_python + waiter_project_vocab to project top singular vectors into vocabulary space without running prompts.\n"
        "4. Fork candidate ranks with waiter_fork_branch, truncate via waiter_apply_patch or waiter_exec_python, and compare task logprobs and KL drift with waiter_eval_drift."
    )


CORE_MCP_TOOLS: tuple[str, ...] = (
    "waiter_list_models",
    "waiter_add_hf_model",
    "waiter_upload_custom_model",
    "waiter_list_tensors",
    "waiter_tensor_svd",
    "waiter_layer_gram",
    "waiter_project_vocab",
    "waiter_create_branch",
    "waiter_get_branch",
    "waiter_fork_branch",
    "waiter_revert_branch",
    "waiter_diff_branches",
    "waiter_trace",
    "waiter_intervene",
    "waiter_causal_scan",
    "waiter_grad_probe",
    "waiter_apply_patch",
    "waiter_import_lora",
    "waiter_exec_python",
    "waiter_sample",
    "waiter_logprobs",
    "waiter_eval_drift",
    "waiter_export_branch",
)

CORE_MCP_PROMPTS: tuple[str, ...] = (
    "inspect_and_edit",
    "causal_localize",
    "diff_and_compress",
)

_CORE_TOOL_FUNCS = {
    "waiter_list_models": waiter_list_models,
    "waiter_add_hf_model": waiter_add_hf_model,
    "waiter_upload_custom_model": waiter_upload_custom_model,
    "waiter_list_tensors": waiter_list_tensors,
    "waiter_tensor_svd": waiter_tensor_svd,
    "waiter_layer_gram": waiter_layer_gram,
    "waiter_project_vocab": waiter_project_vocab,
    "waiter_create_branch": waiter_create_branch,
    "waiter_get_branch": waiter_get_branch,
    "waiter_fork_branch": waiter_fork_branch,
    "waiter_revert_branch": waiter_revert_branch,
    "waiter_diff_branches": waiter_diff_branches,
    "waiter_trace": waiter_trace,
    "waiter_intervene": waiter_intervene,
    "waiter_causal_scan": waiter_causal_scan,
    "waiter_grad_probe": waiter_grad_probe,
    "waiter_apply_patch": waiter_apply_patch,
    "waiter_import_lora": waiter_import_lora,
    "waiter_exec_python": waiter_exec_python,
    "waiter_sample": waiter_sample,
    "waiter_logprobs": waiter_logprobs,
    "waiter_eval_drift": waiter_eval_drift,
    "waiter_export_branch": waiter_export_branch,
}

_CORE_PROMPT_FUNCS = {
    "inspect_and_edit": inspect_and_edit,
    "causal_localize": causal_localize,
    "diff_and_compress": diff_and_compress,
}


def build_mcp_server(profile: str = "core") -> MCPServer:
    """Create the Waiter Core MCP server (23 atomic primitives and 3 workflow playbooks)."""
    mode = (profile or "core").strip().lower()
    if mode != "core":
        raise ValueError(f"Unknown Waiter MCP profile '{profile}'. Expected 'core'.")
    server = MCPServer("waiter")
    for name in CORE_MCP_TOOLS:
        server.tool()(_CORE_TOOL_FUNCS[name])
    for name in CORE_MCP_PROMPTS:
        server.prompt()(_CORE_PROMPT_FUNCS[name])
    return server


def configure_mcp_profile(profile: str = "core") -> MCPServer:
    global mcp
    mcp = build_mcp_server(profile)
    return mcp


mcp = build_mcp_server(os.environ.get("WAITER_MCP_PROFILE", "core"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="waiter-mcp",
        description="Run the Waiter Core MCP server over stdio. Configure with `waiter login` or WAITER_API_KEY.",
    )
    parser.add_argument(
        "--profile",
        choices=("core",),
        default=(os.environ.get("WAITER_MCP_PROFILE") or "core").strip().lower(),
        help="Tool profile to expose (default: 'core', 23 atomic primitives).",
    )
    args = parser.parse_args(argv)
    configure_mcp_profile(args.profile).run()


if __name__ == "__main__":
    main()
