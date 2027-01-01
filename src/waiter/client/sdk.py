"""Synchronous and asynchronous Python SDK clients for the Waiter Core API."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import resolve_credentials

SLOW_START_NOTICE_S = 8.0


class WaiterAPIError(RuntimeError):
    """Raised when Waiter returns a non-2xx HTTP error response."""

    def __init__(self, status_code: int, detail: Any):
        super().__init__(f"Waiter API error ({status_code}): {detail}")
        self.status_code = status_code
        self.detail = detail


class WaiterClient:
    """Synchronous client for the Waiter Core HTTP API."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        profile: str | None = None,
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ):
        resolved_url, resolved_key, _ = resolve_credentials(
            base_url=base_url,
            api_key=api_key,
            profile=profile,
        )
        self.base_url = resolved_url.rstrip("/")
        self.api_key = resolved_key
        self.timeout = timeout
        self._slow_start_noted = False
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def __enter__(self) -> "WaiterClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _note_slow_start(self) -> None:
        if not self._slow_start_noted:
            self._slow_start_noted = True
            print(
                "waiter: the GPU worker is starting; the first call after idle can take a while.",
                file=sys.stderr,
                flush=True,
            )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        raw_body: bytes | None = None,
        expect_bytes: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {"headers": self._headers()}
        if params:
            kwargs["params"] = params
        if json_body is not None:
            kwargs["json"] = json_body
        if raw_body is not None:
            kwargs["content"] = raw_body

        timer: threading.Timer | None = None
        if not self._slow_start_noted:
            timer = threading.Timer(SLOW_START_NOTICE_S, self._note_slow_start)
            timer.daemon = True
            timer.start()
        try:
            resp = self._client.request(method, path, **kwargs)
        finally:
            if timer is not None:
                timer.cancel()

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise WaiterAPIError(resp.status_code, detail)
        return resp.content if expect_bytes else resp.json()

    # ---- Account, keys, and server health ----

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/v1/health")

    def catalog(self) -> dict[str, Any]:
        return self._request("GET", "/v1/catalog")

    def account(self) -> dict[str, Any]:
        return self._request("GET", "/v1/account")

    def ledger(self, *, limit: int = 50) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/ledger", params={"limit": limit})

    def list_keys(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/keys")

    def create_key(
        self,
        name: str = "default",
        *,
        spend_limit_usd: float | None = None,
        allowed_models: list[str] | None = None,
        scopes: list[str] | None = None,
        expires_in_days: int | None = None,
        expires_at: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"name": name}
        if spend_limit_usd is not None:
            body["spend_limit_usd"] = spend_limit_usd
        if allowed_models is not None:
            body["allowed_models"] = allowed_models
        if scopes is not None:
            body["scopes"] = scopes
        if expires_in_days is not None:
            body["expires_in_days"] = expires_in_days
        if expires_at is not None:
            body["expires_at"] = expires_at
        return self._request("POST", "/v1/keys", json_body=body)

    def update_key(self, key_id: str, **fields: Any) -> dict[str, Any]:
        return self._request("PATCH", f"/v1/keys/{key_id}", json_body=fields)

    def revoke_key(self, key_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/v1/keys/{key_id}")

    # ---- Models and read-only base inspection ----

    def list_models(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/models")

    def load_model(
        self, model_id: str, *, alias: str | None = None, precompute_caches: bool = False
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/models/load",
            json_body={"model_id": model_id, "alias": alias, "precompute_caches": precompute_caches},
        )

    def wait_ready(
        self,
        model_id: str | None = None,
        *,
        timeout_s: float = 120.0,
        poll_interval_s: float = 2.0,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                status = self.health()
                if model_id is None:
                    return status
                loaded = status.get("loaded_models") or status.get("models") or []
                if any((m == model_id) or (isinstance(m, dict) and m.get("model_id") == model_id) for m in loaded):
                    return status
                if on_progress is not None:
                    on_progress(f"waiting for {model_id}")
            except Exception as exc:
                if on_progress is not None:
                    on_progress(f"waiting ({exc})")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Waiter model {model_id or 'server'} after {timeout_s:.0f}s.")
            time.sleep(poll_interval_s)

    def list_custom_models(self, *, include_uploading: bool = False) -> list[dict[str, Any]]:
        params = {"include_uploading": "true"} if include_uploading else None
        return self._request("GET", "/v1/custom_models", params=params)

    def get_custom_model(self, model_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/custom_models/{model_id}")

    def add_hf_model(
        self,
        repo_id_or_url: str,
        *,
        display_name: str | None = None,
        revision: str | None = None,
        hf_token: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"repo_id": repo_id_or_url}
        if display_name:
            body["display_name"] = display_name
        if revision:
            body["revision"] = revision
        if hf_token:
            body["hf_token"] = hf_token
        return self._request("POST", "/v1/custom_models/huggingface", json_body=body)

    def delete_custom_model(self, model_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/v1/custom_models/{model_id}")

    def upload_custom_model(
        self,
        local_dir: str | Path,
        *,
        display_name: str | None = None,
        chunk_size: int = 8 * 1024 * 1024,
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, Any]:
        from .model_validation import validate_local_model_dir

        root = Path(local_dir).expanduser().resolve()
        report = validate_local_model_dir(root)
        files = report["files"]
        name = (display_name or root.name or "custom-model").strip()
        init_res = self._request(
            "POST",
            "/v1/custom_models/upload/init",
            json_body={"display_name": name, "files": files},
        )
        model_id = init_res["model_id"]
        eff_chunk = max(1024, min(int(chunk_size), int(init_res.get("chunk_size_bytes") or chunk_size)))
        for item in files:
            fname = item["name"]
            total_size = int(item["size"])
            fpath = root / fname
            offset = 0
            with fpath.open("rb") as fh:
                while True:
                    chunk = fh.read(eff_chunk)
                    if not chunk and offset > 0:
                        break
                    self._request(
                        "PUT",
                        f"/v1/custom_models/{model_id}/files/{fname}",
                        params={"offset": offset, "total_size": total_size},
                        raw_body=chunk,
                    )
                    offset += len(chunk)
                    if on_progress is not None:
                        on_progress(fname, offset, total_size)
                    if total_size == 0 or offset >= total_size:
                        break
        return self._request("POST", f"/v1/custom_models/{model_id}/finalize")

    def list_tensors(self, model_id: str) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/model_ops/tensors", params={"model_id": model_id})

    def tensor_svd(
        self, model_id: str, param: str, *, top_k: int = 16, include_vectors: bool = False
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/v1/model_ops/svd",
            params={"model_id": model_id, "param": param, "top_k": top_k, "include_vectors": include_vectors},
        )

    def layer_gram(
        self,
        model_id: str,
        layer: int,
        *,
        kind: str = "mlp_in",
        top_k_eigs: int = 16,
        include_matrix: bool = False,
        prompts: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model_id": model_id,
            "layer": layer,
            "kind": kind,
            "top_k_eigs": top_k_eigs,
            "include_matrix": include_matrix,
        }
        if prompts is not None:
            body["prompts"] = prompts
        return self._request("POST", "/v1/model_ops/gram", json_body=body)

    def project_vocab(
        self, model_id: str, vector: list[float], *, apply_final_norm: bool = True, top_k: int = 16
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/model_ops/project_vocab",
            json_body={
                "model_id": model_id,
                "vector": vector,
                "apply_final_norm": apply_final_norm,
                "top_k": top_k,
            },
        )

    def tokenize(self, model_id: str, texts: list[str]) -> dict[str, Any]:
        return self._request("POST", "/v1/model_ops/tokenize", json_body={"model_id": model_id, "texts": texts})

    # ---- Copy-on-write branches and batched evaluation ----

    def create_branch(self, model_id: str, *, name: str | None = None) -> "BranchSession":
        info = self._request("POST", "/v1/branches", json_body={"model_id": model_id, "name": name})
        return BranchSession(self, info)

    def list_branches(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/branches")

    def branch(self, branch_id: str) -> "BranchSession":
        info = self._request("GET", f"/v1/branches/{branch_id}")
        return BranchSession(self, info)

    def batch_sample(
        self,
        items: list[tuple["BranchSession | str", list[str]]],
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        payload = [
            {"branch_id": b.branch_id if isinstance(b, BranchSession) else b, "prompts": prompts}
            for b, prompts in items
        ]
        return self._request(
            "POST",
            "/v1/batch/sample",
            json_body={"items": payload, "max_new_tokens": max_new_tokens, "temperature": temperature},
        )

    def batch_score(
        self,
        items: list[tuple["BranchSession | str", list[dict[str, Any]]]],
        *,
        use_prefix_cache: bool = True,
    ) -> dict[str, Any]:
        payload = [
            {"branch_id": b.branch_id if isinstance(b, BranchSession) else b, "items": b_items}
            for b, b_items in items
        ]
        return self._request(
            "POST",
            "/v1/batch/score",
            json_body={"items": payload, "use_prefix_cache": use_prefix_cache},
        )

    def chat_completions(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        n: int = 1,
        stop: list[str] | str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": n,
        }
        if stop is not None:
            body["stop"] = stop
        return self._request("POST", "/v1/chat/completions", json_body=body)

    def completions(
        self,
        prompt: str | list[str],
        *,
        model: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        n: int = 1,
        stop: list[str] | str | None = None,
        echo: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": n,
            "echo": echo,
        }
        if stop is not None:
            body["stop"] = stop
        return self._request("POST", "/v1/completions", json_body=body)

    def get_shared(self, share_token: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/shared/{share_token}")


class BranchSession:
    """Ergonomic handle for a single copy-on-write Waiter weight branch."""

    def __init__(self, client: WaiterClient, info: dict[str, Any]):
        self.client = client
        self.info = info
        self.branch_id: str = info["branch_id"]

    @property
    def head_commit_id(self) -> str:
        return str(self.info.get("head_commit_id") or "")

    def refresh(self) -> dict[str, Any]:
        self.info = self.client._request("GET", f"/v1/branches/{self.branch_id}")
        return self.info

    def delete(self) -> dict[str, Any]:
        return self.client._request("DELETE", f"/v1/branches/{self.branch_id}")

    def fork(self, *, name: str | None = None) -> "BranchSession":
        info = self.client._request("POST", f"/v1/branches/{self.branch_id}/fork", json_body={"name": name})
        return BranchSession(self.client, info)

    def checkout(self, commit_id: str) -> dict[str, Any]:
        out = self.client._request(
            "POST", f"/v1/branches/{self.branch_id}/checkout", json_body={"commit_id": commit_id}
        )
        self.refresh()
        return out

    def revert(self) -> dict[str, Any]:
        out = self.client._request("POST", f"/v1/branches/{self.branch_id}/revert")
        self.refresh()
        return out

    def reset(self, commit_id: str | None = None) -> dict[str, Any]:
        out = self.client._request("POST", f"/v1/branches/{self.branch_id}/reset", json_body={"commit_id": commit_id})
        self.refresh()
        return out

    def apply_patches(self, patches: list[dict[str, Any]], *, message: str = "patch") -> dict[str, Any]:
        out = self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/patches",
            json_body={"patches": patches, "message": message},
        )
        self.refresh()
        return out

    def apply_low_rank(
        self, param: str, U: list[list[float]], V: list[list[float]], *, alpha: float = 1.0, message: str = "low_rank"
    ) -> dict[str, Any]:
        return self.apply_patches(
            [{"kind": "low_rank", "param": param, "U": U, "V": V, "alpha": alpha}], message=message
        )

    def erase_subspace(
        self, param: str, Q: list[list[float]], *, side: str = "in", message: str = "nullspace_proj"
    ) -> dict[str, Any]:
        return self.apply_patches([{"kind": "nullspace_proj", "param": param, "Q": Q, "side": side}], message=message)

    def patch_neurons(
        self,
        layer: int,
        indices: list[int],
        *,
        component: str = "down",
        mode: str = "zero",
        scales: list[float] | None = None,
        values: list[list[float]] | None = None,
        message: str = "neuron_patch",
    ) -> dict[str, Any]:
        return self.apply_patches(
            [
                {
                    "kind": "neuron_patch",
                    "layer": layer,
                    "component": component,
                    "indices": indices,
                    "mode": mode,
                    "scales": scales,
                    "values": values,
                }
            ],
            message=message,
        )

    def patch_heads(
        self,
        layer: int,
        heads: list[int],
        *,
        proj: str = "o",
        mode: str = "zero",
        scale: float = 0.0,
        message: str = "head_patch",
    ) -> dict[str, Any]:
        return self.apply_patches(
            [{"kind": "head_patch", "layer": layer, "proj": proj, "heads": heads, "mode": mode, "scale": scale}],
            message=message,
        )

    def scale_param(self, param: str, scale: float, *, message: str = "scalar_scale") -> dict[str, Any]:
        return self.apply_patches([{"kind": "scalar_scale", "param": param, "scale": scale}], message=message)

    def apply_memit(
        self,
        layer: int | None = None,
        facts: list[dict[str, Any]] | None = None,
        *,
        layers: list[int] | None = None,
        lambda_cov: float = 200.0,
        omega: float = 60.0,
        target_margin: float = 5.5,
        message: str = "memit",
    ) -> dict[str, Any]:
        return self.apply_patches(
            [
                {
                    "kind": "memit",
                    "layer": layer,
                    "layers": layers,
                    "facts": facts or [],
                    "lambda_cov": lambda_cov,
                    "omega": omega,
                    "target_margin": target_margin,
                }
            ],
            message=message,
        )

    def upload_safetensors(self, data: bytes, *, message: str = "upload_safetensors") -> dict[str, Any]:
        out = self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/upload_safetensors",
            params={"message": message},
            raw_body=data,
        )
        self.refresh()
        return out

    def export_safetensors(self, out_path: str | Path | None = None, *, fmt: str = "delta") -> bytes:
        blob = self.client._request(
            "GET",
            f"/v1/branches/{self.branch_id}/export",
            params={"format": fmt},
            expect_bytes=True,
        )
        if out_path is not None:
            Path(out_path).write_bytes(blob)
        return blob

    def exec_python(
        self,
        code: str,
        *,
        auto_commit: bool = True,
        commit_message: str = "sandbox_exec",
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        out = self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/sandbox_exec",
            json_body={
                "code": code,
                "auto_commit": auto_commit,
                "commit_message": commit_message,
                "timeout_s": timeout_s,
            },
        )
        if out.get("committed_commit_id"):
            self.refresh()
        return out

    def trace(
        self, inputs: list[str], *, layers: list[int] | None = None, top_k: int = 8, logit_lens: bool = False
    ) -> dict[str, Any]:
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/trace",
            json_body={"inputs": inputs, "layers": layers, "top_k": top_k, "logit_lens": logit_lens},
        )

    def intervene(
        self,
        inputs: list[str],
        *,
        zero_heads: list[list[int]] | None = None,
        zero_mlp_neurons: list[list[int]] | None = None,
        scale_tensors: dict[str, float] | None = None,
        add_residual_vectors: dict[int, list[float]] | None = None,
        patch_from_prompts: list[str] | None = None,
        patch_layers: list[int] | None = None,
        patch_token_positions: list[int] | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "inputs": inputs,
            "zero_heads": zero_heads or [],
            "zero_mlp_neurons": zero_mlp_neurons or [],
            "scale_tensors": scale_tensors or {},
            "add_residual_vectors": {int(k): v for k, v in (add_residual_vectors or {}).items()},
            "top_k": top_k,
        }
        if patch_from_prompts is not None:
            body["patch_from_prompts"] = patch_from_prompts
        if patch_layers is not None:
            body["patch_layers"] = patch_layers
        if patch_token_positions is not None:
            body["patch_token_positions"] = patch_token_positions
        return self.client._request("POST", f"/v1/branches/{self.branch_id}/intervene", json_body=body)

    def sample(
        self, prompts: list[str], *, max_new_tokens: int = 24, temperature: float = 0.0, top_p: float = 1.0
    ) -> dict[str, Any]:
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/sample",
            json_body={
                "prompts": prompts,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        )

    def eval_drift(self, *, use_prefix_cache: bool = True, prompts: list[str] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"use_prefix_cache": use_prefix_cache}
        if prompts is not None:
            body["prompts"] = prompts
        return self.client._request("POST", f"/v1/branches/{self.branch_id}/eval_drift", json_body=body)

    def grad_probe(
        self, examples: list[dict[str, Any]], target_params: list[str], *, top_k_svd: int = 8
    ) -> dict[str, Any]:
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/grad_probe",
            json_body={"examples": examples, "target_params": target_params, "top_k_svd": top_k_svd},
        )

    def logprobs(
        self,
        items: list[dict[str, Any]],
        *,
        top_k_logprobs: int = 0,
        use_prefix_cache: bool = True,
        compare_base: bool = False,
    ) -> dict[str, Any]:
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/logprobs",
            json_body={
                "items": items,
                "top_k_logprobs": top_k_logprobs,
                "use_prefix_cache": use_prefix_cache,
                "compare_base": compare_base,
            },
        )

    def causal_scan(
        self,
        clean_prompts: list[str],
        corrupted_prompts: list[str],
        *,
        target_token: str | None = None,
        target_token_id: int | None = None,
        granularity: str = "layer",
        layers: list[int] | None = None,
    ) -> dict[str, Any]:
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/causal_scan",
            json_body={
                "clean_prompts": clean_prompts,
                "corrupted_prompts": corrupted_prompts,
                "target_token": target_token,
                "target_token_id": target_token_id,
                "granularity": granularity,
                "layers": layers,
            },
        )

    def top_neurons(
        self,
        positive_prompts: list[str],
        negative_prompts: list[str],
        *,
        layers: list[int] | None = None,
        top_k: int = 32,
        token_position: str = "last",
    ) -> dict[str, Any]:
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/top_neurons",
            json_body={
                "positive_prompts": positive_prompts,
                "negative_prompts": negative_prompts,
                "layers": layers,
                "top_k": top_k,
                "token_position": token_position,
            },
        )

    def extract_direction(
        self,
        positive_prompts: list[str],
        negative_prompts: list[str],
        *,
        layers: list[int] | None = None,
        method: str = "mean_diff",
        token_position: str = "last",
        normalize: bool = True,
        project_vocab_top_k: int = 8,
    ) -> dict[str, Any]:
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/extract_direction",
            json_body={
                "positive_prompts": positive_prompts,
                "negative_prompts": negative_prompts,
                "layers": layers,
                "method": method,
                "token_position": token_position,
                "normalize": normalize,
                "project_vocab_top_k": project_vocab_top_k,
            },
        )

    def diff(self, other_branch: "BranchSession | str | None" = None, *, top_k_sv: int = 4) -> dict[str, Any]:
        other_id = other_branch.branch_id if isinstance(other_branch, BranchSession) else other_branch
        return self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/diff",
            json_body={"other_branch_id": other_id, "top_k_sv": top_k_sv},
        )

    def merge(
        self,
        source_branches: list["BranchSession | str"],
        *,
        weights: list[float] | None = None,
        method: str = "linear",
        ties_density: float = 0.5,
        max_rank: int | None = None,
        message: str = "merge",
    ) -> dict[str, Any]:
        ids = [b.branch_id if isinstance(b, BranchSession) else b for b in source_branches]
        out = self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/merge",
            json_body={
                "source_branch_ids": ids,
                "weights": weights,
                "method": method,
                "ties_density": ties_density,
                "max_rank": max_rank,
                "message": message,
            },
        )
        self.refresh()
        return out

    def import_lora(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        subfolder: str | None = None,
        scale: float = 1.0,
        message: str | None = None,
    ) -> dict[str, Any]:
        out = self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/import_lora",
            json_body={
                "repo_id": repo_id,
                "revision": revision,
                "subfolder": subfolder,
                "scale": scale,
                "message": message,
            },
        )
        self.refresh()
        return out

    def chat_completions(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        n: int = 1,
        stop: list[str] | str | None = None,
    ) -> dict[str, Any]:
        return self.client.chat_completions(
            messages,
            model=f"branch:{self.branch_id}",
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            n=n,
            stop=stop,
        )

    def share(self) -> dict[str, Any]:
        return self.client._request("POST", f"/v1/branches/{self.branch_id}/share")

    def unshare(self) -> dict[str, Any]:
        return self.client._request("DELETE", f"/v1/branches/{self.branch_id}/share")

    def events(self, *, limit: int = 30) -> dict[str, Any]:
        return self.client._request("GET", f"/v1/branches/{self.branch_id}/events", params={"limit": limit})


class AsyncWaiterClient:
    """Asynchronous client for the Waiter Core HTTP API."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        profile: str | None = None,
        timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        resolved_url, resolved_key, _ = resolve_credentials(
            base_url=base_url,
            api_key=api_key,
            profile=profile,
        )
        self.base_url = resolved_url.rstrip("/")
        self.api_key = resolved_key
        self.timeout = timeout
        self._slow_start_noted = False
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=transport)

    async def __aenter__(self) -> "AsyncWaiterClient":
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        raw_body: bytes | None = None,
        expect_bytes: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {"headers": self._headers()}
        if params:
            kwargs["params"] = params
        if json_body is not None:
            kwargs["json"] = json_body
        if raw_body is not None:
            kwargs["content"] = raw_body

        async def _slow_notice() -> None:
            await asyncio.sleep(SLOW_START_NOTICE_S)
            if not self._slow_start_noted:
                self._slow_start_noted = True
                print(
                    "waiter: the GPU worker is starting; the first call after idle can take a while.",
                    file=sys.stderr,
                    flush=True,
                )

        timer_task = None if self._slow_start_noted else asyncio.create_task(_slow_notice())
        try:
            resp = await self._client.request(method, path, **kwargs)
        finally:
            if timer_task is not None:
                timer_task.cancel()

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise WaiterAPIError(resp.status_code, detail)
        return resp.content if expect_bytes else resp.json()

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/v1/health")

    async def catalog(self) -> dict[str, Any]:
        return await self._request("GET", "/v1/catalog")

    async def account(self) -> dict[str, Any]:
        return await self._request("GET", "/v1/account")

    async def ledger(self, *, limit: int = 50) -> list[dict[str, Any]]:
        return await self._request("GET", "/v1/ledger", params={"limit": limit})

    async def list_keys(self) -> list[dict[str, Any]]:
        return await self._request("GET", "/v1/keys")

    async def create_key(self, name: str = "default", **kwargs: Any) -> dict[str, Any]:
        body = {"name": name, **{k: v for k, v in kwargs.items() if v is not None}}
        return await self._request("POST", "/v1/keys", json_body=body)

    async def update_key(self, key_id: str, **fields: Any) -> dict[str, Any]:
        return await self._request("PATCH", f"/v1/keys/{key_id}", json_body=fields)

    async def revoke_key(self, key_id: str) -> dict[str, Any]:
        return await self._request("DELETE", f"/v1/keys/{key_id}")

    async def list_models(self) -> list[dict[str, Any]]:
        return await self._request("GET", "/v1/models")

    async def load_model(
        self, model_id: str, *, alias: str | None = None, precompute_caches: bool = False
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/models/load",
            json_body={"model_id": model_id, "alias": alias, "precompute_caches": precompute_caches},
        )

    async def list_custom_models(self, *, include_uploading: bool = False) -> list[dict[str, Any]]:
        params = {"include_uploading": "true"} if include_uploading else None
        return await self._request("GET", "/v1/custom_models", params=params)

    async def add_hf_model(
        self,
        repo_id_or_url: str,
        *,
        display_name: str | None = None,
        revision: str | None = None,
        hf_token: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"repo_id": repo_id_or_url}
        if display_name:
            body["display_name"] = display_name
        if revision:
            body["revision"] = revision
        if hf_token:
            body["hf_token"] = hf_token
        return await self._request("POST", "/v1/custom_models/huggingface", json_body=body)

    async def delete_custom_model(self, model_id: str) -> dict[str, Any]:
        return await self._request("DELETE", f"/v1/custom_models/{model_id}")

    async def list_tensors(self, model_id: str) -> list[dict[str, Any]]:
        return await self._request("GET", "/v1/model_ops/tensors", params={"model_id": model_id})

    async def tensor_svd(
        self, model_id: str, param: str, *, top_k: int = 16, include_vectors: bool = False
    ) -> dict[str, Any]:
        return await self._request(
            "GET",
            "/v1/model_ops/svd",
            params={"model_id": model_id, "param": param, "top_k": top_k, "include_vectors": include_vectors},
        )

    async def layer_gram(
        self,
        model_id: str,
        layer: int,
        *,
        kind: str = "mlp_in",
        top_k_eigs: int = 16,
        include_matrix: bool = False,
        prompts: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model_id": model_id,
            "layer": layer,
            "kind": kind,
            "top_k_eigs": top_k_eigs,
            "include_matrix": include_matrix,
        }
        if prompts is not None:
            body["prompts"] = prompts
        return await self._request("POST", "/v1/model_ops/gram", json_body=body)

    async def project_vocab(
        self, model_id: str, vector: list[float], *, apply_final_norm: bool = True, top_k: int = 16
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/v1/model_ops/project_vocab",
            json_body={
                "model_id": model_id,
                "vector": vector,
                "apply_final_norm": apply_final_norm,
                "top_k": top_k,
            },
        )

    async def tokenize(self, model_id: str, texts: list[str]) -> dict[str, Any]:
        return await self._request("POST", "/v1/model_ops/tokenize", json_body={"model_id": model_id, "texts": texts})

    async def create_branch(self, model_id: str, *, name: str | None = None) -> "AsyncBranchSession":
        info = await self._request("POST", "/v1/branches", json_body={"model_id": model_id, "name": name})
        return AsyncBranchSession(self, info)

    async def list_branches(self) -> list[dict[str, Any]]:
        return await self._request("GET", "/v1/branches")

    async def branch(self, branch_id: str) -> "AsyncBranchSession":
        info = await self._request("GET", f"/v1/branches/{branch_id}")
        return AsyncBranchSession(self, info)

    async def batch_sample(
        self,
        items: list[tuple["AsyncBranchSession | str", list[str]]],
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        payload = [
            {"branch_id": b.branch_id if isinstance(b, AsyncBranchSession) else b, "prompts": prompts}
            for b, prompts in items
        ]
        return await self._request(
            "POST",
            "/v1/batch/sample",
            json_body={"items": payload, "max_new_tokens": max_new_tokens, "temperature": temperature},
        )

    async def batch_score(
        self,
        items: list[tuple["AsyncBranchSession | str", list[dict[str, Any]]]],
        *,
        use_prefix_cache: bool = True,
    ) -> dict[str, Any]:
        payload = [
            {"branch_id": b.branch_id if isinstance(b, AsyncBranchSession) else b, "items": b_items}
            for b, b_items in items
        ]
        return await self._request(
            "POST",
            "/v1/batch/score",
            json_body={"items": payload, "use_prefix_cache": use_prefix_cache},
        )

    async def chat_completions(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        n: int = 1,
        stop: list[str] | str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": n,
        }
        if stop is not None:
            body["stop"] = stop
        return await self._request("POST", "/v1/chat/completions", json_body=body)


class AsyncBranchSession:
    """Async handle for a single copy-on-write Waiter weight branch."""

    def __init__(self, client: AsyncWaiterClient, info: dict[str, Any]):
        self.client = client
        self.info = info
        self.branch_id: str = info["branch_id"]

    @property
    def head_commit_id(self) -> str:
        return str(self.info.get("head_commit_id") or "")

    async def refresh(self) -> dict[str, Any]:
        self.info = await self.client._request("GET", f"/v1/branches/{self.branch_id}")
        return self.info

    async def delete(self) -> dict[str, Any]:
        return await self.client._request("DELETE", f"/v1/branches/{self.branch_id}")

    async def fork(self, *, name: str | None = None) -> "AsyncBranchSession":
        info = await self.client._request("POST", f"/v1/branches/{self.branch_id}/fork", json_body={"name": name})
        return AsyncBranchSession(self.client, info)

    async def checkout(self, commit_id: str) -> dict[str, Any]:
        out = await self.client._request(
            "POST", f"/v1/branches/{self.branch_id}/checkout", json_body={"commit_id": commit_id}
        )
        await self.refresh()
        return out

    async def revert(self) -> dict[str, Any]:
        out = await self.client._request("POST", f"/v1/branches/{self.branch_id}/revert")
        await self.refresh()
        return out

    async def reset(self, commit_id: str | None = None) -> dict[str, Any]:
        out = await self.client._request(
            "POST", f"/v1/branches/{self.branch_id}/reset", json_body={"commit_id": commit_id}
        )
        await self.refresh()
        return out

    async def apply_patches(self, patches: list[dict[str, Any]], *, message: str = "patch") -> dict[str, Any]:
        out = await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/patches",
            json_body={"patches": patches, "message": message},
        )
        await self.refresh()
        return out

    async def apply_memit(
        self,
        layer: int | None = None,
        facts: list[dict[str, Any]] | None = None,
        *,
        layers: list[int] | None = None,
        lambda_cov: float = 200.0,
        omega: float = 60.0,
        target_margin: float = 5.5,
        message: str = "memit",
    ) -> dict[str, Any]:
        return await self.apply_patches(
            [
                {
                    "kind": "memit",
                    "layer": layer,
                    "layers": layers,
                    "facts": facts or [],
                    "lambda_cov": lambda_cov,
                    "omega": omega,
                    "target_margin": target_margin,
                }
            ],
            message=message,
        )

    async def patch_heads(
        self, layer: int, heads: list[int], *, proj: str = "o", mode: str = "zero", scale: float = 0.0, message: str = "head_patch"
    ) -> dict[str, Any]:
        return await self.apply_patches(
            [{"kind": "head_patch", "layer": layer, "proj": proj, "heads": heads, "mode": mode, "scale": scale}],
            message=message,
        )

    async def patch_neurons(
        self, layer: int, indices: list[int], *, component: str = "down", mode: str = "zero", scales: list[float] | None = None, message: str = "neuron_patch"
    ) -> dict[str, Any]:
        return await self.apply_patches(
            [{"kind": "neuron_patch", "layer": layer, "component": component, "indices": indices, "mode": mode, "scales": scales}],
            message=message,
        )

    async def export_safetensors(self, out_path: str | Path | None = None, *, fmt: str = "delta") -> bytes:
        blob = await self.client._request(
            "GET",
            f"/v1/branches/{self.branch_id}/export",
            params={"format": fmt},
            expect_bytes=True,
        )
        if out_path is not None:
            Path(out_path).write_bytes(blob)
        return blob

    async def exec_python(
        self, code: str, *, auto_commit: bool = True, commit_message: str = "sandbox_exec", timeout_s: float | None = None
    ) -> dict[str, Any]:
        out = await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/sandbox_exec",
            json_body={
                "code": code,
                "auto_commit": auto_commit,
                "commit_message": commit_message,
                "timeout_s": timeout_s,
            },
        )
        if out.get("committed_commit_id"):
            await self.refresh()
        return out

    async def trace(
        self, inputs: list[str], *, layers: list[int] | None = None, top_k: int = 8, logit_lens: bool = False
    ) -> dict[str, Any]:
        return await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/trace",
            json_body={"inputs": inputs, "layers": layers, "top_k": top_k, "logit_lens": logit_lens},
        )

    async def intervene(
        self,
        inputs: list[str],
        *,
        zero_heads: list[list[int]] | None = None,
        zero_mlp_neurons: list[list[int]] | None = None,
        scale_tensors: dict[str, float] | None = None,
        patch_from_prompts: list[str] | None = None,
        patch_layers: list[int] | None = None,
        patch_token_positions: list[int] | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "inputs": inputs,
            "zero_heads": zero_heads or [],
            "zero_mlp_neurons": zero_mlp_neurons or [],
            "scale_tensors": scale_tensors or {},
            "top_k": top_k,
        }
        if patch_from_prompts is not None:
            body["patch_from_prompts"] = patch_from_prompts
        if patch_layers is not None:
            body["patch_layers"] = patch_layers
        if patch_token_positions is not None:
            body["patch_token_positions"] = patch_token_positions
        return await self.client._request("POST", f"/v1/branches/{self.branch_id}/intervene", json_body=body)

    async def causal_scan(
        self,
        clean_prompts: list[str],
        corrupted_prompts: list[str],
        *,
        target_token: str | None = None,
        target_token_id: int | None = None,
        granularity: str = "layer",
        layers: list[int] | None = None,
    ) -> dict[str, Any]:
        return await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/causal_scan",
            json_body={
                "clean_prompts": clean_prompts,
                "corrupted_prompts": corrupted_prompts,
                "target_token": target_token,
                "target_token_id": target_token_id,
                "granularity": granularity,
                "layers": layers,
            },
        )

    async def grad_probe(
        self, examples: list[dict[str, Any]], target_params: list[str], *, top_k_svd: int = 8
    ) -> dict[str, Any]:
        return await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/grad_probe",
            json_body={"examples": examples, "target_params": target_params, "top_k_svd": top_k_svd},
        )

    async def diff(self, other_branch: "AsyncBranchSession | str | None" = None, *, top_k_sv: int = 4) -> dict[str, Any]:
        other_id = other_branch.branch_id if isinstance(other_branch, AsyncBranchSession) else other_branch
        return await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/diff",
            json_body={"other_branch_id": other_id, "top_k_sv": top_k_sv},
        )

    async def import_lora(
        self, repo_id: str, *, revision: str | None = None, subfolder: str | None = None, scale: float = 1.0, message: str | None = None
    ) -> dict[str, Any]:
        out = await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/import_lora",
            json_body={
                "repo_id": repo_id,
                "revision": revision,
                "subfolder": subfolder,
                "scale": scale,
                "message": message,
            },
        )
        await self.refresh()
        return out

    async def sample(
        self, prompts: list[str], *, max_new_tokens: int = 24, temperature: float = 0.0, top_p: float = 1.0
    ) -> dict[str, Any]:
        return await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/sample",
            json_body={
                "prompts": prompts,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        )

    async def logprobs(
        self, items: list[dict[str, Any]], *, top_k_logprobs: int = 0, use_prefix_cache: bool = True, compare_base: bool = False
    ) -> dict[str, Any]:
        return await self.client._request(
            "POST",
            f"/v1/branches/{self.branch_id}/logprobs",
            json_body={
                "items": items,
                "top_k_logprobs": top_k_logprobs,
                "use_prefix_cache": use_prefix_cache,
                "compare_base": compare_base,
            },
        )

    async def eval_drift(self, *, use_prefix_cache: bool = True, prompts: list[str] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"use_prefix_cache": use_prefix_cache}
        if prompts is not None:
            body["prompts"] = prompts
        return await self.client._request("POST", f"/v1/branches/{self.branch_id}/eval_drift", json_body=body)
