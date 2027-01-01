"""Pure-Python SafeTensors and Hugging Face CausalLM checkpoint validation helpers.

Uses only the Python standard library (zero PyTorch or native dependencies) so
the lightweight ``weightlabs-waiter`` package can validate local checkpoints
before upload.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

CAUSAL_LM_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "llama",
        "qwen2",
        "qwen3",
        "mistral",
        "gemma",
        "gemma2",
        "olmo",
        "olmo2",
        "gpt2",
        "gpt_neo",
        "gpt_neox",
        "opt",
        "bloom",
        "falcon",
        "phi",
        "phi3",
        "starcoder2",
    }
)

BLOCKED_PICKLE_EXTS: frozenset[str] = frozenset(
    {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".npy", ".npz", ".tar", ".zip", ".gz"}
)

BLOCKED_CODE_EXTS: frozenset[str] = frozenset(
    {".py", ".pyc", ".pyo", ".so", ".dylib", ".dll", ".exe", ".sh", ".bat", ".wasm", ".js"}
)

ALLOWED_EXACT_FILES: frozenset[str] = frozenset(
    {
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "chat_template.jinja",
    }
)

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")

DTYPE_NBYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

MAX_HEADER_BYTES = 100_000_000
MAX_MODEL_BYTES = 68 * (1024**3)
MAX_PARAMS_B = 36.0
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "vocab.json")


def parse_huggingface_source(raw: str) -> tuple[str, str | None]:
    """Parse a bare Hugging Face repo ID (``org/repo``) or URL into ``(repo_id, revision)``."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Hugging Face repository ID or URL is required.")

    revision: str | None = None
    if text.startswith("http://") or text.startswith("https://"):
        parsed = urlparse(text)
        host = (parsed.hostname or "").lower()
        if host not in ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"):
            raise ValueError(
                f"Unsupported host {host!r}. Provide a Hugging Face repo ID (e.g. 'org/model') or huggingface.co URL."
            )
        parts = [p for p in parsed.path.split("/") if p]
        if any(p in (".", "..") for p in parts):
            raise ValueError("Invalid path traversal segment in Hugging Face URL.")
        if parts and parts[0] == "models":
            parts = parts[1:]
        if not parts:
            raise ValueError("Hugging Face URL is missing a repository ID.")
        if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
            repo_id = f"{parts[0]}/{parts[1]}"
            revision = parts[3]
        elif len(parts) >= 2 and parts[1] in ("tree", "blob", "resolve"):
            repo_id = parts[0]
            revision = parts[2] if len(parts) >= 3 else None
        elif len(parts) >= 2:
            repo_id = f"{parts[0]}/{parts[1]}"
        else:
            repo_id = parts[0]
    else:
        repo_id = text.split("?", 1)[0].split("#", 1)[0].strip("/")

    if ".." in repo_id or "\\" in repo_id or not HF_REPO_RE.match(repo_id):
        raise ValueError(
            f"Invalid Hugging Face repository ID {repo_id!r}. Expected 'org/model' or a single model name."
        )
    if revision is not None:
        revision = revision.strip()
        if not revision or ".." in revision or "\\" in revision or "/" in revision:
            raise ValueError(f"Invalid Hugging Face revision {revision!r}.")
    return repo_id, revision


def _file_ext(filename: str) -> str:
    lower = filename.lower()
    idx = lower.rfind(".")
    return lower[idx:] if idx != -1 else ""


def validate_upload_filename(filename: str) -> str:
    """Validate that an uploaded filename is safe and allowlisted (SafeTensors, config, or tokenizer only)."""
    name = (filename or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"Invalid filename {filename!r}: path separators and traversal segments are not allowed.")
    if not SAFE_FILENAME_RE.match(name):
        raise ValueError(f"Invalid filename {filename!r}: contains unsupported characters.")

    lower = name.lower()
    ext = _file_ext(lower)
    if ext in BLOCKED_PICKLE_EXTS:
        raise ValueError(
            f"Blocked file {name!r}: Pickle-based weight formats (.bin/.pt/.pth/.ckpt/.pkl) are blocked for "
            "security. Convert weights to SafeTensors (.safetensors)."
        )
    if ext in BLOCKED_CODE_EXTS:
        raise ValueError(
            f"Blocked file {name!r}: Custom code and binary files (.py/.so/.sh) are blocked because "
            "trust_remote_code is disabled."
        )
    if lower in ALLOWED_EXACT_FILES or lower.endswith(".safetensors"):
        return name
    raise ValueError(
        f"Unsupported file {name!r}: only SafeTensors shards (*.safetensors), config.json, "
        "model.safetensors.index.json, and tokenizer files are allowed."
    )


def parse_and_validate_safetensors_header(
    head_bytes: bytes,
    *,
    expected_file_size: int | None = None,
    filename: str = "model.safetensors",
) -> dict[str, Any]:
    """Validate the SafeTensors binary header length, JSON schema, dtypes, shapes, and byte offsets."""
    if len(head_bytes) < 8:
        raise ValueError(f"Invalid SafeTensors file {filename!r}: truncated header (< 8 bytes).")
    (header_len,) = struct.unpack("<Q", head_bytes[:8])
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise ValueError(
            f"Invalid SafeTensors file {filename!r}: header size {header_len} exceeds safe limits (1..{MAX_HEADER_BYTES})."
        )
    if len(head_bytes) < 8 + header_len:
        raise ValueError(
            f"Invalid SafeTensors file {filename!r}: incomplete header ({len(head_bytes) - 8} of {header_len} bytes available)."
        )
    raw_json = head_bytes[8 : 8 + header_len]
    try:
        header = json.loads(raw_json.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid SafeTensors file {filename!r}: malformed JSON header ({exc}).") from exc

    if not isinstance(header, dict):
        raise ValueError(f"Invalid SafeTensors file {filename!r}: header JSON must be an object.")

    intervals: list[tuple[int, int, str]] = []
    tensor_names: list[str] = []
    tensor_shapes: dict[str, list[int]] = {}
    dtypes: set[str] = set()
    param_count = 0

    for name, meta in header.items():
        if name == "__metadata__":
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid SafeTensors file {filename!r}: __metadata__ must be an object.")
            continue
        if not isinstance(name, str) or not isinstance(meta, dict):
            raise ValueError(f"Invalid SafeTensors file {filename!r}: malformed tensor entry {name!r}.")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in DTYPE_NBYTES:
            raise ValueError(f"Invalid SafeTensors file {filename!r}: unsupported dtype {dtype!r} for {name!r}.")
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            raise ValueError(f"Invalid SafeTensors file {filename!r}: invalid shape {shape!r} for {name!r}.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
        ):
            raise ValueError(f"Invalid SafeTensors file {filename!r}: invalid data_offsets for {name!r}.")

        start, end = offsets[0], offsets[1]
        if start < 0 or end < start:
            raise ValueError(f"Invalid SafeTensors file {filename!r}: negative or inverted data_offsets for {name!r}.")
        numel = math.prod(shape) if shape else 1
        expected_nbytes = numel * DTYPE_NBYTES[dtype]
        if (end - start) != expected_nbytes:
            raise ValueError(
                f"Invalid SafeTensors file {filename!r}: tensor {name!r} byte length {end - start} "
                f"does not match shape {shape} * {dtype} ({expected_nbytes})."
            )
        tensor_names.append(name)
        tensor_shapes[name] = list(shape)
        dtypes.add(dtype)
        param_count += numel
        intervals.append((start, end, name))

    if not tensor_names:
        raise ValueError(f"Invalid SafeTensors file {filename!r}: contains zero tensors.")

    intervals.sort(key=lambda it: (it[0], it[1]))
    prev_end = 0
    for start, end, name in intervals:
        if start < prev_end:
            raise ValueError(
                f"Invalid SafeTensors file {filename!r}: overlapping data_offsets for tensor {name!r}."
            )
        if end > prev_end:
            prev_end = end

    max_end = prev_end
    if expected_file_size is not None and (8 + header_len + max_end) != expected_file_size:
        raise ValueError(
            f"Invalid SafeTensors file {filename!r}: expected exact file size {8 + header_len + max_end} bytes "
            f"from header, got {expected_file_size} bytes."
        )

    return {
        "tensor_count": len(tensor_names),
        "param_count": param_count,
        "data_bytes": max_end,
        "header_bytes": header_len,
        "tensor_names": tensor_names,
        "tensor_shapes": tensor_shapes,
        "dtypes": sorted(dtypes),
    }


def validate_safetensors_file(path: Path) -> dict[str, Any]:
    """Validate a SafeTensors file on disk without loading tensor payloads into memory."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Invalid SafeTensors file {path.name!r}: file is smaller than 8 bytes.")
    with path.open("rb") as fh:
        prefix = fh.read(8)
        (header_len,) = struct.unpack("<Q", prefix)
        max_allowed = min(MAX_HEADER_BYTES, file_size - 8)
        if header_len == 0 or header_len > max_allowed:
            raise ValueError(
                f"Invalid SafeTensors file {path.name!r}: header length {header_len} exceeds safe bound {max_allowed}."
            )
        rest = fh.read(header_len)
    return parse_and_validate_safetensors_header(
        prefix + rest,
        expected_file_size=file_size,
        filename=path.name,
    )


def validate_model_config(config_data: dict[str, Any]) -> dict[str, Any]:
    """Validate a Hugging Face CausalLM ``config.json`` without executing remote code."""
    if not isinstance(config_data, dict):
        raise ValueError("config.json must be a JSON object.")
    if config_data.get("auto_map"):
        raise ValueError("Custom remote code (auto_map) is not supported because trust_remote_code is disabled.")
    model_type = str(config_data.get("model_type") or "").strip().lower()
    if model_type not in CAUSAL_LM_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Supported CausalLM architectures: {sorted(CAUSAL_LM_MODEL_TYPES)}."
        )
    return {
        "model_type": model_type,
        "task": "causal_lm",
        "modality": "text",
        "requires_tokenizer": True,
        "num_hidden_layers": config_data.get("num_hidden_layers") or config_data.get("n_layer"),
        "hidden_size": config_data.get("hidden_size") or config_data.get("n_embd"),
        "vocab_size": config_data.get("vocab_size"),
    }


def has_transformer_tensor_names(tensor_names: list[str] | set[str]) -> bool:
    """Return True when tensor names resemble a CausalLM transformer checkpoint."""
    names = list(tensor_names)
    has_embed = any("embed" in n or "wte" in n for n in names)
    has_layer0 = any(".0." in n or "layers.0" in n or "h.0" in n for n in names)
    return has_embed and has_layer0


def assign_gpu_tier(params_b: float, total_bytes: int) -> str:
    """Estimate the Waiter GPU tier for a validated checkpoint."""
    if total_bytes > MAX_MODEL_BYTES or params_b > MAX_PARAMS_B:
        raise ValueError(f"Model exceeds supported limit ({MAX_PARAMS_B:.0f}B params / {MAX_MODEL_BYTES // (1024**3)} GB).")
    if params_b <= 2.0 and total_bytes <= 6 * (1024**3):
        return "sandbox"
    if params_b <= 9.0 and total_bytes <= 22 * (1024**3):
        return "research"
    return "scale"


def validate_local_model_dir(model_dir: Path) -> dict[str, Any]:
    """Validate a local SafeTensors CausalLM checkpoint directory before upload."""
    root = Path(model_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Model directory not found: {model_dir}")

    entries = sorted(root.iterdir(), key=lambda p: p.name)
    raw_names_lower = {p.name.lower() for p in entries if p.is_file()}
    if "config.json" not in raw_names_lower and (
        "adapter_config.json" in raw_names_lower or "adapter_model.safetensors" in raw_names_lower
    ):
        raise ValueError(
            "Detected a LoRA adapter rather than a base model. Use `waiter branch import-lora` to apply an adapter onto a base model."
        )

    files: dict[str, Path] = {}
    for entry in entries:
        if entry.is_symlink():
            target = entry.resolve()
            if not str(target).startswith(str(root) + "/"):
                raise ValueError(f"Symlink {entry.name!r} escapes model directory and is not allowed.")
        if entry.is_dir():
            raise ValueError(
                f"Subdirectory {entry.name!r} is not allowed inside a model upload directory. Place all model files at the root."
            )
        safe_name = validate_upload_filename(entry.name)
        files[safe_name] = entry

    lower_map = {k.lower(): k for k in files}
    if "config.json" not in lower_map:
        raise ValueError("Missing required config.json file.")

    try:
        cfg_data = json.loads(files[lower_map["config.json"]].read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid config.json: {exc}") from exc
    cfg_info = validate_model_config(cfg_data)

    if cfg_info.get("requires_tokenizer") and not any(tok in lower_map for tok in _TOKENIZER_FILES):
        raise ValueError("Missing required tokenizer file (tokenizer.json or tokenizer_config.json).")

    sf_names = [name for name in sorted(files) if name.lower().endswith(".safetensors")]
    base_sf_names = [n for n in sf_names if n.lower() != "adapter_model.safetensors"]
    if not base_sf_names:
        raise ValueError("No SafeTensors (.safetensors) base weight files found.")

    if "model.safetensors.index.json" in lower_map:
        try:
            idx_data = json.loads(files[lower_map["model.safetensors.index.json"]].read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid model.safetensors.index.json: {exc}") from exc
        weight_map = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("model.safetensors.index.json is missing a valid weight_map.")
        shards_to_validate = sorted({str(v) for v in weight_map.values()})
        for shard in shards_to_validate:
            validate_upload_filename(shard)
            if shard not in files:
                raise ValueError(f"Missing SafeTensors shard {shard!r} referenced by model.safetensors.index.json.")
    else:
        shards_to_validate = base_sf_names

    total_params = 0
    total_tensors = 0
    total_bytes = sum(p.stat().st_size for p in files.values())
    all_dtypes: set[str] = set()
    all_tensor_names: list[str] = []
    shard_summaries: list[dict[str, Any]] = []

    for shard in shards_to_validate:
        s_path = files[shard]
        s_info = validate_safetensors_file(s_path)
        total_params += s_info["param_count"]
        total_tensors += s_info["tensor_count"]
        all_dtypes.update(s_info["dtypes"])
        all_tensor_names.extend(s_info["tensor_names"])
        shard_summaries.append(
            {
                "filename": shard,
                "size_bytes": s_path.stat().st_size,
                "tensor_count": s_info["tensor_count"],
                "param_count": s_info["param_count"],
                "dtypes": s_info["dtypes"],
            }
        )

    if not has_transformer_tensor_names(all_tensor_names):
        raise ValueError(
            "SafeTensors weights do not match a CausalLM layout (missing embedding or transformer layer 0 tensors)."
        )

    params_b = round(total_params / 1e9, 4)
    tier = assign_gpu_tier(params_b, total_bytes)
    return {
        "valid": True,
        "format": "safetensors",
        "trust_remote_code": False,
        "pickle_free": True,
        **cfg_info,
        "param_count": total_params,
        "params_b": params_b,
        "tensor_count": total_tensors,
        "total_bytes": total_bytes,
        "dtypes": sorted(all_dtypes),
        "tier": tier,
        "shards": shard_summaries,
        "files": [{"name": k, "size": files[k].stat().st_size} for k in sorted(files)],
    }
