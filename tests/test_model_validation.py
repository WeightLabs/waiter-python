"""Tests for pure-Python SafeTensors and Hugging Face CausalLM upload validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from waiter.client.model_validation import (
    parse_huggingface_source,
    validate_local_model_dir,
    validate_upload_filename,
)


def _write_minimal_safetensors(path: Path) -> None:
    header = {
        "model.embed_tokens.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
        "model.layers.0.mlp.down_proj.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [64, 128]},
    }
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + (b"\x00" * 128))


def test_parse_huggingface_source():
    assert parse_huggingface_source("Qwen/Qwen2.5-7B-Instruct") == ("Qwen/Qwen2.5-7B-Instruct", None)
    assert parse_huggingface_source("https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main") == (
        "Qwen/Qwen2.5-7B-Instruct",
        "main",
    )
    with pytest.raises(ValueError):
        parse_huggingface_source("https://evil.example.com/org/model")


def test_validate_upload_filename_blocks_pickle_and_code():
    assert validate_upload_filename("model.safetensors") == "model.safetensors"
    with pytest.raises(ValueError, match="Pickle"):
        validate_upload_filename("pytorch_model.bin")
    with pytest.raises(ValueError, match="Custom code"):
        validate_upload_filename("modeling_custom.py")


def test_validate_local_model_dir_accepts_clean_causallm(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "num_hidden_layers": 1, "hidden_size": 4, "vocab_size": 4}),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    _write_minimal_safetensors(tmp_path / "model.safetensors")

    report = validate_local_model_dir(tmp_path)
    assert report["valid"] is True
    assert report["pickle_free"] is True
    assert report["model_type"] == "qwen2"
    assert report["tensor_count"] == 2
