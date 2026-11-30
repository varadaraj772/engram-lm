"""Tests for multi-adapter LoRA weight merging (linear and SLERP)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from engram.train.dataset import AdapterManifest
from engram.train.merger import merge_adapters


def _create_synthetic_adapter(
    adapter_dir: Path,
    name: str,
    weight_value: float,
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "model.layers.0.self_attn.q_proj.lora_a": np.full((8, 16), weight_value, dtype=np.float32),
        "model.layers.0.self_attn.q_proj.lora_b": np.eye(16, 8, dtype=np.float32) * weight_value,
    }
    save_file(tensors, str(adapter_dir / "adapters.safetensors"))
    (adapter_dir / "adapter_config.json").write_text('{"num_layers": 24}', encoding="utf-8")
    manifest = AdapterManifest(
        name=name,
        backend="mlx",
        base_model=base_model,
        adapter_dir=str(adapter_dir),
        train_samples=50,
        valid_samples=5,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=1e-4,
        iters=300,
    )
    (adapter_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def test_linear_merge_adapters(tmp_path: Path) -> None:
    dir_a = tmp_path / "adapter_a"
    dir_b = tmp_path / "adapter_b"
    out_dir = tmp_path / "merged_linear"

    _create_synthetic_adapter(dir_a, "adapter_a", 1.0)
    _create_synthetic_adapter(dir_b, "adapter_b", 3.0)

    manifest = merge_adapters(dir_a, dir_b, out_dir, method="linear", alpha=0.25)
    assert manifest.name == "merged_linear"
    assert manifest.train_samples == 100
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "adapter_config.json").exists()

    merged_tensors = load_file(str(out_dir / "adapters.safetensors"))
    np.testing.assert_allclose(
        merged_tensors["model.layers.0.self_attn.q_proj.lora_a"],
        np.full((8, 16), 1.5, dtype=np.float32),
    )


def test_slerp_merge_adapters(tmp_path: Path) -> None:
    dir_a = tmp_path / "adapter_a"
    dir_b = tmp_path / "adapter_b"
    out_dir = tmp_path / "merged_slerp"

    _create_synthetic_adapter(dir_a, "adapter_a", 2.0)
    _create_synthetic_adapter(dir_b, "adapter_b", 4.0)

    manifest = merge_adapters(dir_a, dir_b, out_dir, method="slerp", alpha=0.5)
    assert manifest.base_model == "Qwen/Qwen2.5-1.5B-Instruct"
    merged_tensors = load_file(str(out_dir / "adapters.safetensors"))
    assert merged_tensors["model.layers.0.self_attn.q_proj.lora_a"].shape == (8, 16)


def test_merge_rejects_mismatched_base_models(tmp_path: Path) -> None:
    dir_a = tmp_path / "adapter_a"
    dir_b = tmp_path / "adapter_b"
    _create_synthetic_adapter(dir_a, "adapter_a", 1.0, base_model="Model/A")
    _create_synthetic_adapter(dir_b, "adapter_b", 1.0, base_model="Model/B")

    with pytest.raises(ValueError, match="Base model mismatch"):
        merge_adapters(dir_a, dir_b, tmp_path / "out")


def test_inplace_merge_adapters(tmp_path: Path) -> None:
    dir_a = tmp_path / "adapter_a"
    dir_b = tmp_path / "adapter_b"
    _create_synthetic_adapter(dir_a, "adapter_a", 1.0)
    _create_synthetic_adapter(dir_b, "adapter_b", 3.0)

    manifest = merge_adapters(dir_a, dir_b, dir_a, method="slerp", alpha=0.5)
    assert manifest.adapter_dir == str(dir_a)
    assert (dir_a / "adapter_config.json").exists()
