"""Multi-adapter LoRA weight merging (linear and SLERP) for MEM."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal

import numpy as np
from safetensors.numpy import load_file, save_file

from engram.train.dataset import AdapterManifest

MergeMethod = Literal["linear", "slerp"]


def compute_proportional_alpha(prior_samples: int, delta_samples: int) -> float:
    """Sample-count heuristic for merge weight; does not establish semantic compatibility or retention."""
    if delta_samples <= 0:
        return 0.0
    safe_prior = max(0, prior_samples)
    if safe_prior == 0:
        return 0.5
    raw = delta_samples / (safe_prior + delta_samples)
    return round(min(0.5, max(0.05, raw)), 4)


def _slerp_tensor(a: np.ndarray, b: np.ndarray, t: float, dot_threshold: float = 0.9995) -> np.ndarray:
    """Spherical linear interpolation between two tensors, falling back to linear when collinear."""
    a_flat = a.astype(np.float32).ravel()
    b_flat = b.astype(np.float32).ravel()

    norm_a = float(np.linalg.norm(a_flat))
    norm_b = float(np.linalg.norm(b_flat))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return ((1.0 - t) * a + t * b).astype(a.dtype)

    unit_a = a_flat / norm_a
    unit_b = b_flat / norm_b
    dot = float(np.clip(np.dot(unit_a, unit_b), -1.0, 1.0))

    if abs(dot) > dot_threshold:
        return ((1.0 - t) * a + t * b).astype(a.dtype)

    theta_0 = float(np.arccos(dot))
    sin_theta_0 = float(np.sin(theta_0))
    theta_t = theta_0 * t
    s0 = float(np.sin(theta_0 - theta_t)) / sin_theta_0
    s1 = float(np.sin(theta_t)) / sin_theta_0

    blended_dir = s0 * unit_a + s1 * unit_b
    blended_norm = (1.0 - t) * norm_a + t * norm_b
    return (blended_dir * blended_norm).reshape(a.shape).astype(a.dtype)


def _resolve_weights_file(adapter_dir: Path) -> Path:
    for candidate in ("adapters.safetensors", "adapter_model.safetensors"):
        path = adapter_dir / candidate
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No LoRA weights file (adapters.safetensors or adapter_model.safetensors) in {adapter_dir}"
    )


def merge_adapters(
    adapter_a: Path,
    adapter_b: Path,
    out_dir: Path,
    method: MergeMethod = "linear",
    alpha: float = 0.5,
) -> AdapterManifest:
    """Merge two trained MEM LoRA adapters sharing the same base model."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    manifest_a = AdapterManifest.model_validate_json(
        (adapter_a / "manifest.json").read_text(encoding="utf-8")
    )
    manifest_b = AdapterManifest.model_validate_json(
        (adapter_b / "manifest.json").read_text(encoding="utf-8")
    )

    if manifest_a.base_model != manifest_b.base_model:
        raise ValueError(
            f"Base model mismatch: '{manifest_a.base_model}' vs '{manifest_b.base_model}'"
        )
    if manifest_a.backend != manifest_b.backend:
        raise ValueError(
            f"Backend mismatch: '{manifest_a.backend}' vs '{manifest_b.backend}'"
        )

    weights_a_path = _resolve_weights_file(adapter_a)
    weights_b_path = _resolve_weights_file(adapter_b)
    tensors_a = load_file(str(weights_a_path))
    tensors_b = load_file(str(weights_b_path))

    if set(tensors_a.keys()) != set(tensors_b.keys()):
        raise ValueError("Adapter tensor keys do not match; cannot merge incompatible adapters.")

    merged: dict[str, np.ndarray] = {}
    for key in tensors_a:
        ta = tensors_a[key]
        tb = tensors_b[key]
        if ta.shape != tb.shape:
            raise ValueError(f"Shape mismatch for tensor '{key}': {ta.shape} vs {tb.shape}")
        if method == "slerp":
            merged[key] = _slerp_tensor(ta, tb, alpha)
        else:
            merged[key] = ((1.0 - alpha) * ta.astype(np.float32) + alpha * tb.astype(np.float32)).astype(
                ta.dtype
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out_dir / weights_a_path.name))

    cfg_src = adapter_a / "adapter_config.json"
    cfg_dst = out_dir / "adapter_config.json"
    if cfg_src.exists() and cfg_src.resolve() != cfg_dst.resolve():
        shutil.copy2(cfg_src, cfg_dst)

    merged_manifest = AdapterManifest(
        name=out_dir.name,
        backend=manifest_a.backend,
        base_model=manifest_a.base_model,
        adapter_dir=str(out_dir),
        train_samples=manifest_a.train_samples + manifest_b.train_samples,
        valid_samples=manifest_a.valid_samples + manifest_b.valid_samples,
        lora_rank=manifest_a.lora_rank,
        lora_alpha=manifest_a.lora_alpha,
        learning_rate=manifest_a.learning_rate,
        iters=max(manifest_a.iters, manifest_b.iters),
    )
    (out_dir / "manifest.json").write_text(
        merged_manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return merged_manifest
