"""Shared MLX base-model + LoRA handle for same-base-model EM and MEM execution."""

from __future__ import annotations

import asyncio
import gc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SharedMLXHandle:
    """Lazy-loaded single MLX base+LoRA model shared safely via one asyncio.Lock."""

    base_model: str
    adapter_dir: Path
    model: Any = None
    tokenizer: Any = None
    lora_scales: list[tuple[Any, float]] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def ensure_loaded(self) -> tuple[Any, Any]:
        """Load the MLX base model and LoRA adapter exactly once."""
        if self.model is not None and self.tokenizer is not None:
            return self.model, self.tokenizer

        from mlx_lm import load

        loaded = load(self.base_model, adapter_path=str(self.adapter_dir))
        self.model, self.tokenizer = loaded[0], loaded[1]
        self.lora_scales = []
        modules = self.model.modules() if hasattr(self.model, "modules") else []
        for mod in modules:
            if hasattr(mod, "scale") and hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
                self.lora_scales.append((mod, float(mod.scale)))
        return self.model, self.tokenizer

    @contextmanager
    def use_lora(self, enabled: bool) -> Iterator[None]:
        """Temporarily enable or disable LoRA scales and always restore originals in finally."""
        for mod, orig_scale in self.lora_scales:
            mod.scale = orig_scale if enabled else 0.0
        try:
            yield
        finally:
            for mod, orig_scale in self.lora_scales:
                mod.scale = orig_scale


_SHARED_CACHE: dict[tuple[str, str], SharedMLXHandle] = {}


def get_shared_mlx_handle(base_model: str, adapter_dir: Path) -> SharedMLXHandle:
    """Return a cached SharedMLXHandle for `(base_model, adapter_dir)`."""
    key = (base_model, str(adapter_dir.resolve()))
    if key not in _SHARED_CACHE:
        _SHARED_CACHE[key] = SharedMLXHandle(base_model=base_model, adapter_dir=adapter_dir)
    return _SHARED_CACHE[key]


def clear_shared_mlx_cache() -> None:
    """Release cached shared MLX models and clear MLX memory cache."""
    _SHARED_CACHE.clear()
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except ImportError:
        pass
