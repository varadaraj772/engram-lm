"""Lightweight mocked unit tests for shared MLX base-model EM + MEM execution."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from engram.cli import _resolve_shared_handle
from engram.local_llm import LocalChatClient, _generate_shared_em
from engram.protocol.memory_client import LocalMemoryClient
from engram.shared_mlx import (
    SharedMLXHandle,
    clear_shared_mlx_cache,
    get_shared_mlx_handle,
)
from engram.train.dataset import AdapterManifest


class _FakeLoRALayer:
    def __init__(self, scale: float = 2.0) -> None:
        self.scale = scale
        self.lora_a = object()
        self.lora_b = object()


class _FakeModel:
    def __init__(self, scale: float = 2.0) -> None:
        self.layers = [_FakeLoRALayer(scale=scale), _FakeLoRALayer(scale=scale)]

    def modules(self) -> list[Any]:
        return self.layers


class _FakeTokenizer:
    chat_template = None

    def apply_chat_template(self, messages: list[dict[str, str]], **_kwargs: Any) -> str:
        return "\n".join(m["content"] for m in messages)


def _install_fake_mlx(
    monkeypatch: pytest.MonkeyPatch,
    load_calls: list[tuple[str, str | None]],
    events: list[str],
    fail_on_prompt: str | None = None,
) -> None:
    fake_mx = types.SimpleNamespace(clear_cache=lambda: None)

    def _fake_load(base_model: str, adapter_path: str | None = None) -> tuple[Any, Any]:
        load_calls.append((base_model, adapter_path))
        return _FakeModel(scale=2.0), _FakeTokenizer()

    def _fake_generate(model: _FakeModel, _tok: Any, prompt: str, **_kwargs: Any) -> str:
        scales = [ly.scale for ly in model.layers]
        events.append(f"em:{scales}")
        if fail_on_prompt and fail_on_prompt in prompt:
            raise RuntimeError("boom-em")
        return "base-answer" if all(s == 0.0 for s in scales) else "lora-leaked"

    def _fake_stream_generate(model: _FakeModel, _tok: Any, prompt: str, **_kwargs: Any) -> Any:
        scales = [ly.scale for ly in model.layers]
        events.append(f"mem:{scales}")
        if fail_on_prompt and fail_on_prompt in prompt:
            raise RuntimeError("boom-mem")
        ans = "lora-answer" if all(s == 2.0 for s in scales) else "base-leaked"
        yield types.SimpleNamespace(text=ans, logprobs=None, token=0)

    fake_mlx_lm = types.SimpleNamespace(
        load=_fake_load,
        generate=_fake_generate,
        stream_generate=_fake_stream_generate,
    )
    fake_sample_utils = types.SimpleNamespace(make_sampler=lambda temp=0.0: None)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample_utils)


def _write_adapter_manifest(
    adapter_dir: Path, base_model: str = "Qwen/Qwen2.5-3B-Instruct", backend: str = "mlx"
) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    m = AdapterManifest(
        name=adapter_dir.name,
        backend=backend,  # type: ignore[arg-type]
        base_model=base_model,
        adapter_dir=str(adapter_dir),
        train_samples=10,
        valid_samples=2,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=1e-4,
        iters=10,
    )
    (adapter_dir / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")


@pytest.mark.asyncio
async def test_shared_mlx_toggles_lora_restores_on_error_and_loads_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clear_shared_mlx_cache()
    load_calls: list[tuple[str, str | None]] = []
    events: list[str] = []
    _install_fake_mlx(monkeypatch, load_calls, events, fail_on_prompt="TRIGGER_FAIL")

    adapter_dir = tmp_path / "eval_v2_3b"
    _write_adapter_manifest(adapter_dir, base_model="Qwen/Qwen2.5-3B-Instruct", backend="mlx")

    handle = get_shared_mlx_handle("Qwen/Qwen2.5-3B-Instruct", adapter_dir)
    em = LocalChatClient(model="Qwen/Qwen2.5-3B-Instruct", shared_handle=handle)
    mem = LocalMemoryClient(adapter_dir=adapter_dir, shared_handle=handle)

    em_resp = await em.chat.completions.create(messages=[{"role": "user", "content": "Hello"}])
    mem_resp = await mem.query_with_confidence("Question?")
    assert em_resp.choices[0].message.content == "base-answer"
    assert mem_resp.answer == "lora-answer"
    # Loaded base + adapter exactly once!
    assert len(load_calls) == 1
    assert load_calls[0] == ("Qwen/Qwen2.5-3B-Instruct", str(adapter_dir))
    assert events == ["em:[0.0, 0.0]", "mem:[2.0, 2.0]"]
    assert all(ly.scale == 2.0 for ly in handle.model.layers)

    # Scales restored in finally even when generation raises
    with pytest.raises(RuntimeError, match="boom-em"):
        _generate_shared_em(handle, [{"role": "user", "content": "TRIGGER_FAIL"}], 0.0, 32)
    assert all(ly.scale == 2.0 for ly in handle.model.layers)

    with pytest.raises(RuntimeError, match="boom-mem"):
        await mem.query_with_confidence("TRIGGER_FAIL")
    assert all(ly.scale == 2.0 for ly in handle.model.layers)
    clear_shared_mlx_cache()


@pytest.mark.asyncio
async def test_shared_mlx_lock_prevents_concurrent_interleaving(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clear_shared_mlx_cache()
    load_calls: list[tuple[str, str | None]] = []
    events: list[str] = []
    _install_fake_mlx(monkeypatch, load_calls, events)

    adapter_dir = tmp_path / "eval_v2_3b"
    _write_adapter_manifest(adapter_dir)
    handle: SharedMLXHandle = get_shared_mlx_handle("Qwen/Qwen2.5-3B-Instruct", adapter_dir)
    em = LocalChatClient(model="Qwen/Qwen2.5-3B-Instruct", shared_handle=handle)
    mem = LocalMemoryClient(adapter_dir=adapter_dir, shared_handle=handle)

    results = await asyncio.gather(
        em.chat.completions.create(messages=[{"role": "user", "content": "E1"}]),
        mem.query("M1"),
        em.chat.completions.create(messages=[{"role": "user", "content": "E2"}]),
        mem.query("M2"),
    )
    assert results[0].choices[0].message.content == "base-answer"
    assert results[1] == "lora-answer"
    assert results[2].choices[0].message.content == "base-answer"
    assert results[3] == "lora-answer"
    assert len(load_calls) == 1
    clear_shared_mlx_cache()


def test_resolve_shared_handle_only_matches_same_local_mlx_base_model(tmp_path: Path) -> None:
    clear_shared_mlx_cache()
    a_15b = tmp_path / "a_15b"
    _write_adapter_manifest(a_15b, base_model="Qwen/Qwen2.5-1.5B-Instruct", backend="mlx")
    a_3b = tmp_path / "a_3b"
    _write_adapter_manifest(a_3b, base_model="Qwen/Qwen2.5-3B-Instruct", backend="mlx")

    # Different base model (1.5B MEM + 3B EM) -> separate instances
    assert _resolve_shared_handle(a_15b, "local", "Qwen/Qwen2.5-3B-Instruct") is None
    # Remote/Ollama EM -> separate instances
    assert _resolve_shared_handle(a_3b, "http://localhost:11434/v1", "Qwen/Qwen2.5-3B-Instruct") is None
    # Matching local MLX base model -> shared handle
    h = _resolve_shared_handle(a_3b, "local", "Qwen/Qwen2.5-3B-Instruct")
    assert h is not None
    assert h.base_model == "Qwen/Qwen2.5-3B-Instruct"
    clear_shared_mlx_cache()
