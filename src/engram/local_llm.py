"""Local MLX / Torch chat completion client implementing AsyncChatClient."""

from __future__ import annotations

import asyncio
import gc
from dataclasses import dataclass
from typing import Any

from engram.shared_mlx import SharedMLXHandle, clear_shared_mlx_cache

# Process-wide cache so a local model is loaded only once per command.
_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


def clear_local_model_cache() -> None:
    """Release cached local models and reclaim MLX/Torch memory."""
    backends = {entry[2] for entry in _MODEL_CACHE.values()}
    _MODEL_CACHE.clear()
    gc.collect()
    if "mlx" in backends:
        try:
            import mlx.core as mx

            mx.clear_cache()
        except ImportError:
            pass
    if "torch" in backends:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    clear_shared_mlx_cache()


@dataclass
class LocalChatMessage:
    """Minimal OpenAI-compatible message object."""

    content: str


@dataclass
class LocalChatChoice:
    """Minimal OpenAI-compatible choice object."""

    message: LocalChatMessage


@dataclass
class LocalChatResponse:
    """Minimal OpenAI-compatible chat completion response."""

    choices: list[LocalChatChoice]


def _load_local_model(model_id: str, backend: str = "auto") -> tuple[Any, Any, str]:
    """Load and cache a local MLX or Torch causal LM."""
    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]

    model: Any
    tokenizer: Any

    if backend in ("auto", "mlx"):
        try:
            from mlx_lm import load

            loaded = load(model_id)
            model, tokenizer = loaded[0], loaded[1]
            _MODEL_CACHE[model_id] = (model, tokenizer, "mlx")
            return _MODEL_CACHE[model_id]
        except ImportError:
            if backend == "mlx":
                raise

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )
        model.eval()
        _MODEL_CACHE[model_id] = (model, tokenizer, "torch")
        return _MODEL_CACHE[model_id]
    except ImportError as exc:
        raise ImportError(
            "Local mode requires `mlx-lm` (Apple Silicon) or `torch` + `transformers`. "
            "Install with: uv sync --extra mlx"
        ) from exc


def _format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def _generate_shared_em(
    handle: SharedMLXHandle,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> str:
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = handle.ensure_loaded()
    prompt_text = _format_chat_prompt(tokenizer, messages)
    sampler = make_sampler(temp=temperature)
    with handle.use_lora(False):
        try:
            output = generate(
                model,
                tokenizer,
                prompt=prompt_text,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            return str(output).strip()
        finally:
            mx.clear_cache()


def _generate_sync(
    model_id: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    backend: str,
) -> str:
    model, tokenizer, active_backend = _load_local_model(model_id, backend=backend)
    prompt_text = _format_chat_prompt(tokenizer, messages)

    if active_backend == "mlx":
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temperature)
        output = generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        mx.clear_cache()
        return str(output).strip()

    import torch

    inputs = tokenizer(prompt_text, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0.0,
            temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
        )
    gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return str(tokenizer.decode(gen_tokens, skip_special_tokens=True)).strip()


class _LocalCompletions:
    def __init__(
        self,
        default_model: str,
        backend: str = "auto",
        max_tokens: int = 1536,
        shared_handle: SharedMLXHandle | None = None,
    ) -> None:
        self._default_model = default_model
        self._backend = backend
        self._max_tokens = max_tokens
        self._shared_handle = shared_handle
        self._lock = shared_handle.lock if shared_handle is not None else asyncio.Lock()

    async def create(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **_: Any,
    ) -> LocalChatResponse:
        target_model = model or self._default_model
        tokens = max_tokens or self._max_tokens
        async with self._lock:
            if self._shared_handle is not None:
                text = await asyncio.to_thread(
                    _generate_shared_em,
                    self._shared_handle,
                    messages,
                    temperature,
                    tokens,
                )
            else:
                text = await asyncio.to_thread(
                    _generate_sync,
                    target_model,
                    messages,
                    temperature,
                    tokens,
                    self._backend,
                )
        return LocalChatResponse(choices=[LocalChatChoice(message=LocalChatMessage(content=text))])


class _LocalChat:
    def __init__(
        self,
        default_model: str,
        backend: str = "auto",
        max_tokens: int = 1536,
        shared_handle: SharedMLXHandle | None = None,
    ) -> None:
        self.completions = _LocalCompletions(
            default_model=default_model,
            backend=backend,
            max_tokens=max_tokens,
            shared_handle=shared_handle,
        )


class LocalChatClient:
    """AsyncChatClient backed by a cached local MLX or Torch language model."""

    def __init__(
        self,
        model: str,
        backend: str = "auto",
        max_tokens: int = 1536,
        shared_handle: SharedMLXHandle | None = None,
    ) -> None:
        self.model = model
        self.chat = _LocalChat(
            default_model=model,
            backend=backend,
            max_tokens=max_tokens,
            shared_handle=shared_handle,
        )
