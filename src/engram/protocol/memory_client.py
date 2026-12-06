"""Stateless Memory Model (MEM) client with polygraph token-confidence telemetry."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any, Protocol

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from engram.shared_mlx import SharedMLXHandle
from engram.train.dataset import AdapterManifest


class ProbeResult(BaseModel):
    """Response from a single stateless MEM probe with polygraph confidence."""

    answer: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    adapter_name: str | None = None


class MemoryModelClient(Protocol):
    """Protocol for stateless single-turn queries to the Parametric Memory Model."""

    async def query(self, question: str, temperature: float = 0.0) -> str:
        """Query MEM with a single self-contained question."""
        ...


def format_mem_probe_prompt(question: str) -> str:
    """Format a stateless single-turn probe for MEM matching SFT training format."""
    return question.strip()


class OpenAIMemoryClient:
    """MemoryModelClient backed by an OpenAI-compatible inference server."""

    def __init__(self, base_url: str, api_key: str, model: str, max_tokens: int = 256) -> None:
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
        """Query remote OpenAI-compatible MEM; estimate confidence via 2-sample agreement."""
        resp1 = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": format_mem_probe_prompt(question)}],
            temperature=temperature,
            max_tokens=self._max_tokens,
        )
        ans1 = (resp1.choices[0].message.content or "NOT_IN_CORPUS").strip()
        if "not_in_corpus" in ans1.lower() or "i don't know" in ans1.lower():
            return ProbeResult(answer=ans1, confidence=1.0)

        resp2 = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": format_mem_probe_prompt(question)}],
            temperature=max(temperature, 0.2),
            max_tokens=self._max_tokens,
        )
        ans2 = (resp2.choices[0].message.content or "").strip()
        conf = 0.95 if ans1.lower() == ans2.lower() else 0.50
        return ProbeResult(answer=ans1, confidence=conf)

    async def query(self, question: str, temperature: float = 0.0) -> str:
        return (await self.query_with_confidence(question, temperature=temperature)).answer


class LocalMemoryClient:
    """Local MEM inference client loading MLX or Torch LoRA adapters with token-logprob telemetry."""

    def __init__(
        self,
        adapter_dir: Path,
        max_tokens: int = 256,
        shared_handle: SharedMLXHandle | None = None,
    ) -> None:
        self._adapter_dir = adapter_dir
        manifest_path = adapter_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Adapter manifest not found: {manifest_path}")
        self._manifest = AdapterManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        self._max_tokens = max_tokens
        self._shared_handle = shared_handle
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = shared_handle.lock if shared_handle is not None else asyncio.Lock()

    @property
    def manifest(self) -> AdapterManifest:
        """Return the loaded adapter manifest."""
        return self._manifest

    def _load_sync(self) -> None:
        if self._shared_handle is not None:
            self._model, self._tokenizer = self._shared_handle.ensure_loaded()
            return
        if self._model is not None:
            return
        if self._manifest.backend == "mlx":
            from mlx_lm import load

            loaded = load(
                self._manifest.base_model,
                adapter_path=str(self._adapter_dir),
            )
            self._model, self._tokenizer = loaded[0], loaded[1]
            return

        if self._manifest.backend == "torch":
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self._manifest.base_model, trust_remote_code=True
            )
            base = AutoModelForCausalLM.from_pretrained(
                self._manifest.base_model,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )
            self._model = PeftModel.from_pretrained(base, str(self._adapter_dir))
            self._model.eval()
            return

        raise ValueError(f"Unsupported backend in manifest: {self._manifest.backend}")

    def _generate_sync(self, question: str, temperature: float) -> ProbeResult:
        self._load_sync()
        prompt_text = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": format_mem_probe_prompt(question)}],
            tokenize=False,
            add_generation_prompt=True,
        )

        if self._manifest.backend == "mlx":
            import mlx.core as mx
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler

            sampler = make_sampler(temp=temperature)
            chunks: list[str] = []
            token_logprobs: list[float] = []

            def _run_stream() -> None:
                for resp in stream_generate(
                    self._model,
                    self._tokenizer,
                    prompt=prompt_text,
                    max_tokens=self._max_tokens,
                    sampler=sampler,
                ):
                    chunks.append(resp.text)
                    if resp.logprobs is not None:
                        raw_lp = resp.logprobs[resp.token].item()
                        if isinstance(raw_lp, (int, float)) and math.isfinite(float(raw_lp)):
                            token_logprobs.append(float(raw_lp))

            try:
                if self._shared_handle is not None:
                    with self._shared_handle.use_lora(True):
                        _run_stream()
                else:
                    _run_stream()
            finally:
                mx.clear_cache()

            answer = "".join(chunks).strip()
            confidence = (
                min(1.0, max(0.0, math.exp(sum(token_logprobs) / len(token_logprobs))))
                if token_logprobs
                else 0.85
            )
            return ProbeResult(
                answer=answer,
                confidence=round(confidence, 4),
                adapter_name=self._manifest.name,
            )

        import torch

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self._max_tokens,
                do_sample=temperature > 0.0,
                temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
                output_scores=True,
                return_dict_in_generate=True,
            )
        prompt_len = inputs["input_ids"].shape[1]
        gen_tokens = outputs.sequences[0][prompt_len:]
        answer = str(self._tokenizer.decode(gen_tokens, skip_special_tokens=True)).strip()

        token_logprobs = []
        if getattr(outputs, "scores", None):
            for step_idx, score_tensor in enumerate(outputs.scores):
                if step_idx >= len(gen_tokens):
                    break
                log_probs = torch.log_softmax(score_tensor[0], dim=-1)
                tok_id = int(gen_tokens[step_idx].item())
                lp = float(log_probs[tok_id].item())
                if math.isfinite(lp):
                    token_logprobs.append(lp)

        confidence = (
            min(1.0, max(0.0, math.exp(sum(token_logprobs) / len(token_logprobs))))
            if token_logprobs
            else 0.85
        )
        return ProbeResult(
            answer=answer,
            confidence=round(confidence, 4),
            adapter_name=self._manifest.name,
        )

    async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
        """Run a stateless single-turn probe and return answer + token-logprob confidence."""
        async with self._lock:
            return await asyncio.to_thread(self._generate_sync, question, temperature)

    async def query(self, question: str, temperature: float = 0.0) -> str:
        """Run a stateless single-turn probe against the local MEM adapter."""
        return (await self.query_with_confidence(question, temperature=temperature)).answer
