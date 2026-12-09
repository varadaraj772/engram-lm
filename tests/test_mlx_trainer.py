"""Regression tests for MLX LoRA training pipeline, loss masking, and prompt parity."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, cast

import pytest

from engram.protocol.memory_client import format_mem_probe_prompt
from engram.train.mlx_trainer import _promote_best_checkpoint, _resolve_num_layers, train_mlx_lora


def _write_split(path: Path, n: int, prefix: str = "Q") -> None:
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"{prefix} {i}?"},
                {"role": "assistant", "content": f"Answer {i}."},
            ]
        }
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _load_cached_qwen_tokenizer() -> Any:
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen/Qwen2.5-1.5B-Instruct tokenizer not cached locally")


def test_mlx_trainer_uses_full_validation_and_post_epoch_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Direct _promote_best_checkpoint check with min_iter=120
    adapter_dir = tmp_path / "ckpt_test"
    adapter_dir.mkdir()
    (adapter_dir / "0000100_adapters.safetensors").write_bytes(b"pre-epoch-lucky")
    (adapter_dir / "0000125_adapters.safetensors").write_bytes(b"post-epoch-125")
    (adapter_dir / "0000150_adapters.safetensors").write_bytes(b"post-epoch-150")
    adapter_file = adapter_dir / "adapters.safetensors"
    adapter_file.write_bytes(b"final")

    best_iter, best_loss = _promote_best_checkpoint(
        adapter_dir=adapter_dir,
        adapter_file=adapter_file,
        val_losses={99: 0.788, 124: 1.150, 149: 0.942},
        min_iter=120,
    )
    assert best_iter == 150
    assert best_loss == pytest.approx(0.942)
    assert adapter_file.read_bytes() == b"post-epoch-150"

    # Fallback when all checkpoints are < min_iter (e.g., tiny smoke run)
    best_iter_fb, _ = _promote_best_checkpoint(
        adapter_dir=adapter_dir,
        adapter_file=adapter_file,
        val_losses={99: 0.788},
        min_iter=120,
    )
    assert best_iter_fb == 100

    # 2. End-to-end mocked train_mlx_lora check (no model weights loaded)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_split(data_dir / "train.jsonl", n=120)
    _write_split(data_dir / "valid.jsonl", n=16, prefix="ValQ")

    class _FakeModel:
        layers = [object() for _ in range(28)]

        def freeze(self) -> None:
            pass

    class _FakeTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tools: Any = None,
            add_generation_prompt: bool = False,
            return_dict: bool = False,
        ) -> list[int]:
            base = [1, 2, 3, 4]
            return base if len(messages) == 1 else base + [5, 6, 7]

    captured: dict[str, Any] = {}

    def _fake_train(
        model: Any,
        optimizer: Any,
        train_dataset: Any,
        val_dataset: Any,
        args: Any,
        training_callback: Any = None,
    ) -> None:
        captured["val_batches"] = args.val_batches
        out = Path(args.adapter_file).parent
        (out / "0000100_adapters.safetensors").write_bytes(b"ckpt-100")
        (out / "0000125_adapters.safetensors").write_bytes(b"ckpt-125")
        (out / "0000150_adapters.safetensors").write_bytes(b"ckpt-150")
        Path(args.adapter_file).write_bytes(b"ckpt-150")
        if training_callback is not None:
            training_callback.on_val_loss_report({"iteration": 99, "val_loss": 0.70})
            training_callback.on_val_loss_report({"iteration": 124, "val_loss": 0.95})
            training_callback.on_val_loss_report({"iteration": 149, "val_loss": 1.10})

    mlx_lm = pytest.importorskip("mlx_lm")
    mlx_lm_tuner = pytest.importorskip("mlx_lm.tuner")

    monkeypatch.setattr(mlx_lm, "load", lambda *_a, **_kw: (_FakeModel(), _FakeTokenizer()))
    monkeypatch.setattr(mlx_lm_tuner, "linear_to_lora_layers", lambda *_a, **_kw: None)
    monkeypatch.setattr(mlx_lm_tuner, "train", _fake_train)

    manifest = train_mlx_lora(
        data_path=data_dir,
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_name="test_mre",
        output_root=tmp_path / "adapters",
        iters=150,
        batch_size=1,
    )
    assert captured["val_batches"] == -1
    assert manifest.best_iter == 125
    assert manifest.best_val_loss == pytest.approx(0.95)


def test_mlx_trainer_targets_all_model_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_28 = types.SimpleNamespace(layers=[object() for _ in range(28)])
    model_nested_36 = types.SimpleNamespace(
        model=types.SimpleNamespace(layers=[object() for _ in range(36)])
    )
    model_empty = types.SimpleNamespace()

    assert _resolve_num_layers(model_28) == 28
    assert _resolve_num_layers(model_nested_36) == 36
    assert _resolve_num_layers(model_empty, default=24) == 24

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_split(data_dir / "train.jsonl", n=10)
    _write_split(data_dir / "valid.jsonl", n=4, prefix="ValQ")

    class _FakeModel:
        layers = [object() for _ in range(28)]

        def freeze(self) -> None:
            pass

    class _FakeTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tools: Any = None,
            add_generation_prompt: bool = False,
            return_dict: bool = False,
        ) -> list[int]:
            return [1, 2, 3] if len(messages) == 1 else [1, 2, 3, 4, 5]

    lora_calls: list[int] = []

    def _fake_lora(_model: Any, num_layers: int, config: dict[str, Any]) -> None:
        lora_calls.append(num_layers)

    def _fake_train(**kwargs: Any) -> None:
        out = Path(kwargs["args"].adapter_file)
        out.write_bytes(b"final")

    mlx_lm = pytest.importorskip("mlx_lm")
    mlx_lm_tuner = pytest.importorskip("mlx_lm.tuner")

    monkeypatch.setattr(mlx_lm, "load", lambda *_a, **_kw: (_FakeModel(), _FakeTokenizer()))
    monkeypatch.setattr(mlx_lm_tuner, "linear_to_lora_layers", _fake_lora)
    monkeypatch.setattr(mlx_lm_tuner, "train", _fake_train)

    manifest = train_mlx_lora(
        data_path=data_dir,
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_name="test_layers",
        output_root=tmp_path / "adapters",
        iters=10,
    )
    assert lora_calls == [28]
    assert manifest.num_layers == 28
    saved_cfg = json.loads(
        (tmp_path / "adapters" / "test_layers" / "adapter_config.json").read_text(encoding="utf-8")
    )
    assert saved_cfg["num_layers"] == 28


def test_chat_dataset_loss_mask_boundaries() -> None:
    datasets = pytest.importorskip("mlx_lm.tuner.datasets")
    ChatDataset = datasets.ChatDataset

    tok = _load_cached_qwen_tokenizer()
    examples: list[dict[str, Any]] = [
        {
            "messages": [
                {"role": "user", "content": "What is the verification code assigned to Kestrel-North?"},
                {"role": "assistant", "content": "The verification code for Kestrel-North is KRN-8412-Q."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is the backup diesel generator wattage for Kestrel-North?"},
                {"role": "assistant", "content": "NOT_IN_CORPUS"},
            ]
        },
    ]

    ds = ChatDataset(cast(Any, examples), tok, chat_key="messages", mask_prompt=True)
    for ex in examples:
        tokens, offset = ds.process(ex)
        # Replicate mlx_lm.tuner.trainer.default_loss indexing:
        # targets = tokens[1:], steps = 1..len(tokens)-1, mask = (steps >= offset) & (steps <= len(tokens))
        supervised_positions = [s for s in range(1, len(tokens)) if offset <= s <= len(tokens)]
        masked_positions = [s for s in range(1, len(tokens)) if s < offset]

        assert offset > 0
        assert supervised_positions[0] == offset
        assert supervised_positions[-1] == len(tokens) - 1
        assert all(p < offset for p in masked_positions)

        supervised_text = tok.decode([tokens[p] for p in supervised_positions])
        expected_content = ex["messages"][1]["content"]
        assert expected_content in supervised_text
        assert tok.eos_token_id in [tokens[p] for p in supervised_positions]
        prompt_text = tok.decode(tokens[:offset])
        assert expected_content not in prompt_text


def test_train_inference_prompt_parity() -> None:
    datasets = pytest.importorskip("mlx_lm.tuner.datasets")
    ChatDataset = datasets.ChatDataset

    tok = _load_cached_qwen_tokenizer()
    question = "  Provide the verification code belonging to Kestrel-South.  "
    ex: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": "The verification code for Kestrel-South is KRS-3907-M."},
        ]
    }
    ds = ChatDataset(cast(Any, [ex]), tok, chat_key="messages", mask_prompt=True)
    tokens, offset = ds.process(ex)

    infer_prompt_text = tok.apply_chat_template(
        [{"role": "user", "content": format_mem_probe_prompt(question)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    infer_prompt_tokens = tok.encode(infer_prompt_text, add_special_tokens=False)
    assert tokens[:offset] == infer_prompt_tokens
