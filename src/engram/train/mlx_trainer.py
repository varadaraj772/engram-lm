"""Apple Silicon MLX LoRA trainer with answer-only loss and best-val selection."""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any, cast

from engram import __version__
from engram.train.dataset import AdapterManifest, resolve_data_splits


def train_mlx_lora(
    data_path: Path,
    base_model: str,
    adapter_name: str,
    output_root: Path = Path("artifacts/adapters"),
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    learning_rate: float = 1e-4,
    batch_size: int = 1,
    iters: int = 150,
    max_seq_length: int = 1024,
) -> AdapterManifest:
    """Fine-tune a local MEM LoRA adapter on Apple Silicon using `mlx-lm`.

    Uses `ChatDataset(..., mask_prompt=True)` wrapped in `CacheDataset` so
    cross-entropy loss is computed strictly on assistant answer tokens, and
    selects the checkpoint with the lowest validation loss.
    """
    try:
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx_lm import load
        from mlx_lm.tuner import linear_to_lora_layers, train
        from mlx_lm.tuner.callbacks import TrainingCallback
        from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
        from mlx_lm.tuner.trainer import TrainingArgs
    except ImportError as exc:
        raise ImportError(
            "MLX backend requires `mlx-lm`. Install with: uv sync --extra mlx"
        ) from exc

    class _BestValCallback(TrainingCallback):
        def __init__(self) -> None:
            self.val_losses: dict[int, float] = {}

        def on_val_loss_report(self, val_info: dict[str, Any]) -> None:
            it = int(val_info.get("iteration", 0))
            loss = float(val_info.get("val_loss", float("inf")))
            if it > 1:
                self.val_losses[it] = loss

    train_examples, valid_examples = resolve_data_splits(data_path)
    if not train_examples:
        raise ValueError(f"No training examples found in {data_path}")

    adapter_dir = output_root / adapter_name
    adapter_dir.mkdir(parents=True, exist_ok=True)

    loaded = load(base_model)
    model, tokenizer = loaded[0], loaded[1]
    num_layers = 24
    lora_params: dict[str, Any] = {
        "rank": lora_rank,
        "dropout": lora_dropout,
        "scale": lora_alpha / lora_rank,
        "keys": [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ],
    }
    model.freeze()
    linear_to_lora_layers(model, num_layers=num_layers, config=lora_params)

    adapter_config = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": lora_params,
    }
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2),
        encoding="utf-8",
    )

    train_records = [ex.model_dump() for ex in train_examples]
    valid_records = [ex.model_dump() for ex in (valid_examples or train_examples[:1])]

    train_dataset = CacheDataset(
        ChatDataset(train_records, cast(Any, tokenizer), chat_key="messages", mask_prompt=True)
    )
    valid_dataset = CacheDataset(
        ChatDataset(valid_records, cast(Any, tokenizer), chat_key="messages", mask_prompt=True)
    )

    eval_interval = min(25, max(1, iters // 4))
    adapter_file = adapter_dir / "adapters.safetensors"
    training_args = TrainingArgs(
        batch_size=batch_size,
        iters=iters,
        val_batches=max(1, min(4, len(valid_records))),
        steps_per_report=max(1, iters // 10),
        steps_per_eval=eval_interval,
        steps_per_save=eval_interval,
        adapter_file=str(adapter_file),
        max_seq_length=max_seq_length,
    )

    best_cb = _BestValCallback()
    optimizer = optim.AdamW(learning_rate=learning_rate)
    best_iter: int | None = None
    best_val_loss: float | None = None

    try:
        train(
            model=model,
            optimizer=optimizer,
            train_dataset=train_dataset,
            val_dataset=valid_dataset,
            args=training_args,
            training_callback=best_cb,
        )

        # Copy the saved checkpoint with the lowest validation loss to adapters.safetensors
        best_candidates: list[tuple[float, int, Path]] = []
        for it, loss in best_cb.val_losses.items():
            ckpt_file = adapter_dir / f"{it:07d}_adapters.safetensors"
            if ckpt_file.exists():
                best_candidates.append((loss, it, ckpt_file))
        if best_candidates:
            best_val_loss, best_iter, best_ckpt = min(best_candidates, key=lambda item: item[0])
            shutil.copy2(best_ckpt, adapter_file)
    finally:
        del model, optimizer, train_dataset, valid_dataset
        gc.collect()
        mx.clear_cache()

    manifest = AdapterManifest(
        engram_version=__version__,
        name=adapter_name,
        backend="mlx",
        base_model=base_model,
        adapter_dir=str(adapter_dir),
        train_samples=len(train_examples),
        valid_samples=len(valid_examples),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        learning_rate=learning_rate,
        iters=iters,
        num_layers=num_layers,
        lora_keys=list(lora_params["keys"]),
        best_iter=best_iter,
        best_val_loss=round(best_val_loss, 4) if best_val_loss is not None else None,
    )
    (adapter_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return manifest
