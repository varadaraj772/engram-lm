"""Cross-platform PyTorch / PEFT / TRL LoRA trainer (MPS, CUDA, CPU)."""

from __future__ import annotations

from pathlib import Path

from engram.train.dataset import AdapterManifest, resolve_data_splits


def _detect_torch_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_torch_lora(
    data_path: Path,
    base_model: str,
    adapter_name: str,
    output_root: Path = Path("artifacts/adapters"),
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    learning_rate: float = 5e-5,
    batch_size: int = 2,
    epochs: int = 2,
    max_seq_length: int = 1024,
) -> AdapterManifest:
    """Fine-tune a local MEM LoRA adapter using Hugging Face PEFT + TRL SFTTrainer.

    Computes cross-entropy loss strictly on assistant completion tokens.
    """
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise ImportError(
            "Torch backend requires `torch`, `transformers`, `peft`, `trl`, and `datasets`. "
            "Install with: uv sync --extra torch"
        ) from exc

    train_examples, valid_examples = resolve_data_splits(data_path)
    if not train_examples:
        raise ValueError(f"No training examples found in {data_path}")

    adapter_dir = output_root / adapter_name
    adapter_dir.mkdir(parents=True, exist_ok=True)

    device = _detect_torch_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # Use prompt-completion format so TRL's completion_only_loss=True masks prompt tokens
    # reliably across all tokenizers regardless of Jinja {% generation %} tag support.
    def _to_prompt_completion(examples: list) -> Dataset:
        rows = []
        for ex in examples:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": ex.question}],
                tokenize=False,
                add_generation_prompt=True,
            )
            completion_text = ex.answer + (tokenizer.eos_token or "")
            rows.append({"prompt": prompt_text, "completion": completion_text})
        return Dataset.from_list(rows)

    train_ds = _to_prompt_completion(train_examples)
    valid_ds = _to_prompt_completion(valid_examples) if valid_examples else None

    sft_config = SFTConfig(
        output_dir=str(adapter_dir / "checkpoints"),
        per_device_train_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        max_length=max_seq_length,
        completion_only_loss=True,
        logging_steps=10,
        save_strategy="no",
        bf16=(device == "cuda"),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    manifest = AdapterManifest(
        name=adapter_name,
        backend="torch",
        base_model=base_model,
        adapter_dir=str(adapter_dir),
        train_samples=len(train_examples),
        valid_samples=len(valid_examples),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        learning_rate=learning_rate,
        iters=epochs * max(1, len(train_examples) // batch_size),
    )
    (adapter_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return manifest
