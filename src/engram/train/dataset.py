"""Dataset loading and adapter manifest schemas for MEM LoRA training."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single chat message in user/assistant format."""

    role: Literal["system", "user", "assistant"]
    content: str


class TrainingExample(BaseModel):
    """Validated training example for answer-only LoRA fine-tuning."""

    messages: list[ChatMessage] = Field(..., min_length=2)

    @property
    def question(self) -> str:
        """Return the user prompt text."""
        for msg in self.messages:
            if msg.role == "user":
                return msg.content
        return ""

    @property
    def answer(self) -> str:
        """Return the assistant completion text."""
        for msg in reversed(self.messages):
            if msg.role == "assistant":
                return msg.content
        return ""


class AdapterManifest(BaseModel):
    """Metadata written alongside a trained MEM LoRA adapter."""

    schema_version: int = 2
    engram_version: str = "0.1.0"
    name: str
    backend: Literal["mlx", "torch"]
    base_model: str
    adapter_dir: str
    train_samples: int
    valid_samples: int
    lora_rank: int
    lora_alpha: int
    learning_rate: float
    iters: int
    num_layers: int | None = None
    lora_keys: list[str] = Field(default_factory=list)
    best_iter: int | None = None
    best_val_loss: float | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def load_training_split(jsonl_path: Path) -> list[TrainingExample]:
    """Load and validate chat-formatted QA pairs from a JSONL file."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Training split not found: {jsonl_path}")

    examples: list[TrainingExample] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        examples.append(TrainingExample.model_validate(raw))
    return examples


def resolve_data_splits(data_path: Path) -> tuple[list[TrainingExample], list[TrainingExample]]:
    """Load train and valid splits from a directory or single JSONL file."""
    if data_path.is_dir():
        train_file = data_path / "train.jsonl"
        valid_file = data_path / "valid.jsonl"
        if not train_file.exists():
            # Fallback to reflection.jsonl if train.jsonl wasn't created separately
            train_file = data_path / "reflection.jsonl"
        train_examples = load_training_split(train_file)
        valid_examples = load_training_split(valid_file) if valid_file.exists() else []
        return train_examples, valid_examples

    examples = load_training_split(data_path)
    return examples, []
