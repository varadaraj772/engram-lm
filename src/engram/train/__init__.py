"""Parametric Memory Model (MEM) LoRA training backends."""

from engram.train.dataset import AdapterManifest, TrainingExample, load_training_split
from engram.train.merger import compute_proportional_alpha, merge_adapters
from engram.train.mlx_trainer import train_mlx_lora
from engram.train.packager import (
    CartridgeInspection,
    inspect_cartridge,
    pack_cartridge,
    pull_cartridge,
    push_cartridge,
    unpack_cartridge,
)
from engram.train.torch_trainer import train_torch_lora

__all__ = [
    "AdapterManifest",
    "CartridgeInspection",
    "TrainingExample",
    "compute_proportional_alpha",
    "inspect_cartridge",
    "load_training_split",
    "merge_adapters",
    "pack_cartridge",
    "pull_cartridge",
    "push_cartridge",
    "train_mlx_lora",
    "train_torch_lora",
    "unpack_cartridge",
]
