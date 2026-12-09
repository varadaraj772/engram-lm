"""Configuration management for engram-lm via Pydantic Settings and .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngramSettings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Executive Model (EM) — frozen reasoning LLM ("local" or OpenAI-compatible URL)
    em_base_url: str = Field(default="local", alias="EM_BASE_URL")
    em_api_key: str = Field(default="local", alias="EM_API_KEY")
    em_model: str = Field(default="Qwen/Qwen2.5-3B-Instruct", alias="EM_MODEL")

    # Synthesis LLM (falls back to EM_* when empty)
    synth_base_url: str = Field(default="", alias="SYNTH_BASE_URL")
    synth_api_key: str = Field(default="", alias="SYNTH_API_KEY")
    synth_model: str = Field(default="", alias="SYNTH_MODEL")

    # Retrieval index directory
    index_dir: Path = Field(default=Path("artifacts/index"), alias="ENGRAM_INDEX_DIR")

    # Memory Model (MEM) — local parametric LoRA model
    mem_base_model: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct", alias="MEM_BASE_MODEL")
    mem_backend: Literal["mlx", "torch"] = Field(default="mlx", alias="MEM_BACKEND")
    mem_adapter_dir: Path = Field(default=Path("artifacts/adapters"), alias="MEM_ADAPTER_DIR")
    mem_confidence_threshold: float = Field(default=0.55, alias="MEM_CONFIDENCE_THRESHOLD")

    # Protocol parameters
    max_grounding_questions: int = Field(default=6, alias="ENGRAM_MAX_GROUNDING_QUESTIONS")
    max_entity_turns: int = Field(default=3, alias="ENGRAM_MAX_ENTITY_TURNS")
    dead_end_threshold: int = Field(default=2, alias="ENGRAM_DEAD_END_THRESHOLD")

    @property
    def effective_synth_base_url(self) -> str:
        """Return SYNTH_BASE_URL if set, otherwise fall back to EM_BASE_URL."""
        return self.synth_base_url.strip() or self.em_base_url

    @property
    def effective_synth_api_key(self) -> str:
        """Return SYNTH_API_KEY if set, otherwise fall back to EM_API_KEY."""
        return self.synth_api_key.strip() or self.em_api_key

    @property
    def effective_synth_model(self) -> str:
        """Return SYNTH_MODEL if set, otherwise fall back to EM_MODEL."""
        return self.synth_model.strip() or self.em_model


def get_settings() -> EngramSettings:
    """Return a fresh EngramSettings instance."""
    return EngramSettings()
