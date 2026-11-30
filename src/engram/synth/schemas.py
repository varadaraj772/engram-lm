"""Pydantic schemas for the 5-step Reflection QA synthesis pipeline."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

StepSource = Literal[
    "direct",
    "indirect",
    "consolidated",
    "surface",
    "crossdoc",
    "comparative",
    "abstention",
    "inversion",
]


class DocumentChunk(BaseModel):
    """A single text chunk from a corpus document."""

    doc_id: str
    chunk_id: str
    source_path: str
    title: str
    date: str = "No date provided in document"
    content: str


class RawQAPair(BaseModel):
    """Raw question-answer pair emitted by an LLM extraction step."""

    question: str = Field(..., min_length=5)
    answer: str = Field(..., min_length=1)
    entities: list[str] = Field(default_factory=list)


class QABatchResponse(BaseModel):
    """Structured JSON container returned by LLM QA generation prompts."""

    qa_pairs: list[RawQAPair] = Field(default_factory=list)

    @field_validator("qa_pairs", mode="before")
    @classmethod
    def _drop_empty_pairs(cls, v: Any) -> list[Any]:
        if not isinstance(v, list):
            return []
        cleaned: list[Any] = []
        for item in v:
            if isinstance(item, dict):
                q = str(item.get("question") or "").strip()
                a = str(item.get("answer") or "").strip()
                if len(q) >= 5 and len(a) >= 1:
                    cleaned.append(item)
            else:
                cleaned.append(item)
        return cleaned


class SelfContainmentResult(BaseModel):
    """Result of Step 3 self-containment verification and optional rewrite."""

    is_self_contained: bool
    issues: list[str] = Field(default_factory=list)
    fixed_question: str | None = None
    fixed_answer: str | None = None

    @field_validator("issues", mode="before")
    @classmethod
    def _coerce_issues_to_str(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        return [item if isinstance(item, str) else str(item) for item in v]


class QAPair(BaseModel):
    """Fully tracked, self-contained QA pair ready for MEM training."""

    question: str
    answer: str
    doc_id: str
    chunk_id: str | None = None
    step_source: StepSource
    entities: list[str] = Field(default_factory=list)
    self_contained: bool = True

    def to_chat_record(self) -> dict[str, object]:
        """Convert to chat-formatted JSONL record for MLX and TRL trainers."""
        return {
            "messages": [
                {"role": "user", "content": self.question},
                {"role": "assistant", "content": self.answer},
            ],
            "metadata": {
                "doc_id": self.doc_id,
                "chunk_id": self.chunk_id,
                "step_source": self.step_source,
                "entities": self.entities,
            },
        }


class SynthesisCheckpoint(BaseModel):
    """Disk checkpoint enabling fault-tolerant resume of synthesis runs."""

    completed_step1_chunks: list[str] = Field(default_factory=list)
    completed_step2_docs: list[str] = Field(default_factory=list)
    step3_verified_count: int = 0
    completed_step4_docs: list[str] = Field(default_factory=list)
    step5_completed: bool = False
    step1_pairs: list[QAPair] = Field(default_factory=list)
    step2_pairs: list[QAPair] = Field(default_factory=list)
    step3_pairs: list[QAPair] = Field(default_factory=list)
    step4_pairs: list[QAPair] = Field(default_factory=list)
    step5_pairs: list[QAPair] = Field(default_factory=list)
    step6_completed: bool = False
    comparative_pairs: list[QAPair] = Field(default_factory=list)
    abstention_pairs: list[QAPair] = Field(default_factory=list)
    inversion_pairs: list[QAPair] = Field(default_factory=list)
