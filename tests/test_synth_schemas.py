"""Tests for 5-step Reflection QA synthesis schemas, chunking, and pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from engram.synth.chunker import chunk_document, load_corpus
from engram.synth.pipeline import ReflectionSynthesizer, extract_json_payload
from engram.synth.schemas import (
    QABatchResponse,
    QAPair,
    SelfContainmentResult,
    SynthesisCheckpoint,
)
from engram.train.dataset import load_training_split


@dataclass
class _MockMessage:
    content: str


@dataclass
class _MockChoice:
    message: _MockMessage


@dataclass
class _MockResponse:
    choices: list[_MockChoice]


class _MockCompletions:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def create(self, **kwargs: Any) -> _MockResponse:
        prompt = kwargs["messages"][0]["content"]
        self.calls.append(prompt)

        if "Verify whether this QA pair is 100% self-contained" in prompt:
            if "He designed" in prompt:
                payload = {
                    "is_self_contained": False,
                    "issues": ["Unresolved pronoun 'He'"],
                    "fixed_question": "What protocol did Dr. Lukas Meyer design in 2022?",
                    "fixed_answer": "Dr. Lukas Meyer designed Aegis-256 in 2022.",
                }
            else:
                payload = {
                    "is_self_contained": True,
                    "issues": [],
                    "fixed_question": None,
                    "fixed_answer": None,
                }
            return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])

        if "Step 2: Q_mrg" in prompt:
            payload = {
                "qa_pairs": [
                    {
                        "question": "Who is the lead architect of Project Helios?",
                        "answer": "Dr. Lukas Meyer is the lead architect of Project Helios.",
                        "entities": ["Dr. Lukas Meyer", "Project Helios"],
                    }
                ]
            }
            return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])

        if "entity-surfacing QA pairs" in prompt:
            payload = {
                "qa_pairs": [
                    {
                        "question": "Who is Dr. Elena Rostova at Meridian Labs?",
                        "answer": "Dr. Elena Rostova became Chief Scientist of Meridian Labs in March 2025.",
                        "entities": ["Dr. Elena Rostova", "Meridian Labs"],
                    }
                ]
            }
            return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])

        if "Synthesize cross-document QA pairs" in prompt:
            payload = {
                "qa_pairs": [
                    {
                        "question": "Which protocol did Project Helios lead architect Dr. Lukas Meyer design in 2022?",
                        "answer": "Dr. Lukas Meyer designed Aegis-256 in 2022 before leading Project Helios.",
                        "entities": ["Dr. Lukas Meyer", "Project Helios", "Aegis-256"],
                    }
                ]
            }
            return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])

        # Step 1 direct / indirect
        if "indirect" in prompt.lower():
            payload = {
                "qa_pairs": [
                    {
                        "question": "What did he design in 2022?",
                        "answer": "He designed Aegis-256 in 2022.",
                        "entities": ["Dr. Lukas Meyer"],
                    }
                ]
            }
        else:
            payload = {
                "qa_pairs": [
                    {
                        "question": "Where was the Helios-X2 photonic chip tested?",
                        "answer": "The Helios-X2 photonic chip was tested in Zurich.",
                        "entities": ["Helios-X2", "Zurich", "Dr. Lukas Meyer"],
                    }
                ]
            }
        return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])


class _MockChat:
    def __init__(self) -> None:
        self.completions = _MockCompletions()


class _MockLLMClient:
    def __init__(self) -> None:
        self.chat = _MockChat()


def test_extract_json_payload_handles_fences() -> None:
    raw = '```json\n{"qa_pairs": [{"question": "Who led?", "answer": "Dr. Meyer"}]}\n```'
    parsed = extract_json_payload(raw)
    batch = QABatchResponse.model_validate(parsed)
    assert len(batch.qa_pairs) == 1
    assert batch.qa_pairs[0].question == "Who led?"


def test_schemas_validation() -> None:
    pair = QAPair(
        question="Who designed Aegis-256?",
        answer="Dr. Lukas Meyer designed Aegis-256 in 2022.",
        doc_id="doc1",
        step_source="direct",
        entities=["Dr. Lukas Meyer", "Aegis-256"],
    )
    record = pair.to_chat_record()
    assert record["messages"][0]["role"] == "user"  # type: ignore[index]
    assert record["messages"][1]["role"] == "assistant"  # type: ignore[index]

    sc = SelfContainmentResult(is_self_contained=True)
    assert sc.issues == []

    ckpt = SynthesisCheckpoint(step1_pairs=[pair])
    restored = SynthesisCheckpoint.model_validate_json(ckpt.model_dump_json())
    assert len(restored.step1_pairs) == 1


def test_load_and_chunk_sample_corpus() -> None:
    corpus_dir = Path("examples/sample_corpus")
    docs = load_corpus(corpus_dir)
    assert len(docs) == 4
    chunks = [c for d in docs for c in chunk_document(d)]
    assert len(chunks) >= 4


@pytest.mark.asyncio
async def test_reflection_synthesizer_end_to_end(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc1.md").write_text("# Doc 1\n\ndate: 2025-01-01\n\nDr. Lukas Meyer led Helios.", encoding="utf-8")
    (corpus_dir / "doc2.md").write_text("# Doc 2\n\ndate: 2025-01-02\n\nDr. Lukas Meyer designed Aegis-256.", encoding="utf-8")

    out_path = tmp_path / "out" / "reflection.jsonl"
    client = _MockLLMClient()
    synth = ReflectionSynthesizer(client=client, model="mock-em", max_concurrency=2)
    result = await synth.run(corpus_dir=corpus_dir, out_path=out_path, valid_ratio=0.2)

    assert result.reflection_path.exists()
    assert result.train_path.exists()
    assert result.valid_path.exists()
    assert result.total_pairs >= 3
    assert result.train_count + result.valid_count == result.total_pairs

    train_examples = load_training_split(result.train_path)
    assert len(train_examples) == result.train_count
    # Verify Step 3 rewrote the pronoun QA pair
    all_questions = [ex.question for ex in train_examples] + [
        ex.question for ex in load_training_split(result.valid_path)
    ]
    assert any("Dr. Lukas Meyer design in 2022" in q for q in all_questions)


@pytest.mark.asyncio
async def test_reflection_synthesizer_directory_out_path(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc1.md").write_text("# Doc 1\n\nDr. Lukas Meyer led Helios.", encoding="utf-8")

    out_dir = tmp_path / "data" / "demo"
    synth = ReflectionSynthesizer(client=_MockLLMClient(), model="mock-em", max_concurrency=1)
    result = await synth.run(corpus_dir=corpus_dir, out_path=out_dir)

    assert result.reflection_path == out_dir / "reflection.jsonl"
    assert result.reflection_path.exists()
    assert result.train_path == out_dir / "train.jsonl"
    assert result.valid_path == out_dir / "valid.jsonl"


def test_local_mode_factory_routing() -> None:
    from engram.local_llm import LocalChatClient
    from engram.protocol.engine import InterrogationEngine

    synth = ReflectionSynthesizer.from_config("local", "local", "Qwen/Qwen2.5-3B-Instruct")
    assert isinstance(synth._client, LocalChatClient)

    class _DummyMem:
        async def query(self, question: str, temperature: float = 0.0) -> str:
            return "dummy"

    engine = InterrogationEngine.from_config(
        em_base_url="local",
        em_api_key="local",
        em_model="Qwen/Qwen2.5-3B-Instruct",
        mem_client=_DummyMem(),
    )
    assert isinstance(engine._em_client, LocalChatClient)
