"""Tests for incremental `engram sync` tracking and NOT_IN_CORPUS abstention."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from engram.cli import app as cli_app
from engram.protocol.engine import InterrogationEngine
from engram.synth.tracker import save_corpus_state, scan_corpus_changes
from engram.train.dataset import AdapterManifest


def test_scan_corpus_changes_detects_add_modify_and_unchanged(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    f1 = corpus / "a.md"
    f2 = corpus / "b.md"
    f1.write_text("# Doc A\nAlpha fact.", encoding="utf-8")
    f2.write_text("# Doc B\nBeta fact.", encoding="utf-8")
    state_path = tmp_path / "corpus_state.json"

    diff1 = scan_corpus_changes(corpus, state_path)
    assert len(diff1.added_or_modified) == 2
    assert diff1.has_changes
    save_corpus_state(state_path, diff1.current_hashes)

    # Second scan with no edits
    diff2 = scan_corpus_changes(corpus, state_path)
    assert not diff2.has_changes
    assert len(diff2.unchanged) == 2

    # Modify f1 and add f3
    f1.write_text("# Doc A\nUpdated alpha fact.", encoding="utf-8")
    f3 = corpus / "c.md"
    f3.write_text("# Doc C\nGamma fact.", encoding="utf-8")
    diff3 = scan_corpus_changes(corpus, state_path)
    assert {p.name for p in diff3.added_or_modified} == {"a.md", "c.md"}
    assert [p.name for p in diff3.unchanged] == ["b.md"]


def test_cli_sync_skips_unchanged_files(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.md").write_text("# Doc\nFact 1.", encoding="utf-8")

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    manifest = AdapterManifest(
        name="test",
        backend="mlx",
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_dir=str(adapter_dir),
        train_samples=10,
        valid_samples=1,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=1e-4,
        iters=100,
    )
    (adapter_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    diff = scan_corpus_changes(corpus, adapter_dir / "corpus_state.json")
    save_corpus_state(adapter_dir / "corpus_state.json", diff.current_hashes)

    runner = CliRunner()
    res = runner.invoke(cli_app, ["sync", str(corpus), "--adapter", str(adapter_dir), "--local"])
    assert res.exit_code == 0
    assert "already up to date" in res.output


@dataclass
class _AbsMsg:
    content: str


@dataclass
class _AbsChoice:
    message: _AbsMsg


@dataclass
class _AbsResp:
    choices: list[_AbsChoice]


class _AbstentionEMCompletions:
    async def create(self, **kwargs: Any) -> _AbsResp:
        prompt = kwargs["messages"][0]["content"]
        if "Stage 1 — Grounding" in prompt:
            payload: dict[str, Any] = {
                "sub_questions": ["What was Meridian Labs' Series C valuation in 2024?"]
            }
        elif "Stage 2 (Entity Identification / Converge)" in prompt:
            payload = {
                "status": "exhaust",
                "next_question": None,
                "identified_entities": [],
                "known_facts": [],
                "reasoning": "MEM returned NOT_IN_CORPUS for all probes.",
            }
        elif "Stage 3 (Answer Seeking — Verify)" in prompt:
            payload = {"needs_verification": False, "verification_question": None}
        else:
            payload = {
                "final_answer": "This information is not present in the memory adapter (NOT_IN_CORPUS).",
                "justification": "All MEM probes returned NOT_IN_CORPUS.",
            }
        return _AbsResp([_AbsChoice(_AbsMsg(json.dumps(payload)))])


class _AbstentionEMClient:
    def __init__(self) -> None:
        class _Chat:
            completions = _AbstentionEMCompletions()

        self.chat = _Chat()


class _AbstentionMEMClient:
    async def query(self, question: str, temperature: float = 0.0) -> str:
        return "NOT_IN_CORPUS"


@pytest.mark.asyncio
async def test_interrogation_engine_handles_not_in_corpus_abstention() -> None:
    engine = InterrogationEngine(
        em_client=_AbstentionEMClient(),
        em_model="mock-em",
        mem_client=_AbstentionMEMClient(),
        max_grounding_questions=4,
        max_entity_turns=3,
    )
    result = await engine.interrogate("What was Meridian Labs' Series C valuation in 2024?")
    assert "not present" in result.answer.lower() or "not_in_corpus" in result.answer.lower()
    assert result.trace.stage2.final_status == "exhaust"
    assert result.trace.stage1.probes[0].answer == "NOT_IN_CORPUS"
