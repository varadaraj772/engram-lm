"""Unit tests for GroundedIterativeMemory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from engram.hybrid_memory import GroundedIterativeMemory


class _FakeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        content = self._responses.pop(0) if self._responses else "NOT_IN_CORPUS"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


@pytest.mark.asyncio
async def test_single_hop_grounded_answer_with_valid_citation(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "01_alpha.md").write_text("# Alpha\nAlpha uses port 9432 for replication.\n", encoding="utf-8")

    mem = GroundedIterativeMemory(corpus_dir=corpus, client=_FakeClient([]), model="fake")
    cid = mem.chunk_ids[0]
    mem.client = _FakeClient([f"ANSWER: Port 9432. [cite: {cid}]"])

    res = await mem.query("What port does Alpha use?")
    assert not res.abstained
    assert res.answer == "Port 9432."
    assert res.citations == [cid]
    assert res.citation_verified is True
    assert res.hops_used == 1


@pytest.mark.asyncio
async def test_two_hop_retrieval_merges_followup_chunks(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "01_team.md").write_text("# Team\nNadia leads the Frankfurt cluster.\n", encoding="utf-8")
    (corpus / "02_cluster.md").write_text("# Frankfurt\nFrankfurt cluster runs kernel 6.8.12.\n", encoding="utf-8")

    mem = GroundedIterativeMemory(corpus_dir=corpus, client=_FakeClient([]), model="fake", top_k=1)
    cluster_cid = next(
        cid for cid, ch in zip(mem.chunk_ids, mem.chunks) if "6.8.12" in ch.text
    )
    mem.client = _FakeClient([
        "NEED_HOP: Frankfurt cluster kernel version",
        f"ANSWER: 6.8.12 [cite: {cluster_cid}]",
    ])

    res = await mem.query("Which kernel version runs on Nadia's cluster?")
    assert not res.abstained
    assert res.answer == "6.8.12"
    assert res.hops_used == 2
    assert res.follow_up_query == "Frankfurt cluster kernel version"
    assert res.citations == [cluster_cid]
    assert res.citation_verified is True


@pytest.mark.asyncio
async def test_missing_or_fake_citation_abstains(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "01_alpha.md").write_text("# Alpha\nAlpha uses port 9432.\n", encoding="utf-8")

    mem = GroundedIterativeMemory(
        corpus_dir=corpus,
        client=_FakeClient(["ANSWER: Port 9999. [cite: nonexistent_chunk_99]"]),
        model="fake",
    )
    res = await mem.query("What port does Alpha use?")
    assert res.abstained is True
    assert res.answer == "NOT_IN_CORPUS"
    assert res.citation_verified is False
