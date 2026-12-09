"""Unit tests for independent multi-fact grading and chunk-size forwarding."""

from __future__ import annotations

from pathlib import Path

from engram.evals.framework import (
    EvalCase,
    build_chunks_from_corpus,
    grade_case_facts,
    safe_answer_grader,
)


def test_grade_case_facts_scores_multi_sentence_facts_independently() -> None:
    case = EvalCase(
        id="h_cf_01",
        question="What is the work_mem_limit and Wasm UDF linear memory bound?",
        expected_answer="512 MB and 16 MB",
        expected_answers=["512 MB", "16 MB"],
        category="cross_file",
    )
    pred = (
        "The work_mem_limit for Borealis hash joins is 512 MB. "
        "The linear memory bound for Wasm UDFs is 16 MB."
    )
    # Old single-string grader rejects multi-sentence split; grade_case_facts scores both sub-facts
    assert safe_answer_grader(case, pred, False) is False
    all_ok, matched, total = grade_case_facts(case, pred, False)
    assert all_ok is True
    assert matched == 2
    assert total == 2

    partial_pred = "The work_mem_limit is 512 MB. The Wasm limit is 32 MB."
    all_ok_p, matched_p, total_p = grade_case_facts(case, partial_pred, False)
    assert all_ok_p is False
    assert matched_p == 1
    assert total_p == 2


def test_grade_case_facts_preserves_single_fact_and_abstention_behavior() -> None:
    single = EvalCase(id="s1", question="Port?", expected_answer="26257", category="direct")
    assert grade_case_facts(single, "TCP port 26257.", False) == (True, 1, 1)
    assert grade_case_facts(single, "NOT_IN_CORPUS", True) == (False, 0, 1)

    unans = EvalCase(
        id="u1",
        question="Unknown?",
        expected_answer="NOT_IN_CORPUS",
        expected_answers=["should_be_ignored_on_abstention"],
        category="unanswerable",
        expected_abstention=True,
    )
    assert grade_case_facts(unans, "NOT_IN_CORPUS", True) == (True, 1, 1)
    assert grade_case_facts(unans, "42", False) == (False, 0, 1)


def test_build_chunks_from_corpus_respects_custom_chunk_size(tmp_path: Path) -> None:
    doc = tmp_path / "01_long.md"
    para = "Borealis v4.2 uses Zstandard compression on 64 MB SSTable blocks.\n\n"
    doc.write_text("# Doc\n" + (para * 30), encoding="utf-8")

    large = build_chunks_from_corpus(tmp_path, chunk_size_chars=3200, overlap_chars=320)
    small = build_chunks_from_corpus(tmp_path, chunk_size_chars=1000, overlap_chars=100)
    assert len(small) > len(large)
    assert all(len(c.text) <= 1050 for c in small)
