"""Lightweight unit tests for resource guardrails, eval framework, calibration, and inspect."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from engram.cli import app as cli_app
from engram.evals.framework import (
    BM25Retriever,
    EvalCase,
    EvalSuite,
    HybridRetriever,
    IndexedChunk,
    VectorRAGRetriever,
    _compute_metrics,
    check_benchmark_leakage,
    evaluate_retrieval_track,
    run_comparative_benchmark,
    wilson_ci,
)
from engram.protocol.calibration import CalibrationTracker, calibrate_confidence
from engram.protocol.engine import InterrogationEngine
from engram.resources import (
    MemorySnapshot,
    ResourceGuardError,
    _find_active_model_pids,
    preflight_check,
)
from engram.train.dataset import AdapterManifest
from engram.train.merger import compute_proportional_alpha
from engram.train.mlx_trainer import _promote_best_checkpoint
from engram.train.packager import inspect_cartridge, pack_cartridge


def test_preflight_check_blocks_unsafe_states() -> None:
    healthy = MemorySnapshot(
        total_gb=24.0,
        free_pct=75.0,
        available_gb=14.0,
        swap_used_mb=0.0,
        disk_free_gb=100.0,
        active_model_pids=[],
    )
    assert preflight_check("train", estimated_gb=4.5, snapshot=healthy) == healthy

    busy = MemorySnapshot(
        total_gb=24.0,
        free_pct=75.0,
        available_gb=14.0,
        swap_used_mb=0.0,
        disk_free_gb=100.0,
        active_model_pids=[12345],
    )
    with pytest.raises(ResourceGuardError, match="already running"):
        preflight_check("train", estimated_gb=4.5, snapshot=busy)

    low_mem = MemorySnapshot(
        total_gb=24.0,
        free_pct=10.0,
        available_gb=2.0,
        swap_used_mb=1024.0,
        disk_free_gb=100.0,
        active_model_pids=[],
    )
    with pytest.raises(ResourceGuardError, match="memory free percentage"):
        preflight_check("train", estimated_gb=4.5, snapshot=low_mem)

    high_swap = MemorySnapshot(
        total_gb=24.0,
        free_pct=25.0,
        available_gb=12.0,
        swap_used_mb=6144.0,
        disk_free_gb=100.0,
        active_model_pids=[],
    )
    with pytest.raises(ResourceGuardError, match="swap usage"):
        preflight_check("train", estimated_gb=4.5, snapshot=high_swap)


def test_process_detection_excludes_ancestry_but_catches_independent_jobs() -> None:
    ps_table = "\n".join(
        [
            "  PID  PPID COMMAND",
            "  300     1 /bin/zsh -c time HF_HUB_OFFLINE=1 .venv/bin/engram eval --suite s.json",
            "  400   300 /bin/zsh -c .venv/bin/engram eval --suite s.json",
            "  500   400 /Users/varada/Projects/engram-lm/.venv/bin/python .venv/bin/engram eval --suite s.json",
            "  777     1 /Applications/Antigravity.app/agy --add-dir=/Users/varada/Projects/engram-lm",
            "  888     1 .venv/bin/engram inspect artifacts/demo.engram",
            "  999     1 .venv/bin/python -m mlx_lm.lora --model Qwen/Qwen2.5-1.5B-Instruct",
        ]
    )
    # Independent mlx_lm process (999) is detected; launcher ancestry (300, 400, 500) and unrelated (777, 888) are excluded
    assert _find_active_model_pids(ps_table, my_pid=500, my_ppid=400) == [999]

    # Without PID 999: zsh -c wrapped CLI returns empty
    ps_clean = "\n".join(ps_table.splitlines()[:-1])
    assert _find_active_model_pids(ps_clean, my_pid=500, my_ppid=400) == []

    # Direct CLI execution (no launcher shell in ps) returns empty
    ps_direct = "\n".join(
        [
            "  PID  PPID COMMAND",
            "  500     1 /Users/varada/Projects/engram-lm/.venv/bin/python .venv/bin/engram eval --suite s.json",
            "  777     1 /Applications/Antigravity.app/agy --add-dir=/Users/varada/Projects/engram-lm",
            "  888     1 .venv/bin/engram inspect artifacts/demo.engram",
        ]
    )
    assert _find_active_model_pids(ps_direct, my_pid=500, my_ppid=1) == []


def test_proportional_alpha_prevents_exponential_forgetting() -> None:
    # Over 8 consecutive small syncs, delta weight stays proportional instead of fixed 0.35
    alpha_1 = compute_proportional_alpha(prior_samples=600, delta_samples=30)
    assert alpha_1 == pytest.approx(0.05)
    alpha_2 = compute_proportional_alpha(prior_samples=100, delta_samples=50)
    assert alpha_2 == pytest.approx(0.3333, abs=1e-4)
    assert compute_proportional_alpha(prior_samples=500, delta_samples=0) == 0.0
    assert compute_proportional_alpha(prior_samples=0, delta_samples=25) == 0.5
    assert compute_proportional_alpha(prior_samples=-10, delta_samples=-5) == 0.0


def test_calibration_tracker_and_ece() -> None:
    assert calibrate_confidence(0.99, temperature=1.5) < 0.99
    tracker = CalibrationTracker(confidence_threshold=0.55, temperature=1.5)
    tracker.record("Q1", raw_confidence=0.95, is_correct=True, abstained=False, expected_abstention=False)
    tracker.record("Q2", raw_confidence=0.90, is_correct=False, abstained=False, expected_abstention=True)
    tracker.record("Q3", raw_confidence=0.88, is_correct=True, abstained=True, expected_abstention=True)
    tracker.record("Q4", raw_confidence=0.80, is_correct=False, abstained=True, expected_abstention=False)
    summary = tracker.summarize()
    assert summary.total == 4
    assert summary.correct_answers == 1
    assert summary.false_confidence == 1
    assert summary.correct_abstentions == 1
    assert summary.incorrect_abstentions == 1
    assert 0.0 <= summary.expected_calibration_error <= 1.0
    assert 0.0 <= summary.brier_score <= 1.0
    assert summary.auroc is not None and 0.0 <= summary.auroc <= 1.0

    single_class = CalibrationTracker()
    single_class.record("Q1", raw_confidence=0.9, is_correct=True, abstained=False, expected_abstention=False)
    assert single_class.summarize().auroc is None


def test_inspect_cartridge_and_cli_without_loading_weights(tmp_path: Path) -> None:
    src = tmp_path / "demo_src"
    src.mkdir()
    save_file({"w": np.zeros((2, 2), dtype=np.float32)}, str(src / "adapters.safetensors"))
    (src / "adapter_config.json").write_text('{"num_layers": 24}', encoding="utf-8")
    (src / "corpus_state.json").write_text('{"files": {"a.md": "1", "b.md": "2"}}', encoding="utf-8")
    manifest = AdapterManifest(
        name="demo_src",
        backend="mlx",
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_dir=str(src),
        train_samples=50,
        valid_samples=5,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=1e-4,
        iters=150,
    )
    (src / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    archive = tmp_path / "demo.engram"
    pack_cartridge(src, archive)

    info = inspect_cartridge(archive)
    assert info.checksums_valid is True
    assert info.indexed_files_count == 2
    assert info.manifest.schema_version == 2

    runner = CliRunner()
    res = runner.invoke(cli_app, ["inspect", str(archive)])
    assert res.exit_code == 0
    assert "VALID" in res.output
    assert "demo_src" in res.output


@pytest.mark.asyncio
async def test_comparative_eval_framework_and_leakage_check(tmp_path: Path) -> None:
    suite = EvalSuite(
        name="sample_suite",
        seed=42,
        cases=[
            EvalCase(
                id="c1",
                question="Which protocol did Dr. Lukas Meyer design before joining Meridian Labs?",
                expected_answer="Aegis-256",
                category="multi_hop",
            ),
            EvalCase(
                id="c2",
                question="What was Meridian Labs' Series D valuation in 2026?",
                expected_answer="NOT_IN_CORPUS",
                category="unanswerable",
                expected_abstention=True,
            ),
        ],
    )

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Which protocol did Dr. Lukas Meyer design before joining Meridian Labs?",
                    },
                    {"role": "assistant", "content": "Aegis-256"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    leakage = check_benchmark_leakage(suite.cases, train_jsonl)
    assert leakage.has_leakage is True
    assert leakage.leaked_case_ids == ["c1"]

    async def _mock_rag(q: str, ctx: list[Any]) -> str:
        joined = " ".join(c.text for c in ctx)
        return "Aegis-256" if "Aegis-256" in joined else "NOT_IN_CORPUS"

    async def _mock_engram(q: str) -> str:
        return "NOT_IN_CORPUS" if "Series D" in q else "Aegis-256"

    report = await run_comparative_benchmark(
        suite=suite,
        corpus_dir=Path("examples/sample_corpus"),
        engram_runner=_mock_engram,
        rag_runner=_mock_rag,
        train_jsonl=train_jsonl,
    )
    methods = {r.method: r for r in report.results}
    assert {"BM25", "VectorRAG", "HybridRAG", "Engram (MeMo)"} <= set(methods)
    assert methods["Engram (MeMo)"].accuracy == 1.0
    assert methods["Engram (MeMo)"].hallucination_rate == 0.0

    # Retrieval-only run must NOT fabricate Track B answer metrics
    ret_only = await run_comparative_benchmark(
        suite=suite,
        corpus_dir=Path("examples/sample_corpus"),
    )
    assert len(ret_only.retrieval_results) == 3
    assert ret_only.qa_results == []
    assert ret_only.results == []
    lo, hi = wilson_ci(2, 2)
    assert 0.0 < lo <= hi <= 1.0


@pytest.mark.asyncio
async def test_fast_depth_and_probe_cache_deduplication() -> None:
    @dataclass
    class _Msg:
        content: str

    @dataclass
    class _Choice:
        message: _Msg

    @dataclass
    class _Resp:
        choices: list[_Choice]

    class _FastEMCompletions:
        def __init__(self) -> None:
            self.calls = 0

        async def create(self, **kwargs: Any) -> _Resp:
            self.calls += 1
            prompt = kwargs["messages"][0]["content"]
            if "Stage 1 — Grounding" in prompt:
                payload: dict[str, Any] = {
                    "sub_questions": ["Who led Project Helios?", "Who led Project Helios?"]
                }
            else:
                payload = {"final_answer": "Dr. Lukas Meyer", "justification": "Cached Stage 1."}
            return _Resp([_Choice(_Msg(json.dumps(payload)))])

    class _FastEMClient:
        def __init__(self) -> None:
            class _Chat:
                completions = _FastEMCompletions()

            self.chat = _Chat()

    class _CountingMEM:
        def __init__(self) -> None:
            self.mem_calls = 0

        async def query(self, question: str, temperature: float = 0.0) -> str:
            self.mem_calls += 1
            return "Dr. Lukas Meyer"

    mem = _CountingMEM()
    em = _FastEMClient()
    engine = InterrogationEngine(em_client=em, em_model="mock-em", mem_client=mem)
    res = await engine.interrogate("Who led Project Helios?", depth="fast")
    assert res.answer == "Dr. Lukas Meyer"
    # Duplicate Stage 1 sub-question hits cache -> MEM called only once!
    assert mem.mem_calls == 1
    assert res.trace.stage1.probes[1].cached is True
    # Fast depth skips Stage 2 & Stage 3 verification -> only 2 EM calls total!
    assert em.chat.completions.calls == 2


@pytest.mark.asyncio
async def test_retrievers_determinism_hybrid_abstention_and_near_leakage(tmp_path: Path) -> None:
    chunks = [
        IndexedChunk(doc_id="d1", title="Doc 1", text="Aegis-256 uses ChaCha20-Poly1305."),
        IndexedChunk(doc_id="d2", title="Doc 2", text="Meridian Labs was founded in Zurich."),
    ]
    vec_a = VectorRAGRetriever(chunks)
    vec_b = VectorRAGRetriever(chunks)
    assert vec_a.retrieve("Aegis-256 protocol", top_k=1) == vec_b.retrieve("Aegis-256 protocol", top_k=1)

    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(bm25, vec_a)
    assert hybrid.retrieve("zzzzqxwvut", top_k=2) == []

    metrics = await _compute_metrics(
        "BM25",
        [EvalCase(id="u1", question="Unanswerable?", expected_answer="NOT_IN_CORPUS", expected_abstention=True)],
        [("wrong chunk", False, 1.0)],
    )
    assert metrics.abstention_precision == 0.0
    assert metrics.abstention_recall == 0.0
    assert metrics.hallucination_rate == 1.0

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Which protocol did Dr. Lukas Meyer design at Meridian Labs?"},
                    {"role": "assistant", "content": "Aegis-256"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    near_dup = EvalCase(
        id="near1",
        question="Which protocol did Dr Lukas Meyer design at Meridian Labs",
        expected_answer="Aegis-256",
    )
    assert check_benchmark_leakage([near_dup], train_jsonl).leaked_case_ids == ["near1"]


@pytest.mark.asyncio
async def test_track_a_retrieval_and_track_b_shared_rag_qa(tmp_path: Path) -> None:
    chunks = [
        IndexedChunk(doc_id="doc_crypto", title="Crypto", text="Aegis-256 uses ChaCha20-Poly1305."),
        IndexedChunk(doc_id="doc_org", title="Org", text="Meridian Labs was founded in Zurich."),
        IndexedChunk(doc_id="doc_misc", title="Misc", text="Unrelated cafeteria menu details."),
    ]
    suite = EvalSuite(
        name="tracks_test",
        cases=[
            EvalCase(
                id="q1",
                question="What cipher does Aegis-256 use?",
                expected_answer="ChaCha20-Poly1305",
                relevant_doc_ids=["doc_crypto"],
            ),
            EvalCase(
                id="q2",
                question="What is Meridian Labs' 2027 revenue?",
                expected_answer="NOT_IN_CORPUS",
                expected_abstention=True,
            ),
        ],
    )
    bm25 = BM25Retriever(chunks)
    vec = VectorRAGRetriever(chunks)
    hybrid = HybridRetriever(bm25, vec)
    ret_metrics = evaluate_retrieval_track(
        suite, chunks, {"BM25": bm25, "VectorRAG": vec, "HybridRAG": hybrid}, top_k=3
    )
    assert [m.method for m in ret_metrics] == ["BM25", "VectorRAG", "HybridRAG"]
    assert all(m.relevance_source == "explicit_doc_ids" for m in ret_metrics)
    assert all(m.n_queries == 1 for m in ret_metrics)
    assert ret_metrics[0].recall_at_1 == 1.0
    assert ret_metrics[0].mrr == 1.0
    assert ret_metrics[0].ndcg_at_k == 1.0

    rag_prompts: list[str] = []

    async def _shared_rag_llm(question: str, context: list[IndexedChunk]) -> str:
        rag_prompts.append(question)
        joined = " ".join(c.text for c in context)
        return "ChaCha20-Poly1305" if "ChaCha20-Poly1305" in joined else "NOT_IN_CORPUS"

    async def _mock_engram(question: str) -> str:
        return "ChaCha20-Poly1305" if "Aegis-256" in question else "NOT_IN_CORPUS"

    async def _custom_grader(case: EvalCase, pred: str, abstained: bool) -> bool:
        if case.expected_abstention:
            return abstained
        return pred.strip() == case.expected_answer

    report = await run_comparative_benchmark(
        suite=suite,
        corpus_dir=Path("examples/sample_corpus"),
        engram_runner=_mock_engram,
        rag_runner=_shared_rag_llm,
        grader=_custom_grader,
    )
    assert len(report.retrieval_results) == 3
    assert [m.method for m in report.qa_results] == ["BM25", "VectorRAG", "HybridRAG", "Engram (MeMo)"]
    assert len(rag_prompts) > 0
    assert any("shared" in note.lower() or "same answering model" in note.lower() for note in report.architectural_notes)


def test_separated_calibration_and_edge_cases() -> None:
    empty = CalibrationTracker().summarize()
    assert empty.total == 0
    assert empty.answer_calibration is not None and empty.answer_calibration.count == 0
    assert empty.abstention_calibration is not None and empty.abstention_calibration.count == 0
    assert empty.auroc is None

    # Confident correct answers + low-confidence correct abstention must NOT distort answer ECE!
    tracker = CalibrationTracker(confidence_threshold=0.55, temperature=1.0)
    tracker.record("A1", raw_confidence=1.0, is_correct=True, abstained=False, expected_abstention=False)
    tracker.record("A2", raw_confidence=0.0, is_correct=False, abstained=False, expected_abstention=False)
    tracker.record("U1", raw_confidence=0.1, is_correct=True, abstained=True, expected_abstention=True)
    summary_1bin = tracker.summarize(num_bins=1)
    summary_10bin = tracker.summarize(num_bins=10)
    assert summary_1bin.answer_calibration is not None
    assert summary_1bin.answer_calibration.positive_class == "correct_answer"
    assert summary_1bin.answer_calibration.auroc == 1.0
    assert summary_1bin.abstention_calibration is not None
    assert summary_1bin.abstention_calibration.positive_class == "correct_abstention"
    assert summary_1bin.abstention_calibration.auroc is None  # single class in abstention track
    assert summary_10bin.answer_calibration is not None
    assert summary_10bin.answer_calibration.expected_calibration_error == pytest.approx(0.0, abs=1e-4)


def test_extended_leakage_across_valid_sync_and_answers(tmp_path: Path) -> None:
    def _write_jsonl(path: Path, q: str, a: str) -> None:
        path.write_text(
            json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}) + "\n",
            encoding="utf-8",
        )

    train_p = tmp_path / "train.jsonl"
    valid_p = tmp_path / "valid.jsonl"
    sync_p = tmp_path / "sync_delta.jsonl"
    _write_jsonl(train_p, "Train question?", "Alpha")
    _write_jsonl(valid_p, "Which validation fact?", "Beta")
    _write_jsonl(sync_p, "Synced delta question?", "Unique Compound Answer XYZ")

    cases = [
        EvalCase(id="c_valid", question="Which validation fact?", expected_answer="Beta"),
        EvalCase(id="c_ans", question="Completely different wording?", expected_answer="Unique Compound Answer XYZ"),
        EvalCase(id="c_clean", question="Fresh unseen question?", expected_answer="Gamma"),
    ]
    report = check_benchmark_leakage(
        cases, train_jsonl=train_p, valid_jsonl=valid_p, sync_jsonl_paths=[sync_p]
    )
    assert report.has_leakage is True
    assert set(report.leaked_case_ids) == {"c_valid", "c_ans"}
    assert "question_exact" in report.leakage_reasons["c_valid"]
    assert "expected_answer_overlap" in report.leakage_reasons["c_ans"]
    assert len(report.limitations) > 0


def test_proportional_alpha_comprehensive_edge_cases() -> None:
    assert compute_proportional_alpha(0, 50) == 0.5
    assert compute_proportional_alpha(500, 0) == 0.0
    assert compute_proportional_alpha(100, 100) == 0.5
    assert compute_proportional_alpha(10, 10000) == 0.5
    assert compute_proportional_alpha(-5, -1) == 0.0

    # Simulate 10 repeated merges of 20 delta samples onto a 600-sample cartridge
    prior = 600
    retention_prop = 1.0
    retention_fixed = 1.0
    for _ in range(10):
        a = compute_proportional_alpha(prior, 20)
        retention_prop *= 1.0 - a
        retention_fixed *= 1.0 - 0.35
        prior += 20
    assert retention_prop > 0.5
    assert retention_fixed < 0.02


def test_promote_best_checkpoint_handles_mlx_zero_based_iterations(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "eval_v2"
    adapter_dir.mkdir()
    (adapter_dir / "0000025_adapters.safetensors").write_bytes(b"ckpt-25")
    (adapter_dir / "0000125_adapters.safetensors").write_bytes(b"ckpt-125-best")
    (adapter_dir / "0000150_adapters.safetensors").write_bytes(b"ckpt-150-final")
    adapter_file = adapter_dir / "adapters.safetensors"
    adapter_file.write_bytes(b"ckpt-150-final")

    # mlx_lm reports iteration = it - 1 (124 for checkpoint 0000125)
    best_iter, best_loss = _promote_best_checkpoint(
        adapter_dir=adapter_dir,
        adapter_file=adapter_file,
        val_losses={24: 1.784, 124: 0.176, 149: 0.328},
    )
    assert best_iter == 125
    assert best_loss == pytest.approx(0.176)
    assert adapter_file.read_bytes() == b"ckpt-125-best"
