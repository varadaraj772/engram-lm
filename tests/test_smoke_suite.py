"""Lightweight verification tests for the reproducible smoke-test corpus and Track A/B evals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from engram.cli import app as cli_app
from engram.evals.framework import (
    BenchmarkReport,
    BM25Retriever,
    EvalCase,
    EvalSuite,
    HybridRetriever,
    IndexedChunk,
    VectorRAGRetriever,
    _compute_metrics,
    build_chunks_from_corpus,
    default_answer_grader,
    evaluate_retrieval_track,
    make_openai_rag_runner,
    run_comparative_benchmark,
)

SMOKE_CORPUS = Path("examples/smoke_corpus")
SMOKE_SUITE_PATH = Path("examples/smoke_suite.json")
SMOKE_SUITE_5Q_PATH = Path("examples/smoke_suite_5q.json")


def test_smoke_corpus_and_suite_structure_and_doc_ids() -> None:
    chunks = build_chunks_from_corpus(SMOKE_CORPUS)
    corpus_doc_ids = {c.doc_id for c in chunks}
    assert 5 <= len(corpus_doc_ids) <= 10

    suite = EvalSuite.from_json(SMOKE_SUITE_PATH)
    assert len(suite.cases) == 25
    counts = Counter(c.category for c in suite.cases)
    assert counts == {
        "direct": 5,
        "multi_hop": 5,
        "cross_file": 5,
        "distractor": 5,
        "unanswerable": 5,
    }

    for case in suite.cases:
        if case.expected_abstention:
            assert case.category == "unanswerable"
            assert case.relevant_doc_ids == []
        else:
            assert case.relevant_doc_ids, f"{case.id} missing relevant_doc_ids"
            assert set(case.relevant_doc_ids) <= corpus_doc_ids

    suite_5q = EvalSuite.from_json(SMOKE_SUITE_5Q_PATH)
    assert len(suite_5q.cases) == 5


def test_retrievers_share_corpus_and_track_a_relevance() -> None:
    suite = EvalSuite.from_json(SMOKE_SUITE_PATH)
    chunks = build_chunks_from_corpus(SMOKE_CORPUS)

    bm25 = BM25Retriever(chunks)
    vec = VectorRAGRetriever(chunks)
    hybrid = HybridRetriever(bm25, vec)

    assert bm25._chunks is chunks  # noqa: SLF001
    assert vec._chunks is chunks  # noqa: SLF001

    track_a = evaluate_retrieval_track(
        suite, chunks, {"BM25": bm25, "VectorRAG": vec, "HybridRAG": hybrid}, top_k=5
    )
    assert [m.method for m in track_a] == ["BM25", "VectorRAG", "HybridRAG"]
    for m in track_a:
        assert m.n_queries == 20  # 5 unanswerable cases excluded from IR relevance metrics
        assert m.relevance_source == "explicit_doc_ids"
        assert 0.0 <= m.recall_at_1 <= m.recall_at_3 <= m.recall_at_5 <= 1.0
        assert 0.0 <= m.precision_at_k <= 1.0
        assert 0.0 <= m.mrr <= 1.0
        assert 0.0 <= m.ndcg_at_k <= 1.0


def test_answer_grader_variations() -> None:
    case = EvalCase(
        id="g1",
        question="Who leads Project Albatross?",
        expected_answer="Dr. Elena Rostova",
        category="direct",
    )
    assert default_answer_grader(case, "dr. elena rostova", abstained=False, mode="normalized")
    assert default_answer_grader(
        case, "Project Albatross is led by Dr. Elena Rostova.", abstained=False, mode="normalized"
    )
    assert not default_answer_grader(
        case, "Project Albatross is led by Dr. Elena Rostova.", abstained=False, mode="exact"
    )
    assert default_answer_grader(case, "Dr. Elena Rostova", abstained=False, mode="exact")
    assert not default_answer_grader(case, "NOT_IN_CORPUS", abstained=True, mode="normalized")

    unans = EvalCase(
        id="g2",
        question="Unknown?",
        expected_answer="NOT_IN_CORPUS",
        category="unanswerable",
        expected_abstention=True,
    )
    assert default_answer_grader(unans, "NOT_IN_CORPUS", abstained=True)
    assert not default_answer_grader(unans, "Munich", abstained=False)

    short_num = EvalCase(
        id="g3", question="Total units?", expected_answer="30", category="cross_file"
    )
    assert default_answer_grader(short_num, "There are 30 units deployed.", abstained=False)
    assert not default_answer_grader(short_num, "There are 300 units deployed.", abstained=False)


@pytest.mark.asyncio
async def test_track_a_and_track_b_separation_and_rag_context() -> None:
    suite = EvalSuite.from_json(SMOKE_SUITE_5Q_PATH)
    seen_contexts: list[tuple[str, list[str]]] = []

    async def _mock_rag_runner(question: str, context_chunks: list[IndexedChunk]) -> str:
        seen_contexts.append((question, [c.doc_id for c in context_chunks]))
        text = " ".join(c.text for c in context_chunks)
        for ans in ("Munich", "Dr. Elena Rostova", "35%", "48V LiFePO4"):
            if ans in text:
                return ans
        return "NOT_IN_CORPUS"

    async def _mock_engram_runner(question: str) -> str:
        if "Series B" in question:
            return "NOT_IN_CORPUS"
        if "city" in question:
            return "Munich"
        if "Albatross" in question:
            return "Dr. Elena Rostova"
        if "BMS heater" in question:
            return "35%"
        return "48V LiFePO4"

    report = await run_comparative_benchmark(
        suite=suite,
        corpus_dir=SMOKE_CORPUS,
        engram_runner=_mock_engram_runner,
        rag_runner=_mock_rag_runner,
        top_k=3,
    )

    # Track A excludes Engram; Track B includes all 4 methods
    assert [m.method for m in report.retrieval_results] == ["BM25", "VectorRAG", "HybridRAG"]
    assert [m.method for m in report.qa_results] == [
        "BM25",
        "VectorRAG",
        "HybridRAG",
        "Engram (MeMo)",
    ]
    assert report.qa_results[-1].accuracy == 1.0
    assert len(seen_contexts) > 0
    assert all(len(doc_ids) <= 3 for _, doc_ids in seen_contexts)
    assert any("parametric" in note.lower() for note in report.architectural_notes)


def test_expanded_eval_corpus_v2_structure_and_multi_chunk() -> None:
    corpus_dir = Path("examples/eval_corpus_v2")
    suite = EvalSuite.from_json(Path("examples/eval_suite_v2.json"))
    chunks = build_chunks_from_corpus(corpus_dir)
    doc_ids = {c.doc_id for c in chunks}
    assert len(doc_ids) >= 30
    assert len(chunks) >= len(doc_ids) * 2  # multiple chunks per document
    assert len(suite.cases) == 30
    counts = Counter(c.category for c in suite.cases)
    assert counts == {
        "direct": 5,
        "multi_hop": 5,
        "cross_file": 5,
        "paraphrased": 5,
        "distractor": 5,
        "unanswerable": 5,
    }
    for case in suite.cases:
        if case.expected_abstention:
            assert case.relevant_doc_ids == []
        else:
            assert case.relevant_doc_ids
            assert set(case.relevant_doc_ids) <= doc_ids


@pytest.mark.asyncio
async def test_track_b_error_accounting_outcomes_tokens_and_checkpoint(tmp_path: Path) -> None:
    cases = [
        EvalCase(id="a1", question="Q1", expected_answer="Munich", category="direct"),
        EvalCase(id="a2", question="Q2", expected_answer="Zurich", category="direct"),
        EvalCase(id="a3", question="Q3", expected_answer="Paris", category="direct"),
        EvalCase(id="u1", question="U1", expected_answer="NOT_IN_CORPUS", category="unanswerable", expected_abstention=True),
        EvalCase(id="e1", question="E1", expected_answer="Berlin", category="multi_hop"),
        EvalCase(id="eu1", question="EU1", expected_answer="NOT_IN_CORPUS", category="unanswerable", expected_abstention=True),
    ]
    # All-error case must NOT produce misleading 1.0 abstention precision/recall
    all_err = await _compute_metrics(
        "BM25",
        cases,
        [("[ERROR] ConnectError: refused (not_in_corpus)", True, 1.0) for _ in cases],
    )
    assert all_err.all_failed is True
    assert all_err.error_count == 6
    assert all_err.valid_count == 0
    assert all_err.accuracy == 0.0
    assert all_err.valid_accuracy == 0.0
    assert all_err.abstention_precision == 0.0
    assert all_err.abstention_recall == 0.0
    assert all(r["outcome"] == "model_error" and r["abstained"] is False for r in all_err.case_records)

    # Mixed 5 outcomes + token usage capture + per-request timeout + checkpoint
    mixed = await _compute_metrics(
        "BM25",
        cases,
        [
            ("Munich", False, 10.0),          # correct_answer
            ("London", False, 10.0),          # incorrect_answer
            ("NOT_IN_CORPUS", True, 10.0),    # incorrect_abstention
            ("NOT_IN_CORPUS", True, 10.0),    # correct_abstention
            ("[ERROR] TimeoutError:", False, 45.0),  # model_error
            ("[ERROR] ConnectError:", False, 10.0),  # model_error on unanswerable
        ],
        prompt_tokens=120,
        completion_tokens=30,
        token_usage_available=True,
    )
    outcomes = {r["case_id"]: r["outcome"] for r in mixed.case_records}
    assert outcomes == {
        "a1": "correct_answer",
        "a2": "incorrect_answer",
        "a3": "incorrect_abstention",
        "u1": "correct_abstention",
        "e1": "model_error",
        "eu1": "model_error",
    }
    assert mixed.valid_count == 4
    assert mixed.error_count == 2
    assert mixed.valid_accuracy == pytest.approx(0.5)  # 2 hits / 4 valid
    assert mixed.category_error_counts == {"multi_hop": 1, "unanswerable": 1}
    assert mixed.token_usage_available is True
    assert mixed.prompt_tokens == 120 and mixed.completion_tokens == 30

    @dataclass
    class _Usage:
        prompt_tokens: int
        completion_tokens: int

    @dataclass
    class _Msg:
        content: str

    @dataclass
    class _Choice:
        message: _Msg

    @dataclass
    class _Resp:
        choices: list[_Choice]
        usage: _Usage | None

    class _MockCompletions:
        async def create(self, **kwargs: Any) -> _Resp:
            q = kwargs["messages"][1]["content"]
            if "NOT_IN_CORPUS_CHECK" in q:
                return _Resp([_Choice(_Msg("NOT_IN_CORPUS"))], None)
            return _Resp([_Choice(_Msg("Munich"))], _Usage(40, 5))

    class _MockClient:
        class _Chat:
            completions = _MockCompletions()

        chat = _Chat()

    runner = make_openai_rag_runner(_MockClient(), "mock-model", timeout_s=5.0)
    ckpt = tmp_path / "ckpt.json"
    suite = EvalSuite.from_json(SMOKE_SUITE_5Q_PATH)
    original_write_text = Path.write_text
    ckpt_writes: list[int] = []

    def _spy_write_text(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if self == ckpt:
            parsed = BenchmarkReport.model_validate_json(data)
            ckpt_writes.append(sum(m.n_total for m in parsed.qa_results))
        return original_write_text(self, data, *args, **kwargs)

    # Verify per-question checkpointing writes valid partial BenchmarkReport JSONs
    monkeypatch_orig = Path.write_text
    Path.write_text = _spy_write_text  # type: ignore[method-assign]
    try:
        await run_comparative_benchmark(
            suite=suite, corpus_dir=SMOKE_CORPUS, rag_runner=runner, checkpoint_path=ckpt
        )
    finally:
        Path.write_text = monkeypatch_orig  # type: ignore[method-assign]

    assert ckpt.exists()
    # Initial (0) + 5 questions * 3 methods = 16 valid checkpoint writes
    assert len(ckpt_writes) == 16
    assert ckpt_writes[:4] == [0, 1, 2, 3]
    loaded = BenchmarkReport.model_validate_json(ckpt.read_text(encoding="utf-8"))
    assert len(loaded.qa_results) == 3
    assert all(m.token_usage_available is True and m.prompt_tokens == 200 for m in loaded.qa_results)


def test_cli_eval_rag_reader_none_mlx_and_openai_without_loading_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = CliRunner()

    # 1. Track A retrieval-only (--rag-reader none)
    out_none = tmp_path / "track_a.json"
    res_none = runner.invoke(
        cli_app,
        [
            "eval",
            "--corpus",
            str(SMOKE_CORPUS),
            "--suite",
            str(SMOKE_SUITE_5Q_PATH),
            "--rag-reader",
            "none",
            "--report-out",
            str(out_none),
        ],
    )
    assert res_none.exit_code == 0
    rep_none = BenchmarkReport.model_validate_json(out_none.read_text(encoding="utf-8"))
    assert len(rep_none.retrieval_results) == 3
    assert rep_none.qa_results == []
    assert rep_none.rag_reader_backend is None

    # 2. Track B with --rag-reader mlx (mocked LocalChatClient, zero model weights)
    recorded_calls: list[dict[str, Any]] = []

    @dataclass
    class _Msg:
        content: str

    @dataclass
    class _Choice:
        message: _Msg

    @dataclass
    class _Resp:
        choices: list[_Choice]

    class _MockCompletions:
        async def create(self, **kwargs: Any) -> _Resp:
            recorded_calls.append(kwargs)
            return _Resp([_Choice(_Msg("Munich"))])

    class _MockChat:
        completions = _MockCompletions()

    class _MockLocalClient:
        def __init__(self, model: str, backend: str = "auto", max_tokens: int = 1536) -> None:
            self.model = model
            self.backend = backend
            self.max_tokens = max_tokens
            self.chat = _MockChat()

    monkeypatch.setattr("engram.cli.LocalChatClient", _MockLocalClient)
    monkeypatch.setattr("engram.cli.AsyncOpenAI", lambda **_kwargs: _MockLocalClient("em"))
    monkeypatch.setattr("engram.cli._guard_memory", lambda *_a, **_kw: None)

    out_mlx = tmp_path / "track_b_mlx.json"
    res_mlx = runner.invoke(
        cli_app,
        [
            "eval",
            "--corpus",
            str(SMOKE_CORPUS),
            "--suite",
            str(SMOKE_SUITE_5Q_PATH),
            "--rag-reader",
            "mlx",
            "--report-out",
            str(out_mlx),
        ],
    )
    assert res_mlx.exit_code == 0
    rep_mlx = BenchmarkReport.model_validate_json(out_mlx.read_text(encoding="utf-8"))
    assert rep_mlx.rag_reader_backend == "mlx"
    assert rep_mlx.rag_reader_model == "Qwen/Qwen2.5-3B-Instruct"
    assert rep_mlx.rag_temperature == 0.0
    assert rep_mlx.rag_max_tokens == 256
    assert rep_mlx.rag_timeout_s == 45.0
    assert rep_mlx.engram_adapter is None
    assert [m.method for m in rep_mlx.qa_results] == ["BM25", "VectorRAG", "HybridRAG"]
    assert all(
        c["temperature"] == 0.0 and c["max_tokens"] == 256 and c["model"] == "Qwen/Qwen2.5-3B-Instruct"
        for c in recorded_calls
    )

    # 3. Track B with --rag-reader openai (mocked AsyncOpenAI)
    out_oai = tmp_path / "track_b_openai.json"
    res_oai = runner.invoke(
        cli_app,
        [
            "eval",
            "--corpus",
            str(SMOKE_CORPUS),
            "--suite",
            str(SMOKE_SUITE_5Q_PATH),
            "--rag-reader",
            "openai",
            "--rag-model",
            "qwen2.5:7b-instruct",
            "--report-out",
            str(out_oai),
        ],
    )
    assert res_oai.exit_code == 0
    rep_oai = BenchmarkReport.model_validate_json(out_oai.read_text(encoding="utf-8"))
    assert rep_oai.rag_reader_backend == "openai"
    assert rep_oai.rag_reader_model == "qwen2.5:7b-instruct"

    # 4. Track C combined Engram + MLX RAG with --grade-mode safe (all mocked, zero weights)
    adapter_dir = tmp_path / "mock_adapter"
    adapter_dir.mkdir()

    class _MockEngine:
        _em_model = "Qwen/Qwen2.5-3B-Instruct"
        _em_client = _MockLocalClient("Qwen/Qwen2.5-3B-Instruct")

        async def interrogate(self, question: str) -> Any:
            class _R:
                answer = "Munich" if "city" in question else "NOT_IN_CORPUS"

            return _R()

    monkeypatch.setattr("engram.cli._build_engine", lambda *_a, **_kw: _MockEngine())
    out_track_c = tmp_path / "track_c.json"
    res_track_c = runner.invoke(
        cli_app,
        [
            "eval",
            "--corpus",
            str(SMOKE_CORPUS),
            "--suite",
            str(SMOKE_SUITE_5Q_PATH),
            "--adapter",
            str(adapter_dir),
            "--rag-reader",
            "mlx",
            "--rag-model",
            "Qwen/Qwen2.5-3B-Instruct",
            "--grade-mode",
            "safe",
            "--local",
            "--report-out",
            str(out_track_c),
        ],
    )
    assert res_track_c.exit_code == 0
    rep_c = BenchmarkReport.model_validate_json(out_track_c.read_text(encoding="utf-8"))
    assert [m.method for m in rep_c.qa_results] == [
        "BM25",
        "VectorRAG",
        "HybridRAG",
        "Engram (MeMo)",
    ]
    assert rep_c.rag_reader_backend == "mlx"
    assert rep_c.rag_reader_model == "Qwen/Qwen2.5-3B-Instruct"
    assert rep_c.engram_adapter == str(adapter_dir)

    # 5. Engram individual question failure is recorded as model_error & checkpointed per question
    class _FlakyEngine:
        _em_model = "Qwen/Qwen2.5-3B-Instruct"
        _em_client = _MockLocalClient("Qwen/Qwen2.5-3B-Instruct")

        async def interrogate(self, question: str) -> Any:
            if "Albatross" in question:
                raise RuntimeError("EM JSON call failed after retries: unterminated string literal")

            class _R:
                answer = "Munich" if "city" in question else "NOT_IN_CORPUS"

            return _R()

    monkeypatch.setattr("engram.cli._build_engine", lambda *_a, **_kw: _FlakyEngine())
    out_flaky = tmp_path / "track_c_flaky.json"
    engram_ckpt_counts: list[int] = []
    orig_write = Path.write_text

    def _track_engram_ckpt(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if self == out_flaky:
            parsed = BenchmarkReport.model_validate_json(data)
            for m in parsed.qa_results:
                if m.method == "Engram (MeMo)":
                    engram_ckpt_counts.append(m.n_total)
        return orig_write(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _track_engram_ckpt)
    res_flaky = runner.invoke(
        cli_app,
        [
            "eval",
            "--corpus",
            str(SMOKE_CORPUS),
            "--suite",
            str(SMOKE_SUITE_5Q_PATH),
            "--adapter",
            str(adapter_dir),
            "--rag-reader",
            "none",
            "--grade-mode",
            "safe",
            "--report-out",
            str(out_flaky),
        ],
    )
    assert res_flaky.exit_code == 0
    assert engram_ckpt_counts == [1, 2, 3, 4, 5, 5]
    rep_flaky = BenchmarkReport.model_validate_json(out_flaky.read_text(encoding="utf-8"))
    engram_m = rep_flaky.qa_results[0]
    assert engram_m.method == "Engram (MeMo)"
    assert engram_m.error_count == 1
    assert engram_m.valid_count == 4
    err_rec = next(r for r in engram_m.case_records if r["case_id"] == "mh_1")
    assert err_rec["outcome"] == "model_error"
    assert err_rec["is_correct"] is False
    assert err_rec["abstained"] is False
