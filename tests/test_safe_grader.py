"""Regression tests for safe_answer_grader and offline Track B re-grading."""

from __future__ import annotations

from engram.evals.framework import (
    BenchmarkReport,
    EvalCase,
    EvalSuite,
    MethodMetrics,
    safe_answer_grader,
)
from engram.evals.regrade import regrade_benchmark_report


def test_safe_grader_accepts_unambiguous_equivalences() -> None:
    c_zstd = EvalCase(id="d2", question="Compression?", expected_answer="Zstandard (zstd level 3)")
    assert safe_answer_grader(
        c_zstd, "Borealis uses Zstandard (zstd) with level 3 for compressing SSTable blocks.", False
    )

    c_num = EvalCase(id="d4", question="TTL?", expected_answer="14,400")
    assert safe_answer_grader(c_num, "14400", False)

    c_dscp = EvalCase(id="c3", question="DSCP?", expected_answer="DSCP EF")
    assert safe_answer_grader(
        c_dscp,
        "The Kubernetes Operator version is v1.9. The DSCP tag that protects Raft heartbeats is EF (46).",
        False,
    )

    c_min = EvalCase(id="p5", question="TTL?", expected_answer="15-minute")
    assert safe_answer_grader(
        c_min, "Short-lived OIDC identity tokens are valid for 15 minutes.", False
    )


def test_safe_grader_rejects_wrong_numbers_names_identifiers_and_partials() -> None:
    # Wrong numeric values & version prefixes
    assert not safe_answer_grader(EvalCase(id="n1", question="Q", expected_answer="14,400"), "1440", False)
    assert not safe_answer_grader(
        EvalCase(id="n2", question="Q", expected_answer="Zstandard (zstd level 3)"),
        "Borealis uses Zstandard (zstd) with level 4.",
        False,
    )
    assert not safe_answer_grader(
        EvalCase(id="n3", question="Q", expected_answer="KestrelOS 3.2"),
        "KestrelOS 3.2.1",
        False,
    )

    # Wrong people and product names
    assert not safe_answer_grader(
        EvalCase(id="p1", question="Q", expected_answer="Dr. Elena Rostova"),
        "Dr. Nadia Kowalski",
        False,
    )
    assert not safe_answer_grader(
        EvalCase(id="p2", question="Q", expected_answer="Borealis v4.2"),
        "Polaris v2",
        False,
    )

    # Wrong technical identifiers
    assert not safe_answer_grader(
        EvalCase(id="i1", question="Q", expected_answer="DSCP EF"),
        "The DSCP tag is AF11 (10).",
        False,
    )

    # Partial answers
    assert not safe_answer_grader(
        EvalCase(id="part1", question="Q", expected_answer="Zstandard (zstd level 3)"),
        "Zstandard",
        False,
    )
    assert not safe_answer_grader(
        EvalCase(id="part2", question="Q", expected_answer="DSCP EF"),
        "EF",
        False,
    )


def test_safe_grader_rejects_contradictions_empty_and_errors() -> None:
    c_dscp = EvalCase(id="c3", question="Q", expected_answer="DSCP EF")
    assert not safe_answer_grader(c_dscp, "The DSCP tag is AF11, not DSCP EF.", False)

    c_zstd = EvalCase(id="d2", question="Q", expected_answer="Zstandard (zstd level 3)")
    assert not safe_answer_grader(
        c_zstd, "It uses LZ4 instead of Zstandard (zstd level 3).", False
    )

    # Empty, error, and abstention cases
    assert not safe_answer_grader(c_dscp, "", False)
    assert not safe_answer_grader(c_dscp, "[ERROR] TimeoutError: timed out", False)
    assert not safe_answer_grader(c_dscp, "NOT_IN_CORPUS", True)

    c_unans = EvalCase(
        id="u1", question="Q", expected_answer="NOT_IN_CORPUS", expected_abstention=True
    )
    assert safe_answer_grader(c_unans, "NOT_IN_CORPUS", True)
    assert not safe_answer_grader(c_unans, "EUR 500M", False)
    assert not safe_answer_grader(c_unans, "[ERROR] ConnectError", False)


def test_regrade_benchmark_report_and_ambiguous_flagging() -> None:
    suite = EvalSuite(
        name="s",
        cases=[
            EvalCase(id="d4", question="TTL?", expected_answer="14,400", category="direct"),
            EvalCase(id="u1", question="Rev?", expected_answer="NOT_IN_CORPUS", category="unanswerable", expected_abstention=True),
        ],
    )
    orig = MethodMetrics(
        method="BM25",
        n_total=2,
        n_answerable=1,
        n_unanswerable=1,
        accuracy=0.5,
        ci_95_low=0.0945,
        ci_95_high=0.9055,
        abstention_precision=1.0,
        abstention_recall=1.0,
        hallucination_rate=0.0,
        mean_latency_ms=10.0,
        p95_latency_ms=10.0,
        valid_count=2,
        valid_accuracy=0.5,
        case_records=[
            {
                "case_id": "d4",
                "category": "direct",
                "expected_abstention": False,
                "abstained": False,
                "is_correct": False,
                "is_error": False,
                "outcome": "incorrect_answer",
                "prediction": "14400",
                "latency_ms": 10.0,
            },
            {
                "case_id": "u1",
                "category": "unanswerable",
                "expected_abstention": True,
                "abstained": True,
                "is_correct": True,
                "is_error": False,
                "outcome": "correct_abstention",
                "prediction": "NOT_IN_CORPUS",
                "latency_ms": 10.0,
            },
        ],
    )
    rep = BenchmarkReport(suite_name="s", corpus_dir="c", seed=42, qa_results=[orig])
    regraded = regrade_benchmark_report(rep, suite, source_report="test.json")
    assert len(regraded.methods) == 1
    m = regraded.methods[0]
    assert m.original_metrics.accuracy == 0.5
    assert m.revised_metrics.accuracy == 1.0
    assert len(m.changed_decisions) == 1
    assert m.changed_decisions[0].case_id == "d4"
    assert m.diagnostics.formatting_only_mismatches == ["d4"]


def test_safe_grader_adversarial_false_positive_resistance() -> None:
    # 1. Correct number with incorrect unit
    assert not safe_answer_grader(
        EvalCase(id="adv1", question="What is the MVCC TTL in seconds?", expected_answer="14,400"),
        "14400 ms",
        False,
    )
    assert not safe_answer_grader(
        EvalCase(id="adv1b", question="Heartbeat?", expected_answer="150 ms"),
        "150 seconds",
        False,
    )

    # 2. Correct number alongside a contradictory number
    assert not safe_answer_grader(
        EvalCase(id="adv2", question="Heartbeat?", expected_answer="150 ms"),
        "The heartbeat is either 150 ms or 500 ms.",
        False,
    )
    assert not safe_answer_grader(
        EvalCase(id="adv2b", question="TTL?", expected_answer="14,400"),
        "14,400 or 28,800",
        False,
    )

    # 3. Correct entity mentioned alongside conflicting alternative
    assert not safe_answer_grader(
        EvalCase(id="adv3", question="Who is lead?", expected_answer="Dr. Elena Rostova"),
        "The lead could be Dr. Nadia Kowalski or Dr. Elena Rostova.",
        False,
    )

    # 4. Negated expected answer (with intervening words)
    assert not safe_answer_grader(
        EvalCase(id="adv4", question="DSCP?", expected_answer="DSCP EF"),
        "Borealis does not use DSCP EF.",
        False,
    )

    # 5. Correct technical identifier split across unrelated clauses
    assert not safe_answer_grader(
        EvalCase(id="adv5", question="Compression?", expected_answer="Zstandard (zstd level 3)"),
        "Borealis uses Zstandard (zstd). Compaction uses level 3 threads.",
        False,
    )

    # 6. Expected answer embedded in conflicting alternatives
    assert not safe_answer_grader(
        EvalCase(id="adv6", question="Protocol?", expected_answer="Multi-Raft"),
        "Neither Paxos nor Multi-Raft is used here.",
        False,
    )

    # 7. Correct product name with incorrect version/technical suffix
    assert not safe_answer_grader(
        EvalCase(id="adv7", question="Version?", expected_answer="KestrelOS 3.2"),
        "KestrelOS 3.2-beta",
        False,
    )

    # 8. Correct value with incorrect time period
    assert not safe_answer_grader(
        EvalCase(id="adv8", question="Token TTL?", expected_answer="15-minute"),
        "Tokens are valid for 15 hours.",
        False,
    )

    # 9. Similar but distinct names and identifiers
    assert not safe_answer_grader(
        EvalCase(id="adv9", question="Cipher?", expected_answer="XChaCha20-Poly1305"),
        "ChaCha20-Poly1305",
        False,
    )

    # 10. Multiple expected facts where only one is present
    assert not safe_answer_grader(
        EvalCase(id="adv10", question="Compression?", expected_answer="Zstandard (zstd level 3)"),
        "Borealis uses Zstandard (zstd) with level 1.",
        False,
    )
