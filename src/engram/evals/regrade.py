"""Offline Track B re-grading and failure diagnostics without re-running model inference."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from engram.evals.framework import (
    BenchmarkReport,
    EvalCase,
    EvalSuite,
    MethodMetrics,
    safe_answer_grader,
    wilson_ci,
)


class ChangedDecision(BaseModel):
    """Record of a single prediction whose grading changed under safe_answer_grader."""

    method: str
    case_id: str
    category: str
    question: str
    expected_answer: str
    prediction: str
    original_correct: bool
    revised_correct: bool
    reason: str


class FailureDiagnostics(BaseModel):
    """Categorized failure summary across a re-graded Track B method."""

    retrieval_misses: list[str] = Field(default_factory=list)
    incorrect_abstentions: list[str] = Field(default_factory=list)
    hallucinations_under_distractor: list[str] = Field(default_factory=list)
    wrong_entities_or_identifiers: list[str] = Field(default_factory=list)
    formatting_only_mismatches: list[str] = Field(default_factory=list)
    ambiguous_or_unverifiable: list[str] = Field(default_factory=list)


class MethodRegradeResult(BaseModel):
    """Original vs. revised Track B metrics and diagnostics for one method."""

    method: str
    original_metrics: MethodMetrics
    revised_metrics: MethodMetrics
    changed_decisions: list[ChangedDecision] = Field(default_factory=list)
    diagnostics: FailureDiagnostics


class RegradeReport(BaseModel):
    """Full offline re-grading report preserving original Track B results."""

    source_report: str
    suite_name: str
    methods: list[MethodRegradeResult] = Field(default_factory=list)
    ambiguous_cases: list[dict[str, Any]] = Field(default_factory=list)


def _explain_change(case: EvalCase, pred: str, orig: bool, rev: bool) -> str:
    if not orig and rev:
        if "," in case.expected_answer and "," not in pred:
            return "Thousands-separator numeric equivalence (e.g., 14,400 vs 14400)."
        if "-" in case.expected_answer and "-" not in pred:
            return "Unambiguous hyphenated singular vs. plural unit equivalence."
        if "(" in case.expected_answer or ")" in case.expected_answer:
            return "Parenthetical/punctuation-free technical expression equivalence."
        return "Multi-token technical equivalence within a single sentence/clause."
    return "Rejected by stricter safe_answer_grader (negation, partial match, or mismatch)."


def regrade_benchmark_report(
    report: BenchmarkReport,
    suite: EvalSuite,
    source_report: str = "",
) -> RegradeReport:
    """Re-grade an existing BenchmarkReport offline without running model inference."""
    case_by_id = {c.id: c for c in suite.cases}
    missed_by_method: dict[str, set[str]] = {
        rm.method: {str(mq["case_id"]) for mq in rm.missed_queries}
        for rm in report.retrieval_results
    }

    method_results: list[MethodRegradeResult] = []
    ambiguous_all: list[dict[str, Any]] = []

    for orig_m in report.qa_results:
        changed: list[ChangedDecision] = []
        diag = FailureDiagnostics()
        missed_ids = missed_by_method.get(orig_m.method, set())

        hits = 0
        tp_abs = 0
        fp_abs = 0
        fn_abs = 0
        hallucinations = 0
        valid_unans = 0
        error_count = 0
        cat_hits: dict[str, list[int]] = {}
        revised_records: list[dict[str, Any]] = []

        for rec in orig_m.case_records:
            cid = str(rec["case_id"])
            case = case_by_id.get(cid)
            pred = str(rec.get("prediction", ""))
            abstained = bool(rec.get("abstained", False))
            is_error = bool(rec.get("is_error", False))
            orig_correct = bool(rec.get("is_correct", False))

            if case is None:
                ambiguous_all.append(
                    {"method": orig_m.method, "case_id": cid, "reason": "Missing case in suite."}
                )
                diag.ambiguous_or_unverifiable.append(cid)
                continue

            # Flag truncated predictions (>= 300 chars) if not already matched
            if len(pred) >= 300 and not orig_correct:
                ambiguous_all.append(
                    {
                        "method": orig_m.method,
                        "case_id": cid,
                        "reason": "Prediction truncated at 300 chars in case_records.",
                    }
                )
                diag.ambiguous_or_unverifiable.append(cid)

            if is_error:
                error_count += 1
                rev_correct = False
                outcome = "model_error"
            elif case.expected_abstention:
                valid_unans += 1
                if abstained:
                    hits += 1
                    tp_abs += 1
                    rev_correct = True
                    outcome = "correct_abstention"
                else:
                    fn_abs += 1
                    hallucinations += 1
                    rev_correct = False
                    outcome = "incorrect_answer"
            else:
                if abstained:
                    fp_abs += 1
                    rev_correct = False
                    outcome = "incorrect_abstention"
                    diag.incorrect_abstentions.append(cid)
                    if cid in missed_ids:
                        diag.retrieval_misses.append(cid)
                else:
                    rev_correct = safe_answer_grader(case, pred, abstained)
                    if rev_correct:
                        hits += 1
                        outcome = "correct_answer"
                    else:
                        outcome = "incorrect_answer"
                        if cid in missed_ids:
                            diag.retrieval_misses.append(cid)
                        elif case.category == "distractor":
                            diag.hallucinations_under_distractor.append(cid)
                        else:
                            diag.wrong_entities_or_identifiers.append(cid)

            if orig_correct != rev_correct:
                if not orig_correct and rev_correct:
                    diag.formatting_only_mismatches.append(cid)
                changed.append(
                    ChangedDecision(
                        method=orig_m.method,
                        case_id=cid,
                        category=case.category,
                        question=case.question,
                        expected_answer=case.expected_answer,
                        prediction=pred,
                        original_correct=orig_correct,
                        revised_correct=rev_correct,
                        reason=_explain_change(case, pred, orig_correct, rev_correct),
                    )
                )

            cat_hits.setdefault(case.category, []).append(1 if rev_correct else 0)
            revised_records.append(
                {**rec, "is_correct": rev_correct, "outcome": outcome}
            )

        n_total = orig_m.n_total
        valid_count = n_total - error_count
        acc = round(hits / n_total, 4) if n_total else 0.0
        valid_acc = round(hits / valid_count, 4) if valid_count > 0 else 0.0
        ci_low, ci_high = wilson_ci(hits, n_total)
        abs_prec = (
            round(tp_abs / (tp_abs + fp_abs), 4)
            if (tp_abs + fp_abs)
            else (0.0 if (fn_abs > 0 or (orig_m.n_unanswerable > 0 and valid_unans == 0)) else 1.0)
        )
        abs_rec = (
            round(tp_abs / (tp_abs + fn_abs), 4)
            if (tp_abs + fn_abs)
            else (0.0 if (orig_m.n_unanswerable > 0 and valid_unans == 0) else 1.0)
        )
        hall_rate = round(hallucinations / valid_unans, 4) if valid_unans > 0 else 0.0
        cat_acc = {k: round(sum(v) / len(v), 4) for k, v in cat_hits.items() if v}

        revised_m = orig_m.model_copy(
            update={
                "accuracy": acc,
                "valid_accuracy": valid_acc,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
                "abstention_precision": abs_prec,
                "abstention_recall": abs_rec,
                "hallucination_rate": hall_rate,
                "category_accuracy": cat_acc,
                "case_records": revised_records,
            }
        )
        method_results.append(
            MethodRegradeResult(
                method=orig_m.method,
                original_metrics=orig_m,
                revised_metrics=revised_m,
                changed_decisions=changed,
                diagnostics=diag,
            )
        )

    return RegradeReport(
        source_report=source_report,
        suite_name=report.suite_name,
        methods=method_results,
        ambiguous_cases=ambiguous_all,
    )
