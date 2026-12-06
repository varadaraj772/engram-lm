"""Sequential MRE-01 evaluation: Base 1.5B vs Trained MRE-01 adapter + save/reload retention."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx

from engram.evals.framework import EvalSuite, safe_answer_grader, wilson_ci
from engram.local_llm import LocalChatClient, clear_local_model_cache
from engram.protocol.memory_client import LocalMemoryClient, format_mem_probe_prompt
from engram.resources import preflight_check

ROOT = Path(__file__).resolve().parent
EVAL_SUITE_PATH = ROOT / "eval_suite.json"
MANIFEST_PATH = ROOT / "manifest_mre01.json"
RESULTS_PATH = ROOT / "results_mre01.json"
ADAPTER_DIR = Path("artifacts/adapters/mre01")
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

RETENTION_IDS = [
    "mre01_dir_01",
    "mre01_dir_02",
    "mre01_dir_05",
    "mre01_par_01",
    "mre01_par_03",
    "mre01_par_07",
    "mre01_dis_02",
    "mre01_dis_06",
    "mre01_unk_01",
    "mre01_unk_06",
]


def is_abstention(text: str) -> bool:
    upper = text.strip().upper()
    return "NOT_IN_CORPUS" in upper


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def summarize_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    lo, hi = wilson_ci(correct, total)
    latencies = [r["latency_s"] for r in rows]

    categories = ("direct", "paraphrased", "entity_disambiguation", "unknown_facts")
    by_cat: dict[str, Any] = {}
    for cat in categories:
        cat_rows = [r for r in rows if r["mre01_category"] == cat]
        c_hits = sum(1 for r in cat_rows if r["correct"])
        c_lo, c_hi = wilson_ci(c_hits, len(cat_rows))
        by_cat[cat] = {
            "correct": c_hits,
            "total": len(cat_rows),
            "accuracy": c_hits / len(cat_rows) if cat_rows else 0.0,
            "wilson_ci_95": [round(c_lo, 4), round(c_hi, 4)],
            "abstained_count": sum(1 for r in cat_rows if r["abstained"]),
        }

    answerable = [r for r in rows if not r["expected_abstention"]]
    unknown = [r for r in rows if r["expected_abstention"]]
    unknown_hallucinations = sum(1 for r in unknown if not r["abstained"])

    conf_values = [r["confidence"] for r in rows if r.get("confidence") is not None]
    conf_correct = [r["confidence"] for r in rows if r.get("confidence") is not None and r["correct"]]
    conf_wrong = [r["confidence"] for r in rows if r.get("confidence") is not None and not r["correct"]]

    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "wilson_ci_95": [round(lo, 4), round(hi, 4)],
        "answerable_correct": sum(1 for r in answerable if r["correct"]),
        "answerable_total": len(answerable),
        "answerable_abstained": sum(1 for r in answerable if r["abstained"]),
        "unknown_correct_abstentions": sum(1 for r in unknown if r["abstained"]),
        "unknown_total": len(unknown),
        "unknown_hallucination_count": unknown_hallucinations,
        "unknown_hallucination_rate": unknown_hallucinations / len(unknown) if unknown else 0.0,
        "mean_latency_s": round(statistics.mean(latencies), 4) if latencies else 0.0,
        "p95_latency_s": round(p95(latencies), 4),
        "mean_confidence": round(statistics.mean(conf_values), 4) if conf_values else None,
        "mean_confidence_correct": round(statistics.mean(conf_correct), 4) if conf_correct else None,
        "mean_confidence_wrong": round(statistics.mean(conf_wrong), 4) if conf_wrong else None,
        "by_category": by_cat,
    }


def release_mlx() -> None:
    clear_local_model_cache()
    gc.collect()
    mx.clear_cache()


async def eval_base(suite: EvalSuite, mre01_categories: dict[str, str]) -> list[dict[str, Any]]:
    client = LocalChatClient(model=BASE_MODEL, backend="mlx", max_tokens=256)
    rows: list[dict[str, Any]] = []
    try:
        for case in suite.cases:
            prompt = format_mem_probe_prompt(case.question)
            t0 = time.perf_counter()
            resp = await client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
            )
            dt = time.perf_counter() - t0
            pred = (resp.choices[0].message.content or "").strip()
            abstained = is_abstention(pred)
            correct = safe_answer_grader(case, pred, abstained)
            rows.append({
                "id": case.id,
                "mre01_category": mre01_categories[case.id],
                "question": case.question,
                "expected_answer": case.expected_answer,
                "expected_abstention": case.expected_abstention,
                "prediction": pred,
                "abstained": abstained,
                "correct": correct,
                "confidence": None,
                "latency_s": round(dt, 4),
            })
    finally:
        del client
        release_mlx()
    return rows


async def eval_treatment(
    suite: EvalSuite,
    mre01_categories: dict[str, str],
    adapter_dir: Path = ADAPTER_DIR,
) -> list[dict[str, Any]]:
    client = LocalMemoryClient(adapter_dir, max_tokens=256)
    rows: list[dict[str, Any]] = []
    try:
        for case in suite.cases:
            t0 = time.perf_counter()
            probe = await client.query_with_confidence(case.question, temperature=0.0)
            dt = time.perf_counter() - t0
            pred = probe.answer.strip()
            abstained = is_abstention(pred)
            correct = safe_answer_grader(case, pred, abstained)
            rows.append({
                "id": case.id,
                "mre01_category": mre01_categories[case.id],
                "question": case.question,
                "expected_answer": case.expected_answer,
                "expected_abstention": case.expected_abstention,
                "prediction": pred,
                "abstained": abstained,
                "correct": correct,
                "confidence": round(float(probe.confidence), 4),
                "latency_s": round(dt, 4),
            })
    finally:
        del client
        release_mlx()
    return rows


async def eval_retention(
    suite: EvalSuite,
    mre01_categories: dict[str, str],
    treatment_rows: list[dict[str, Any]],
    adapter_dir: Path = ADAPTER_DIR,
) -> dict[str, Any]:
    treatment_by_id = {r["id"]: r for r in treatment_rows}
    subset = [c for c in suite.cases if c.id in set(RETENTION_IDS)]
    client = LocalMemoryClient(adapter_dir, max_tokens=256)
    checks: list[dict[str, Any]] = []
    try:
        for case in subset:
            t0 = time.perf_counter()
            probe = await client.query_with_confidence(case.question, temperature=0.0)
            dt = time.perf_counter() - t0
            pred = probe.answer.strip()
            abstained = is_abstention(pred)
            correct = safe_answer_grader(case, pred, abstained)
            orig = treatment_by_id[case.id]
            checks.append({
                "id": case.id,
                "mre01_category": mre01_categories[case.id],
                "orig_prediction": orig["prediction"],
                "reload_prediction": pred,
                "orig_correct": orig["correct"],
                "reload_correct": correct,
                "exact_prediction_match": orig["prediction"] == pred,
                "grade_match": orig["correct"] == correct,
                "latency_s": round(dt, 4),
            })
    finally:
        del client
        release_mlx()

    exact_matches = sum(1 for c in checks if c["exact_prediction_match"])
    grade_matches = sum(1 for c in checks if c["grade_match"])
    return {
        "total": len(checks),
        "exact_prediction_matches": exact_matches,
        "grade_matches": grade_matches,
        "retention_rate": grade_matches / len(checks) if checks else 0.0,
        "checks": checks,
    }


def evaluate_preregistered_outcome(
    base_summary: dict[str, Any],
    treat_summary: dict[str, Any],
    retention: dict[str, Any],
) -> dict[str, Any]:
    t_dir = treat_summary["by_category"]["direct"]["accuracy"]
    b_dir = base_summary["by_category"]["direct"]["accuracy"]
    t_par = treat_summary["by_category"]["paraphrased"]["accuracy"]
    b_par = base_summary["by_category"]["paraphrased"]["accuracy"]
    t_dis = treat_summary["by_category"]["entity_disambiguation"]["accuracy"]
    t_unk = treat_summary["by_category"]["unknown_facts"]["accuracy"]
    ret = retention["retention_rate"]

    pass_checks = {
        "direct_ge_80pct": t_dir >= 0.80,
        "direct_delta_ge_70pp": (t_dir - b_dir) >= 0.70,
        "paraphrased_ge_70pct": t_par >= 0.70,
        "entity_disambiguation_ge_70pct": t_dis >= 0.70,
        "unknown_abstention_ge_70pct": t_unk >= 0.70,
        "retention_100pct": ret == 1.0,
    }
    fail_triggers = {
        "direct_lt_50pct": t_dir < 0.50,
        "paraphrased_lt_50pct": t_par < 0.50,
        "direct_delta_le_20pp": (t_dir - b_dir) <= 0.20,
        "paraphrased_delta_le_20pp": (t_par - b_par) <= 0.20,
    }

    if all(pass_checks.values()):
        verdict = "PASS"
    elif any(fail_triggers.values()):
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "verdict": verdict,
        "pass_checks": pass_checks,
        "fail_triggers": fail_triggers,
        "deltas_pp": {
            "overall": round((treat_summary["accuracy"] - base_summary["accuracy"]) * 100, 1),
            "direct": round((t_dir - b_dir) * 100, 1),
            "paraphrased": round((t_par - b_par) * 100, 1),
            "entity_disambiguation": round(
                (t_dis - base_summary["by_category"]["entity_disambiguation"]["accuracy"]) * 100, 1
            ),
            "unknown_facts": round(
                (t_unk - base_summary["by_category"]["unknown_facts"]["accuracy"]) * 100, 1
            ),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sequential MRE-01 evaluation.")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=ADAPTER_DIR,
        help="Path to the trained MEM adapter directory (default: artifacts/adapters/mre01).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_PATH,
        help="Path to write the JSON evaluation report (default: experiments/mre01/results_mre01.json).",
    )
    return parser.parse_args(argv)


async def main(
    adapter_dir: Path = ADAPTER_DIR,
    output_path: Path = RESULTS_PATH,
) -> None:
    snap = preflight_check("mre01_eval", estimated_gb=3.5)
    print("PREFLIGHT_OK:", snap)

    suite = EvalSuite.model_validate_json(EVAL_SUITE_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mre01_categories: dict[str, str] = manifest["mre01_categories"]

    adapter_manifest = json.loads((adapter_dir / "manifest.json").read_text(encoding="utf-8"))

    print("1/3 Evaluating Base model:", BASE_MODEL)
    base_rows = await eval_base(suite, mre01_categories)
    base_summary = summarize_run(base_rows)
    print("Base accuracy:", base_summary["accuracy"], base_summary["by_category"])

    print("2/3 Evaluating Trained adapter:", adapter_dir)
    treat_rows = await eval_treatment(suite, mre01_categories, adapter_dir=adapter_dir)
    treat_summary = summarize_run(treat_rows)
    print("Treatment accuracy:", treat_summary["accuracy"], treat_summary["by_category"])

    print("3/3 Evaluating 10-question Save/Reload retention...")
    retention = await eval_retention(suite, mre01_categories, treat_rows, adapter_dir=adapter_dir)
    print("Retention:", retention["grade_matches"], "/", retention["total"])

    outcome = evaluate_preregistered_outcome(base_summary, treat_summary, retention)
    print("Verdict:", outcome["verdict"])

    report = {
        "experiment": "MRE-01",
        "base_model": BASE_MODEL,
        "adapter_dir": str(adapter_dir),
        "adapter_manifest": adapter_manifest,
        "preflight_snapshot": {
            "total_gb": snap.total_gb,
            "free_pct": snap.free_pct,
            "available_gb": snap.available_gb,
            "swap_used_mb": snap.swap_used_mb,
            "disk_free_gb": snap.disk_free_gb,
        },
        "base": {
            "summary": base_summary,
            "results": base_rows,
        },
        "treatment": {
            "summary": treat_summary,
            "results": treat_rows,
        },
        "retention_check": retention,
        "outcome": outcome,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", output_path)


if __name__ == "__main__":
    cli_args = parse_args()
    asyncio.run(main(adapter_dir=cli_args.adapter_dir, output_path=cli_args.output))
