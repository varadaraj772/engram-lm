"""Evaluate Zero-LoRA GroundedIterativeMemory vs 1-shot HybridRAG on Track C and Holdout."""

from __future__ import annotations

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

from engram.evals.framework import (
    BM25Retriever,
    EvalCase,
    EvalSuite,
    HybridRetriever,
    VectorRAGRetriever,
    _is_abstention,
    build_chunks_from_corpus,
    make_openai_rag_runner,
    safe_answer_grader,
    wilson_ci,
)
from engram.hybrid_memory import GroundedIterativeMemory
from engram.local_llm import LocalChatClient, clear_local_model_cache
from engram.resources import preflight_check

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = Path("examples/eval_corpus_v2")
TRACK_C_SUITE = Path("examples/eval_suite_v2.json")
HOLDOUT_SUITE = ROOT / "holdout_suite.json"
TRACK_C_SAVED = Path("artifacts/eval_v2_track_c.json")
RESULTS_PATH = ROOT / "results_hybrid_v2.json"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def _summarize(name: str, cases: list[EvalCase], records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    correct = sum(1 for r in records if r["is_correct"])
    lo, hi = wilson_ci(correct, total)
    unans = [r for r in records if r["expected_abstention"]]
    hall = sum(1 for r in unans if not r["abstained"])
    lats = [r["latency_ms"] for r in records]
    cats: dict[str, dict[str, Any]] = {}
    for cat in sorted({c.category for c in cases}):
        cr = [r for r in records if r["category"] == cat]
        ch = sum(1 for r in cr if r["is_correct"])
        cats[cat] = {"correct": ch, "total": len(cr), "accuracy": round(ch / len(cr), 4)}
    return {
        "method": name,
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "wilson_ci_95": [round(lo, 4), round(hi, 4)],
        "hallucination_count": hall,
        "hallucination_rate": round(hall / len(unans), 4) if unans else 0.0,
        "mean_latency_ms": round(statistics.mean(lats), 2) if lats else 0.0,
        "p95_latency_ms": round(_p95(lats), 2),
        "by_category": cats,
    }


async def run_oneshot_hybrid(
    suite: EvalSuite,
    client: LocalChatClient,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    chunks = build_chunks_from_corpus(CORPUS_DIR)
    retriever = HybridRetriever(BM25Retriever(chunks), VectorRAGRetriever(chunks))
    runner = make_openai_rag_runner(
        client=client,
        model=MODEL_ID,
        temperature=0.0,
        max_tokens=256,
    )
    records: list[dict[str, Any]] = []
    for case in suite.cases:
        t0 = time.perf_counter()
        hits = retriever.retrieve(case.question, top_k=5)
        ctx_chunks = [chunks[idx] for idx, _ in hits]
        pred = await runner(case.question, ctx_chunks)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        abstained = _is_abstention(pred)
        ok = safe_answer_grader(case, pred, abstained)
        records.append({
            "case_id": case.id,
            "category": case.category,
            "expected_answer": case.expected_answer,
            "expected_abstention": case.expected_abstention,
            "prediction": pred,
            "abstained": abstained,
            "is_correct": ok,
            "latency_ms": round(lat_ms, 2),
        })
    return _summarize("HybridRAG (1-shot)", suite.cases, records), records


async def run_iterative(
    suite: EvalSuite,
    client: LocalChatClient,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    mem = GroundedIterativeMemory(
        corpus_dir=CORPUS_DIR,
        client=client,
        model=MODEL_ID,
        top_k=5,
        max_hops=2,
        temperature=0.0,
        max_tokens=256,
    )
    records: list[dict[str, Any]] = []
    for case in suite.cases:
        res = await mem.query(case.question)
        ok = safe_answer_grader(case, res.answer, res.abstained)
        records.append({
            "case_id": case.id,
            "category": case.category,
            "expected_answer": case.expected_answer,
            "expected_abstention": case.expected_abstention,
            "prediction": res.answer,
            "abstained": res.abstained,
            "is_correct": ok,
            "hops_used": res.hops_used,
            "follow_up_query": res.follow_up_query,
            "citations": res.citations,
            "citation_verified": res.citation_verified,
            "latency_ms": res.latency_ms,
        })
    return _summarize("GroundedIterativeMemory", suite.cases, records), records


async def main() -> None:
    snap = preflight_check("hybrid_v2_eval", estimated_gb=4.0)
    print("PREFLIGHT_OK:", snap)

    track_c = EvalSuite.model_validate_json(TRACK_C_SUITE.read_text(encoding="utf-8"))
    holdout = EvalSuite.model_validate_json(HOLDOUT_SUITE.read_text(encoding="utf-8"))
    saved_tc = json.loads(TRACK_C_SAVED.read_text(encoding="utf-8"))
    saved_hybrid = next(q for q in saved_tc["qa_results"] if q["method"] == "HybridRAG")

    client = LocalChatClient(model=MODEL_ID, backend="mlx", max_tokens=256)
    try:
        print("1/3 Running GroundedIterativeMemory on Track C (30 Qs)...")
        tc_iter_sum, tc_iter_rec = await run_iterative(track_c, client)
        print("Track C Iterative:", tc_iter_sum)

        print("2/3 Running 1-shot HybridRAG on Holdout (20 Qs)...")
        ho_base_sum, ho_base_rec = await run_oneshot_hybrid(holdout, client)
        print("Holdout 1-shot HybridRAG:", ho_base_sum)

        print("3/3 Running GroundedIterativeMemory on Holdout (20 Qs)...")
        ho_iter_sum, ho_iter_rec = await run_iterative(holdout, client)
        print("Holdout Iterative:", ho_iter_sum)
    finally:
        del client
        clear_local_model_cache()
        gc.collect()
        mx.clear_cache()

    report = {
        "model": MODEL_ID,
        "preflight_snapshot": {
            "total_gb": snap.total_gb,
            "free_pct": snap.free_pct,
            "available_gb": snap.available_gb,
            "swap_used_mb": snap.swap_used_mb,
            "disk_free_gb": snap.disk_free_gb,
        },
        "track_c": {
            "saved_hybrid_rag_baseline": {
                k: v for k, v in saved_hybrid.items() if k != "case_records"
            },
            "grounded_iterative": tc_iter_sum,
            "grounded_iterative_records": tc_iter_rec,
        },
        "holdout": {
            "oneshot_hybrid_rag": ho_base_sum,
            "grounded_iterative": ho_iter_sum,
            "oneshot_records": ho_base_rec,
            "grounded_iterative_records": ho_iter_rec,
        },
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    asyncio.run(main())
