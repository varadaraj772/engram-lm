"""Controlled 4-way offline ablation on Track C for one-shot HybridRAG."""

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
    DEFAULT_RAG_SYSTEM_PROMPT,
    BM25Retriever,
    EvalSuite,
    HybridRetriever,
    VectorRAGRetriever,
    _is_abstention,
    build_chunks_from_corpus,
    grade_case_facts,
    make_openai_rag_runner,
    wilson_ci,
)
from engram.local_llm import LocalChatClient, clear_local_model_cache
from engram.resources import preflight_check

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = Path("examples/eval_corpus_v2")
SUITE_PATH = Path("examples/eval_suite_v2.json")
RESULTS_PATH = ROOT / "results_ablation.json"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

SCOPE_PROTECTED_PROMPT = (
    "You are a precise question-answering assistant. Answer the question using ONLY the "
    "provided context snippets. Pay strict attention to entity names, versions, and scope: "
    "never attribute attributes of a legacy, retired, or distinct system (such as Polaris v2) "
    "to the target system (such as Borealis v4.2). If the context does not contain enough "
    "information to answer the question, respond with exactly 'NOT_IN_CORPUS'."
)


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


async def run_config(
    name: str,
    suite: EvalSuite,
    client: LocalChatClient,
    chunk_size_chars: int,
    overlap_chars: int,
    top_k: int,
    system_prompt: str,
) -> dict[str, Any]:
    chunks = build_chunks_from_corpus(
        CORPUS_DIR,
        chunk_size_chars=chunk_size_chars,
        overlap_chars=overlap_chars,
    )
    retriever = HybridRetriever(BM25Retriever(chunks), VectorRAGRetriever(chunks))
    runner = make_openai_rag_runner(
        client=client,
        model=MODEL_ID,
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=256,
        max_context_chars=12000,
    )

    records: list[dict[str, Any]] = []
    facts_matched_total = 0
    facts_total = 0
    for case in suite.cases:
        t0 = time.perf_counter()
        hits = retriever.retrieve(case.question, top_k=top_k)
        ctx_chunks = [chunks[idx] for idx, _ in hits]
        pred = await runner(case.question, ctx_chunks)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        abstained = _is_abstention(pred)
        all_ok, matched, total_f = grade_case_facts(case, pred, abstained)
        facts_matched_total += matched
        facts_total += total_f

        records.append({
            "case_id": case.id,
            "category": case.category,
            "expected_answer": case.expected_answer,
            "expected_abstention": case.expected_abstention,
            "prediction": pred,
            "abstained": abstained,
            "is_correct": all_ok,
            "facts_matched": matched,
            "facts_total": total_f,
            "latency_ms": round(lat_ms, 2),
            "retrieved": [
                {
                    "rank": r,
                    "doc_id": chunks[idx].doc_id,
                    "title": chunks[idx].title,
                    "score": round(score, 4),
                    "chars": len(chunks[idx].text),
                }
                for r, (idx, score) in enumerate(hits, 1)
            ],
        })

    n_cases = len(suite.cases)
    q_hits = sum(1 for r in records if r["is_correct"])
    lo, hi = wilson_ci(q_hits, n_cases)
    unans = [r for r in records if r["expected_abstention"]]
    hall = sum(1 for r in unans if not r["abstained"])
    lats = [r["latency_ms"] for r in records]
    cats: dict[str, dict[str, Any]] = {}
    for cat in sorted({c.category for c in suite.cases}):
        cr = [r for r in records if r["category"] == cat]
        ch = sum(1 for r in cr if r["is_correct"])
        cats[cat] = {"correct": ch, "total": len(cr), "accuracy": round(ch / len(cr), 4)}

    return {
        "name": name,
        "config": {
            "chunk_size_chars": chunk_size_chars,
            "overlap_chars": overlap_chars,
            "total_chunks": len(chunks),
            "top_k": top_k,
            "max_context_chars": 12000,
            "prompt": "scope_protected" if system_prompt == SCOPE_PROTECTED_PROMPT else "default",
        },
        "summary": {
            "question_correct": q_hits,
            "question_total": n_cases,
            "question_completeness": round(q_hits / n_cases, 4),
            "wilson_ci_95": [round(lo, 4), round(hi, 4)],
            "facts_matched": facts_matched_total,
            "facts_total": facts_total,
            "fact_accuracy": round(facts_matched_total / facts_total, 4),
            "hallucination_count": hall,
            "hallucination_rate": round(hall / len(unans), 4) if unans else 0.0,
            "mean_latency_ms": round(statistics.mean(lats), 2),
            "p95_latency_ms": round(_p95(lats), 2),
            "by_category": cats,
        },
        "records": records,
    }


async def investigate_m5(suite: EvalSuite, client: LocalChatClient) -> dict[str, Any]:
    """Separate diagnostic on m5 after all 4 ablations (not mixed into ablation runs)."""
    m5 = next(c for c in suite.cases if c.id == "m5")
    chunks = build_chunks_from_corpus(CORPUS_DIR, chunk_size_chars=1000, overlap_chars=100)
    retriever = HybridRetriever(BM25Retriever(chunks), VectorRAGRetriever(chunks))
    hits = retriever.retrieve(m5.question, top_k=8)
    ctx_chunks = [chunks[idx] for idx, _ in hits]

    linking_prompt = (
        SCOPE_PROTECTED_PROMPT
        + " For multi-hop questions, explicitly connect entity aliases (such as an SRE lead's "
        "assigned cluster name) across snippets before answering."
    )
    runner = make_openai_rag_runner(
        client=client,
        model=MODEL_ID,
        system_prompt=linking_prompt,
        temperature=0.0,
        max_tokens=256,
        max_context_chars=12000,
    )
    t0 = time.perf_counter()
    pred = await runner(m5.question, ctx_chunks)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    abstained = _is_abstention(pred)
    ok, _, _ = grade_case_facts(m5, pred, abstained)
    return {
        "case_id": "m5",
        "question": m5.question,
        "expected_answer": m5.expected_answer,
        "linking_prompt_prediction": pred,
        "is_correct": ok,
        "latency_ms": round(lat_ms, 2),
        "retrieved": [
            {"rank": r, "doc_id": chunks[idx].doc_id, "title": chunks[idx].title, "score": round(score, 4)}
            for r, (idx, score) in enumerate(hits, 1)
        ],
    }


async def main() -> None:
    snap = preflight_check("track_c_ablation", estimated_gb=4.0)
    print("PREFLIGHT_OK:", snap)

    suite = EvalSuite.model_validate_json(SUITE_PATH.read_text(encoding="utf-8"))
    client = LocalChatClient(model=MODEL_ID, backend="mlx", max_tokens=256)
    runs: list[dict[str, Any]] = []
    try:
        configs = [
            ("1_baseline", 3200, 320, 5, DEFAULT_RAG_SYSTEM_PROMPT),
            ("2_prompt_only", 3200, 320, 5, SCOPE_PROTECTED_PROMPT),
            ("3_chunking_only", 1000, 100, 8, DEFAULT_RAG_SYSTEM_PROMPT),
            ("4_combined", 1000, 100, 8, SCOPE_PROTECTED_PROMPT),
        ]
        for idx, (name, csize, overlap, top_k, prompt) in enumerate(configs, 1):
            print(f"{idx}/4 Running {name}...")
            res = await run_config(name, suite, client, csize, overlap, top_k, prompt)
            print(f"  {name}:", res["summary"])
            runs.append(res)

        print("Running separate m5 diagnostic...")
        m5_diag = await investigate_m5(suite, client)
        print("  m5_diag:", m5_diag["is_correct"], repr(m5_diag["linking_prompt_prediction"]))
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
        "ablations": runs,
        "m5_separate_diagnostic": m5_diag,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    asyncio.run(main())
