"""Controlled retrieval experiment for x3 + Polaris/Borealis counterexamples."""

from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx

from engram.evals.framework import (
    BM25Retriever,
    EvalCase,
    EvalSuite,
    HybridRetriever,
    IndexedChunk,
    VectorRAGRetriever,
    _is_abstention,
    build_chunks_from_corpus,
    grade_case_facts,
    make_openai_rag_runner,
    tokenize_words,
    wilson_ci,
)
from engram.local_llm import LocalChatClient, clear_local_model_cache
from engram.resources import preflight_check

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = Path("examples/eval_corpus_v2")
TRACK_C_PATH = Path("examples/eval_suite_v2.json")
COUNTER_PATH = ROOT / "counterexamples.json"
RESULTS_PATH = ROOT / "results_x3_retrieval.json"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

SCOPE_PROTECTED_PROMPT = (
    "You are a precise question-answering assistant. Answer the question using ONLY the "
    "provided context snippets. Pay strict attention to entity names, versions, and scope: "
    "never attribute attributes of a legacy, retired, or distinct system (such as Polaris v2) "
    "to the target system (such as Borealis v4.2). If the context does not contain enough "
    "information to answer the question, respond with exactly 'NOT_IN_CORPUS'."
)

_CONTRAST_SPLIT_RE = re.compile(
    r"\(\s*(?:distinct\s+from|unlike|rather\s+than|instead\s+of|as\s+opposed\s+to)\b[^)]*\)"
    r"|\b(?:distinct\s+from|unlike|rather\s+than|instead\s+of|as\s+opposed\s+to)\b[^?.!]+",
    re.IGNORECASE,
)

_EXPANSIONS: dict[str, list[str]] = {
    "compression": ["compressed", "compress", "zstd", "lz4"],
    "codec": ["compression", "compressed", "zstd", "lz4"],
    "sstables": ["sstable", "blocks", "pebble"],
    "sstable": ["sstables", "blocks"],
    "storage": ["store", "stores", "stored", "tablet", "disk"],
    "encryption": ["encrypted", "encrypt"],
    "replication": ["replicate", "replicated", "replicas"],
    "heartbeat": ["heartbeats"],
    "checksum": ["checksummed", "xxhash64"],
    "locality": ["regional", "pinning"],
}


def expand_query(query: str) -> str:
    """Deterministic morphological + domain synonym expansion without an LLM."""
    tokens = tokenize_words(query)
    extras: list[str] = []
    for tok in tokens:
        if tok in _EXPANSIONS:
            extras.extend(_EXPANSIONS[tok])
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            extras.append(tok[:-1])
    if not extras:
        return query
    return f"{query} {' '.join(dict.fromkeys(extras))}"


def split_primary_and_contrastive(query: str) -> tuple[str, str]:
    """Separate primary target query from contrastive/negated distractor clauses."""
    contrast_parts = [m.group(0) for m in _CONTRAST_SPLIT_RE.finditer(query)]
    primary = _CONTRAST_SPLIT_RE.sub(" ", query)
    primary = re.sub(r"\s+", " ", primary).strip()
    return primary or query, " ".join(contrast_parts)


class ExperimentalRetriever:
    """Wrapper over HybridRetriever supporting query expansion and entity-aware ranking."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        use_expansion: bool = False,
        use_entity_scope: bool = False,
    ) -> None:
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)
        self.vec = VectorRAGRetriever(chunks)
        self.hyb = HybridRetriever(self.bm25, self.vec)
        self.use_expansion = use_expansion
        self.use_entity_scope = use_entity_scope

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        if not self.use_entity_scope:
            q = expand_query(query) if self.use_expansion else query
            return cast(list[tuple[int, float]], self.hyb.retrieve(q, top_k=top_k))

        primary_q, contrast_q = split_primary_and_contrastive(query)
        q_main = expand_query(primary_q) if self.use_expansion else primary_q

        # Score all chunks on the primary (non-contrastive) query
        base_hits = self.hyb.retrieve(q_main, top_k=len(self.chunks))
        primary_tokens = set(tokenize_words(primary_q))
        contrast_tokens = set(tokenize_words(contrast_q)) - primary_tokens

        # Identify explicit target entity in primary query vs contrasted entity
        target_polaris = "polaris" in primary_tokens
        target_borealis = "borealis" in primary_tokens

        reranked: list[tuple[int, float]] = []
        for idx, score in base_hits:
            ch_low = self.chunks[idx].text.lower()
            adj = score
            if target_borealis and "polaris" in ch_low and "borealis v4.2" not in ch_low[:160]:
                adj *= 0.65
            elif target_polaris and "polaris v2" in ch_low[:160]:
                adj *= 1.25
            if contrast_tokens:
                # Mild penalty only if chunk matches contrasted terms more than primary terms
                c_hits = sum(1 for t in contrast_tokens if t in ch_low)
                p_hits = sum(1 for t in primary_tokens if t in ch_low)
                if c_hits > 0 and p_hits <= 1:
                    adj *= 0.75
            reranked.append((idx, adj))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k]


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def _retrieval_recall(
    cases: list[EvalCase],
    chunks: list[IndexedChunk],
    retriever: ExperimentalRetriever,
    top_k: int,
) -> dict[str, Any]:
    answerable = [c for c in cases if not c.expected_abstention and c.relevant_doc_ids]
    hits_at_k = 0
    ranks: dict[str, int | None] = {}
    for c in answerable:
        res = retriever.retrieve(c.question, top_k=top_k)
        doc_ranks: list[int] = []
        for r, (idx, _) in enumerate(res, 1):
            if chunks[idx].doc_id in set(c.relevant_doc_ids):
                doc_ranks.append(r)
        best_r = min(doc_ranks) if doc_ranks else None
        ranks[c.id] = best_r
        if best_r is not None:
            hits_at_k += 1
    return {
        "recall_at_k": round(hits_at_k / len(answerable), 4) if answerable else 0.0,
        "hits": hits_at_k,
        "total": len(answerable),
        "ranks": ranks,
    }


async def eval_variant(
    name: str,
    chunks: list[IndexedChunk],
    retriever: ExperimentalRetriever,
    suite: EvalSuite,
    client: LocalChatClient,
    top_k: int = 8,
) -> dict[str, Any]:
    runner = make_openai_rag_runner(
        client=client,
        model=MODEL_ID,
        system_prompt=SCOPE_PROTECTED_PROMPT,
        temperature=0.0,
        max_tokens=256,
        max_context_chars=12000,
    )
    ret_metrics = _retrieval_recall(suite.cases, chunks, retriever, top_k=top_k)

    records: list[dict[str, Any]] = []
    for case in suite.cases:
        t0 = time.perf_counter()
        hits = retriever.retrieve(case.question, top_k=top_k)
        ctx_chunks = [chunks[idx] for idx, _ in hits]
        pred = await runner(case.question, ctx_chunks)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        abstained = _is_abstention(pred)
        ok, _, _ = grade_case_facts(case, pred, abstained)
        records.append({
            "case_id": case.id,
            "category": case.category,
            "expected_answer": case.expected_answer,
            "prediction": pred,
            "abstained": abstained,
            "is_correct": ok,
            "latency_ms": round(lat_ms, 2),
            "top3": [
                {"rank": r, "doc_id": chunks[idx].doc_id, "title": chunks[idx].title, "score": round(sc, 4)}
                for r, (idx, sc) in enumerate(hits[:3], 1)
            ],
        })

    correct = sum(1 for r in records if r["is_correct"])
    total = len(records)
    lo, hi = wilson_ci(correct, total)
    lats = [r["latency_ms"] for r in records]
    return {
        "name": name,
        "retrieval": ret_metrics,
        "summary": {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / total, 4),
            "wilson_ci_95": [round(lo, 4), round(hi, 4)],
            "mean_latency_ms": round(statistics.mean(lats), 2),
            "p95_latency_ms": round(_p95(lats), 2),
        },
        "records": records,
    }


async def main() -> None:
    snap = preflight_check("x3_retrieval_exp", estimated_gb=4.0)
    print("PREFLIGHT_OK:", snap)

    chunks = build_chunks_from_corpus(CORPUS_DIR, chunk_size_chars=1000, overlap_chars=100)
    track_c = EvalSuite.model_validate_json(TRACK_C_PATH.read_text(encoding="utf-8"))
    counter = EvalSuite.model_validate_json(COUNTER_PATH.read_text(encoding="utf-8"))

    variants = [
        ("baseline_hybrid", False, False),
        ("query_expansion", True, False),
        ("entity_scope_ranking", False, True),
        ("combined_exp_scope", True, True),
    ]

    client = LocalChatClient(model=MODEL_ID, backend="mlx", max_tokens=256)
    results: dict[str, Any] = {"track_c": [], "counterexamples": []}
    try:
        for vname, exp, scope in variants:
            ret = ExperimentalRetriever(chunks, use_expansion=exp, use_entity_scope=scope)
            print(f"Running {vname} on Track C (30 Qs)...")
            tc_res = await eval_variant(vname, chunks, ret, track_c, client, top_k=8)
            print(f"  Track C {vname}: acc={tc_res['summary']['accuracy']} ({tc_res['summary']['correct']}/30), recall@8={tc_res['retrieval']['recall_at_k']}, x3_rank={tc_res['retrieval']['ranks'].get('x3')}")
            results["track_c"].append(tc_res)

            print(f"Running {vname} on Counterexamples (6 Qs)...")
            ce_res = await eval_variant(vname, chunks, ret, counter, client, top_k=8)
            print(f"  Counter {vname}: acc={ce_res['summary']['accuracy']} ({ce_res['summary']['correct']}/6), ranks={ce_res['retrieval']['ranks']}")
            results["counterexamples"].append(ce_res)
    finally:
        del client
        clear_local_model_cache()
        gc.collect()
        mx.clear_cache()

    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    asyncio.run(main())
