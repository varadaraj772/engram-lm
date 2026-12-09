"""CRB-04 Stage A: Retrospective comparison on frozen CRB-01 and CRB-02 (fixed params)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from engram.evals.framework import HybridRetriever, build_chunks_from_corpus
from experiments.crb01.run_crb01 import (
    DualBM25Retriever,
    DualVectorRetriever,
    _CrbSuite,
    evaluate_variant,
)
from experiments.crb01.run_symbol_ast_and_calibration import (
    SymbolASTIndex,
    SymbolTargetedASTWrapper,
)
from experiments.crb02.run_crb02 import (
    Crb2SymbolASTIndex,
    Crb2SymbolASTWrapper,
    _Crb2Suite,
)
from experiments.crb02.run_crb02 import (
    evaluate_retrieval as evaluate_crb2,
)
from experiments.crb03.run_crb03 import OnnxDenseRetriever

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results_stage_a.json"


class ThreeWayRRFRetriever:
    """Fixed-weight 3-way RRF preserving Dual-BM25, Dual-Vec, and BGE."""

    def __init__(
        self,
        dual_bm25: DualBM25Retriever,
        dual_vec: DualVectorRetriever,
        dense: OnnxDenseRetriever,
        rrf_k: int = 60,
        w_bm25: float = 1.0,
        w_vec: float = 1.0,
        w_dense: float = 0.5,
    ) -> None:
        self.dual_bm25 = dual_bm25
        self.dual_vec = dual_vec
        self.dense = dense
        self.rrf_k = rrf_k
        self.w_bm25 = w_bm25
        self.w_vec = w_vec
        self.w_dense = w_dense

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        cand_k = max(top_k * 4, 32)
        scores: dict[int, float] = {}
        for rk, (idx, sc) in enumerate(self.dual_bm25.retrieve(query, top_k=cand_k), 1):
            if sc > 0.0:
                scores[idx] = scores.get(idx, 0.0) + self.w_bm25 / (self.rrf_k + rk)
        for rk, (idx, sc) in enumerate(self.dual_vec.retrieve(query, top_k=cand_k), 1):
            if sc > 0.0:
                scores[idx] = scores.get(idx, 0.0) + self.w_vec / (self.rrf_k + rk)
        for rk, (idx, _) in enumerate(self.dense.retrieve(query, top_k=cand_k), 1):
            scores[idx] = scores.get(idx, 0.0) + self.w_dense / (self.rrf_k + rk)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


class SemanticFallbackWrapper:
    """Invoke BGE only when Dual-BM25 top-1 score is below fixed threshold."""

    def __init__(
        self,
        dual_ast: Any,
        dual_bm25: DualBM25Retriever,
        dense: OnnxDenseRetriever,
        bm25_thresh: float = 22.0,
        max_fallback_inject: int = 3,
    ) -> None:
        self.dual_ast = dual_ast
        self.dual_bm25 = dual_bm25
        self.dense = dense
        self.bm25_thresh = bm25_thresh
        self.max_fallback_inject = max_fallback_inject
        self.fallback_triggers = 0

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        base_hits: list[tuple[int, float]] = self.dual_ast.retrieve(query, top_k=top_k)
        b_top = self.dual_bm25.retrieve(query, top_k=1)
        top_score = b_top[0][1] if b_top else 0.0
        if top_score >= self.bm25_thresh:
            return base_hits

        self.fallback_triggers += 1
        d_hits = self.dense.retrieve(query, top_k=top_k)
        seen = {idx for idx, _ in base_hits[: max(0, top_k - self.max_fallback_inject)]}
        inject: list[tuple[int, float]] = []
        for idx, sc in d_hits:
            if idx not in seen:
                inject.append((idx, sc))
                seen.add(idx)
            if len(inject) >= self.max_fallback_inject:
                break
        keep = base_hits[: max(0, top_k - len(inject))]
        return keep + inject


def _diff_queries(base_res: dict[str, Any], other_res: dict[str, Any], pos_ids: list[str]) -> dict[str, list[str]]:
    base_fails = {f["id"] for f in base_res["failures"]}
    other_fails = {f["id"] for f in other_res["failures"]}
    return {
        "gains": sorted(base_fails - other_fails),
        "regressions": sorted(other_fails - base_fails),
    }


def run_crb01() -> dict[str, Any]:
    crb1_dir = Path("experiments/crb01")
    manifest = json.loads((crb1_dir / "corpus_manifest.json").read_text())
    suite = _CrbSuite.model_validate_json((crb1_dir / "queries.json").read_text())
    chunks = build_chunks_from_corpus(crb1_dir / "corpus", chunk_size_chars=1000, overlap_chars=100)

    dual_b = DualBM25Retriever(chunks, raw_weight=1)
    dual_v = DualVectorRetriever(chunks, raw_weight=1)
    dual_h = HybridRetriever(dual_b, dual_v)  # type: ignore[arg-type]
    ast_idx = SymbolASTIndex(manifest["files"], chunks)
    # Note: SymbolASTIndex reads from experiments/crb01/corpus via its own CORPUS_DIR
    dual_ast = SymbolTargetedASTWrapper(chunks, dual_h, ast_idx, max_inject=2)

    dense = OnnxDenseRetriever(chunks, batch_size=32, max_len=256)
    three_way = SymbolTargetedASTWrapper(
        chunks, ThreeWayRRFRetriever(dual_b, dual_v, dense), ast_idx, max_inject=2
    )
    fallback = SemanticFallbackWrapper(dual_ast, dual_b, dense, bm25_thresh=22.0, max_fallback_inject=3)

    r_base = evaluate_variant("dual_ast", dual_ast, chunks, suite.cases, top_k=8)
    r_3way = evaluate_variant("three_way_rrf_ast", three_way, chunks, suite.cases, top_k=8)
    r_fb = evaluate_variant("semantic_fallback_ast", fallback, chunks, suite.cases, top_k=8)
    r_fb["fallback_triggers"] = fallback.fallback_triggers

    pos_ids = [c.id for c in suite.cases if not c.expected_abstention]
    return {
        "variants": [r_base, r_3way, r_fb],
        "diff_3way_vs_base": _diff_queries(r_base, r_3way, pos_ids),
        "diff_fallback_vs_base": _diff_queries(r_base, r_fb, pos_ids),
    }


def run_crb02() -> dict[str, Any]:
    crb2_dir = Path("experiments/crb02")
    manifest = json.loads((crb2_dir / "corpus_manifest.json").read_text())
    suite = _Crb2Suite.model_validate_json((crb2_dir / "queries.json").read_text())
    chunks = build_chunks_from_corpus(crb2_dir / "corpus", chunk_size_chars=1000, overlap_chars=100)

    dual_b = DualBM25Retriever(chunks, raw_weight=1)
    dual_v = DualVectorRetriever(chunks, raw_weight=1)
    dual_h = HybridRetriever(dual_b, dual_v)  # type: ignore[arg-type]
    ast_idx = Crb2SymbolASTIndex(manifest["files"], chunks)
    dual_ast = Crb2SymbolASTWrapper(chunks, dual_h, ast_idx, max_inject=2)

    dense = OnnxDenseRetriever(chunks, batch_size=32, max_len=256)
    three_way = Crb2SymbolASTWrapper(
        chunks, ThreeWayRRFRetriever(dual_b, dual_v, dense), ast_idx, max_inject=2
    )
    fallback = SemanticFallbackWrapper(dual_ast, dual_b, dense, bm25_thresh=22.0, max_fallback_inject=3)

    r_base = evaluate_crb2("dual_ast", dual_ast, chunks, suite.cases, top_k=8)
    r_3way = evaluate_crb2("three_way_rrf_ast", three_way, chunks, suite.cases, top_k=8)
    r_fb = evaluate_crb2("semantic_fallback_ast", fallback, chunks, suite.cases, top_k=8)
    r_fb["fallback_triggers"] = fallback.fallback_triggers

    pos_ids = [c.id for c in suite.cases if not c.expected_abstention]
    return {
        "variants": [r_base, r_3way, r_fb],
        "diff_3way_vs_base": _diff_queries(r_base, r_3way, pos_ids),
        "diff_fallback_vs_base": _diff_queries(r_base, r_fb, pos_ids),
    }


def main() -> None:
    t0 = time.perf_counter()
    c1 = run_crb01()
    print("=== CRB-01 Retrospective ===")
    for v in c1["variants"]:
        print(f"  {v['name']:22s} | R@5={v['recall_at_5']:.3f} R@8={v['recall_at_8']:.3f} MRR={v['mrr']:.3f} nDCG@8={v['ndcg_at_8']:.3f}")
    print("  3way diff:", c1["diff_3way_vs_base"])
    print("  fallback diff:", c1["diff_fallback_vs_base"])

    c2 = run_crb02()
    print("=== CRB-02 Retrospective ===")
    for v in c2["variants"]:
        print(f"  {v['name']:22s} | R@5={v['recall_at_5']:.3f} R@8={v['recall_at_8']:.3f} MRR={v['mrr']:.3f} nDCG@8={v['ndcg_at_8']:.3f}")
    print("  3way diff:", c2["diff_3way_vs_base"])
    print("  fallback diff:", c2["diff_fallback_vs_base"])

    RESULTS_PATH.write_text(json.dumps({"crb01": c1, "crb02": c2, "wall_s": round(time.perf_counter() - t0, 2)}, indent=2) + "\n")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    main()
