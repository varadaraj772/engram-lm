"""CRB-01 Follow-up: Symbol-targeted AST resolution & no-gold score calibration."""

from __future__ import annotations

import ast
import json
import re
import resource
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from engram.evals.framework import (
    HybridRetriever,
    IndexedChunk,
    build_chunks_from_corpus,
)

# Reuse dual-emission tokenizer & retrievers from run_crb01 without modifying CRB-01 results
from experiments.crb01.run_crb01 import (
    DualBM25Retriever,
    DualVectorRetriever,
    _CrbSuite,
    evaluate_variant,
)

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = ROOT / "corpus_manifest.json"
QUERIES_PATH = ROOT / "queries.json"
RESULTS_PATH = ROOT / "results_symbol_ast_calibration.json"

_IDENT_RE = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]*|[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*|[A-Z]{2,}[A-Z0-9_]*)\b")


class SymbolASTIndex:
    """Static AST symbol definition & import-resolution index (zero code execution)."""

    def __init__(self, manifest_files: list[dict[str, Any]], chunks: list[IndexedChunk]) -> None:
        self.doc_chunks: dict[str, list[int]] = {}
        for i, ch in enumerate(chunks):
            self.doc_chunks.setdefault(ch.doc_id, []).append(i)

        module_to_doc: dict[str, str] = {}
        for f in manifest_files:
            rel = f["rel_path"]
            mod = rel[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            module_to_doc[mod] = f["doc_id"]

        # symbol_name -> set[doc_id] where symbol is defined (class/def/module-level assign)
        self.def_docs: dict[str, set[str]] = {}
        # (doc_id, symbol_name) -> list[chunk_idx] containing that definition
        self.def_chunks: dict[tuple[str, str], list[int]] = {}
        # (src_doc_id, symbol_name) -> target_doc_id via ImportFrom
        self.import_targets: dict[tuple[str, str], set[str]] = {}

        for f in manifest_files:
            rel = f["rel_path"]
            doc_id = f["doc_id"]
            pkg_parts = rel.split("/")[:-1]
            src_text = (CORPUS_DIR / rel).read_text(encoding="utf-8")
            tree = ast.parse(src_text)

            defined_here: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if len(node.name) >= 4:
                        defined_here.add(node.name)
                elif isinstance(node, ast.Module):
                    for stmt in node.body:
                        if isinstance(stmt, ast.Assign):
                            for t in stmt.targets:
                                if isinstance(t, ast.Name) and len(t.id) >= 4:
                                    defined_here.add(t.id)
                        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                            if len(stmt.target.id) >= 4:
                                defined_here.add(stmt.target.id)
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                        target_mod = ".".join(base_parts + ([node.module] if node.module else []))
                    else:
                        target_mod = node.module or ""
                    dst_doc = module_to_doc.get(target_mod)
                    if dst_doc and dst_doc != doc_id:
                        for alias in node.names:
                            sym = alias.asname or alias.name
                            if sym != "*":
                                self.import_targets.setdefault((doc_id, sym), set()).add(dst_doc)

            for sym in defined_here:
                self.def_docs.setdefault(sym, set()).add(doc_id)
                pat = re.compile(rf"\b(?:def|async\s+def|class)\s+{re.escape(sym)}\b|\b{re.escape(sym)}\s*(?::|=)")
                matched_c = [
                    cidx for cidx in self.doc_chunks.get(doc_id, []) if pat.search(chunks[cidx].text)
                ]
                self.def_chunks[(doc_id, sym)] = matched_c or self.doc_chunks.get(doc_id, [])[:1]


class SymbolTargetedASTWrapper:
    """Resolve explicit query symbols via static AST definitions & seed imports."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        base_retriever: Any,
        ast_index: SymbolASTIndex,
        max_inject: int = 2,
    ) -> None:
        self.chunks = chunks
        self.base = base_retriever
        self.ast_index = ast_index
        self.max_inject = max_inject

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        cand_k = max(top_k * 4, 32)
        cands: list[tuple[int, float]] = self.base.retrieve(query, top_k=cand_k)
        if not cands:
            return []

        selected = list(cands[:top_k])
        selected_idx = {idx for idx, _ in selected}
        cand_scores = dict(cands)

        # Extract candidate symbol identifiers from query
        syms = list(dict.fromkeys(_IDENT_RE.findall(query)))
        if not syms:
            return selected

        seed_docs = []
        for idx, _ in selected[:4]:
            d = self.chunks[idx].doc_id
            if d not in seed_docs:
                seed_docs.append(d)

        target_chunks: list[tuple[int, float]] = []
        for sym in syms:
            # Priority 1: symbol imported by one of the top seed documents
            resolved_docs: list[str] = []
            for sd in seed_docs:
                for dst in self.ast_index.import_targets.get((sd, sym), set()):
                    if dst not in resolved_docs:
                        resolved_docs.append(dst)
            # Priority 2: unique or global definition of sym in corpus
            if not resolved_docs:
                defs = sorted(self.ast_index.def_docs.get(sym, set()))
                if len(defs) <= 2:
                    resolved_docs.extend(defs)

            for d in resolved_docs:
                for cidx in self.ast_index.def_chunks.get((d, sym), [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        if not target_chunks:
            return selected

        inject = target_chunks[: self.max_inject]
        keep = selected[: max(0, top_k - len(inject))]
        return keep + inject


def compute_calibration_metrics(
    pos_scores: list[float],
    neg_scores: list[float],
) -> dict[str, Any]:
    """Compute ROC-AUC and best F1 threshold separating positive vs no_gold queries."""
    pairs = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    pairs.sort(key=lambda x: x[0], reverse=True)
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)

    # Exact AUROC via Mann-Whitney U
    wins = 0.0
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    auroc = wins / (n_pos * n_neg) if n_pos and n_neg else 0.0

    best_f1 = 0.0
    best_thresh = 0.0
    best_fpr = 1.0
    best_tpr = 0.0
    for thresh in sorted(set(pos_scores + neg_scores)):
        tp = sum(1 for s in pos_scores if s >= thresh)
        fp = sum(1 for s in neg_scores if s >= thresh)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / n_pos if n_pos else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            best_fpr = fp / n_neg if n_neg else 0.0
            best_tpr = rec

    return {
        "auroc": round(auroc, 4),
        "pos_mean": round(float(np.mean(pos_scores)), 4),
        "pos_min": round(float(min(pos_scores)), 4),
        "neg_mean": round(float(np.mean(neg_scores)), 4),
        "neg_max": round(float(max(neg_scores)), 4),
        "best_f1": round(best_f1, 4),
        "best_threshold": round(best_thresh, 4),
        "tpr_at_best_f1": round(best_tpr, 4),
        "fpr_at_best_f1": round(best_fpr, 4),
    }


def main() -> None:
    tracemalloc.start()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    suite = _CrbSuite.model_validate_json(QUERIES_PATH.read_text(encoding="utf-8"))
    chunks = build_chunks_from_corpus(CORPUS_DIR, chunk_size_chars=1000, overlap_chars=100)

    t0 = time.perf_counter()
    ast_idx = SymbolASTIndex(manifest["files"], chunks)
    ast_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dual_bm25 = DualBM25Retriever(chunks, raw_weight=1)
    dual_vec = DualVectorRetriever(chunks, raw_weight=1)
    dual_hyb = HybridRetriever(dual_bm25, dual_vec)  # type: ignore[arg-type]
    idx_ms = (time.perf_counter() - t1) * 1000.0

    sym_ast_ret = SymbolTargetedASTWrapper(chunks, dual_hyb, ast_idx, max_inject=2)

    base_res = evaluate_variant("hybrid_dual_unweighted", dual_hyb, chunks, suite.cases, top_k=8)
    base_res["index_ms"] = round(idx_ms, 2)
    ast_res = evaluate_variant("hybrid_dual_symbol_ast", sym_ast_ret, chunks, suite.cases, top_k=8)
    ast_res["index_ms"] = round(idx_ms + ast_ms, 2)

    print(
        f"hybrid_dual_unweighted | R@5={base_res['recall_at_5']:.3f} R@8={base_res['recall_at_8']:.3f} "
        f"MRR={base_res['mrr']:.3f} nDCG@8={base_res['ndcg_at_8']:.3f} | q={base_res['mean_query_ms']:.2f}ms"
    )
    print(
        f"hybrid_dual_symbol_ast | R@5={ast_res['recall_at_5']:.3f} R@8={ast_res['recall_at_8']:.3f} "
        f"MRR={ast_res['mrr']:.3f} nDCG@8={ast_res['ndcg_at_8']:.3f} | q={ast_res['mean_query_ms']:.2f}ms"
    )
    for cat in sorted(ast_res["by_category"]):
        print(f"  {cat:14s}: base={base_res['by_category'][cat]} | symbol_ast={ast_res['by_category'][cat]}")

    # Separate No-Gold Calibration Evaluation
    pos_cases = [c for c in suite.cases if not c.expected_abstention]
    neg_cases = [c for c in suite.cases if c.expected_abstention]

    def _collect_top1(fn: Any) -> tuple[list[float], list[float]]:
        return (
            [float(fn(c.question)) for c in pos_cases],
            [float(fn(c.question)) for c in neg_cases],
        )

    cal_hybrid_norm = compute_calibration_metrics(
        *_collect_top1(lambda q: (dual_hyb.retrieve(q, top_k=1) or [(0, 0.0)])[0][1])
    )
    cal_raw_bm25 = compute_calibration_metrics(
        *_collect_top1(lambda q: (dual_bm25.retrieve(q, top_k=1) or [(0, 0.0)])[0][1])
    )
    cal_raw_vec = compute_calibration_metrics(
        *_collect_top1(lambda q: (dual_vec.retrieve(q, top_k=1) or [(0, 0.0)])[0][1])
    )
    print("Calibration (Hybrid norm): AUROC=", cal_hybrid_norm["auroc"], cal_hybrid_norm)
    print("Calibration (Dual BM25):   AUROC=", cal_raw_bm25["auroc"], cal_raw_bm25)
    print("Calibration (Dual Vector): AUROC=", cal_raw_vec["auroc"], cal_raw_vec)

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ru = resource.getrusage(resource.RUSAGE_SELF)

    report = {
        "ast_index_ms": round(ast_ms, 2),
        "ast_symbols_indexed": len(ast_idx.def_docs),
        "ast_import_bindings": len(ast_idx.import_targets),
        "peak_tracemalloc_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "max_rss_mb": round(ru.ru_maxrss / (1024 * 1024), 2),
        "variants": [base_res, ast_res],
        "no_gold_calibration": {
            "hybrid_normalized": cal_hybrid_norm,
            "dual_bm25_raw": cal_raw_bm25,
            "dual_vector_raw": cal_raw_vec,
        },
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    main()
