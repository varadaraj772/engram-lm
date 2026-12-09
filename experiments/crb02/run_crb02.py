"""CRB-02: Independent 4-repo generalization + held-out no-gold calibration."""

from __future__ import annotations

import ast
import json
import math
import re
import resource
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from engram.evals.framework import (
    BM25Retriever,
    HybridRetriever,
    IndexedChunk,
    VectorRAGRetriever,
    build_chunks_from_corpus,
)
from experiments.crb01.run_crb01 import DualBM25Retriever, DualVectorRetriever

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = ROOT / "corpus_manifest.json"
QUERIES_PATH = ROOT / "queries.json"
RESULTS_PATH = ROOT / "results_crb02.json"

_IDENT_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]*|[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*|[A-Z]{2,}[A-Z0-9_]*)\b"
)
_DOTTED_METHOD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


class _Crb2Case(BaseModel):
    id: str
    pkg: str
    split: str
    category: str
    question: str
    expected_answer: str
    expected_abstention: bool = False
    relevant_doc_ids: list[str] = Field(default_factory=list)


class _Crb2Suite(BaseModel):
    name: str
    corpus_dir: str
    cases: list[_Crb2Case]


class Crb2SymbolASTIndex:
    """Static AST index handling aliases, re-exports, relative imports, and class methods."""

    def __init__(self, manifest_files: list[dict[str, Any]], chunks: list[IndexedChunk]) -> None:
        self.doc_chunks: dict[str, list[int]] = {}
        self.doc_pkg: dict[str, str] = {}
        for i, ch in enumerate(chunks):
            self.doc_chunks.setdefault(ch.doc_id, []).append(i)
        for f in manifest_files:
            self.doc_pkg[f["doc_id"]] = f["pkg"]

        module_to_doc: dict[str, str] = {}
        for f in manifest_files:
            rel = f["rel_path"]
            mod = rel[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            module_to_doc[mod] = f["doc_id"]

        self.def_docs: dict[str, set[str]] = {}
        self.def_chunks: dict[tuple[str, str], list[int]] = {}
        # (src_doc_id, local_name_or_alias) -> set[(dst_doc_id, orig_symbol_name)]
        self.import_targets: dict[tuple[str, str], set[tuple[str, str]]] = {}
        # (class_name, method_name) -> set[doc_id]
        self.method_docs: dict[tuple[str, str], set[str]] = {}

        for f in manifest_files:
            rel = f["rel_path"]
            doc_id = f["doc_id"]
            pkg_parts = rel.split("/")[:-1]
            src_text = (CORPUS_DIR / rel).read_text(encoding="utf-8")
            tree = ast.parse(src_text)

            defined_here: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    if len(node.name) >= 4:
                        defined_here.add(node.name)
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            self.method_docs.setdefault((node.name, item.name), set()).add(doc_id)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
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
                            if alias.name == "*":
                                continue
                            local_sym = alias.asname or alias.name
                            self.import_targets.setdefault((doc_id, local_sym), set()).add(
                                (dst_doc, alias.name)
                            )

            for sym in defined_here:
                self.def_docs.setdefault(sym, set()).add(doc_id)
                pat = re.compile(
                    rf"\b(?:def|async\s+def|class)\s+{re.escape(sym)}\b|\b{re.escape(sym)}\s*(?::|=)"
                )
                matched = [c for c in self.doc_chunks.get(doc_id, []) if pat.search(chunks[c].text)]
                self.def_chunks[(doc_id, sym)] = matched or self.doc_chunks.get(doc_id, [])[:1]


class Crb2SymbolASTWrapper:
    """Symbol-targeted AST resolution supporting aliases, re-exports, and Class.method."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        base_retriever: Any,
        ast_index: Crb2SymbolASTIndex,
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

        seed_docs: list[str] = []
        for idx, _ in selected[:4]:
            d = self.chunks[idx].doc_id
            if d not in seed_docs:
                seed_docs.append(d)

        target_chunks: list[tuple[int, float]] = []

        # 1. Check Class.method pairs explicitly mentioned in query (e.g. Server.serve, Table.add_row)
        for cls_name, meth_name in _DOTTED_METHOD_RE.findall(query):
            for d in sorted(self.ast_index.method_docs.get((cls_name, meth_name), set())):
                for cidx in self.ast_index.def_chunks.get((d, meth_name), [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        # 2. Resolve CamelCase / snake_case identifiers via seed imports (incl. aliases/re-exports)
        syms = list(dict.fromkeys(_IDENT_RE.findall(query)))
        for sym in syms:
            resolved: list[tuple[str, str]] = []
            for sd in seed_docs:
                for dst_doc, orig_sym in sorted(self.ast_index.import_targets.get((sd, sym), set())):
                    if (dst_doc, orig_sym) not in resolved:
                        resolved.append((dst_doc, orig_sym))
            if not resolved:
                defs = sorted(self.ast_index.def_docs.get(sym, set()))
                if len(defs) <= 2:
                    resolved.extend((d, sym) for d in defs)

            for dst_doc, orig_sym in resolved:
                for cidx in self.ast_index.def_chunks.get((dst_doc, orig_sym), [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        if not target_chunks:
            return selected

        inject = target_chunks[: self.max_inject]
        keep = selected[: max(0, top_k - len(inject))]
        return keep + inject


def evaluate_retrieval(
    name: str,
    retriever: Any,
    chunks: list[IndexedChunk],
    cases: list[_Crb2Case],
    top_k: int = 8,
) -> dict[str, Any]:
    pos = [c for c in cases if not c.expected_abstention]
    r5 = r8 = 0
    mrr_sum = ndcg_sum = 0.0
    lats: list[float] = []
    by_cat: dict[str, list[tuple[int, int, float]]] = {}
    by_pkg: dict[str, list[tuple[int, int, float]]] = {}
    failures: list[dict[str, Any]] = []

    for c in pos:
        t0 = time.perf_counter()
        hits = retriever.retrieve(c.question, top_k=top_k)
        lats.append((time.perf_counter() - t0) * 1000.0)
        rel = set(c.relevant_doc_ids)

        seen_docs: list[str] = []
        for idx, _ in hits:
            d = chunks[idx].doc_id
            if d not in seen_docs:
                seen_docs.append(d)

        flags = [1 if d in rel else 0 for d in seen_docs]
        h5 = 1 if any(flags[:5]) else 0
        h8 = 1 if any(flags[:8]) else 0
        r5 += h5
        r8 += h8
        rr = next((1.0 / rk for rk, f in enumerate(flags, 1) if f), 0.0)
        mrr_sum += rr
        dcg = sum(f / math.log2(rk + 1) for rk, f in enumerate(flags[:8], 1))
        idcg = sum(1.0 / math.log2(rk + 1) for rk in range(1, min(len(rel), 8) + 1))
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

        by_cat.setdefault(c.category, []).append((h5, h8, rr))
        by_pkg.setdefault(c.pkg, []).append((h5, h8, rr))
        if not h8:
            failures.append({
                "id": c.id,
                "pkg": c.pkg,
                "category": c.category,
                "question": c.question,
                "expected_docs": c.relevant_doc_ids,
                "top3": [
                    {"doc_id": chunks[idx].doc_id, "title": chunks[idx].title, "score": round(sc, 4)}
                    for idx, sc in hits[:3]
                ],
            })

    n = len(pos)
    return {
        "name": name,
        "recall_at_5": round(r5 / n, 4),
        "recall_at_8": round(r8 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "ndcg_at_8": round(ndcg_sum / n, 4),
        "mean_query_ms": round(float(np.mean(lats)), 3),
        "by_category": {
            k: {
                "count": len(v),
                "recall_at_5": round(sum(x[0] for x in v) / len(v), 4),
                "recall_at_8": round(sum(x[1] for x in v) / len(v), 4),
                "mrr": round(sum(x[2] for x in v) / len(v), 4),
            }
            for k, v in sorted(by_cat.items())
        },
        "by_pkg": {
            k: {
                "count": len(v),
                "recall_at_5": round(sum(x[0] for x in v) / len(v), 4),
                "recall_at_8": round(sum(x[1] for x in v) / len(v), 4),
                "mrr": round(sum(x[2] for x in v) / len(v), 4),
            }
            for k, v in sorted(by_pkg.items())
        },
        "failures": failures,
    }


def _auroc(pos: list[float], neg: list[float]) -> float:
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg)) if pos and neg else 0.0


def _pr_auc(pos: list[float], neg: list[float]) -> float:
    pairs = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg], key=lambda x: x[0], reverse=True)
    tp = fp = 0
    area = 0.0
    prev_rec = 0.0
    n_pos = len(pos)
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
        prec = tp / (tp + fp)
        rec = tp / n_pos
        area += prec * (rec - prev_rec)
        prev_rec = rec
    return area


def eval_split_calibration(
    cal_pos: list[float],
    cal_neg: list[float],
    tst_pos: list[float],
    tst_neg: list[float],
    tst_neg_cases: list[_Crb2Case],
) -> dict[str, Any]:
    """Select threshold on calibration split ONLY, then evaluate frozen threshold on test split."""
    best_f1 = -1.0
    frozen_thresh = 0.0
    for th in sorted(set(cal_pos + cal_neg)):
        tp = sum(1 for s in cal_pos if s >= th)
        fp = sum(1 for s in cal_neg if s >= th)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / len(cal_pos) if cal_pos else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            frozen_thresh = th

    t_tp = sum(1 for s in tst_pos if s >= frozen_thresh)
    t_fp = sum(1 for s in tst_neg if s >= frozen_thresh)
    t_prec = t_tp / (t_tp + t_fp) if (t_tp + t_fp) else 0.0
    t_rec = t_tp / len(tst_pos) if tst_pos else 0.0
    t_f1 = (2 * t_prec * t_rec / (t_prec + t_rec)) if (t_prec + t_rec) else 0.0
    t_fpr = t_fp / len(tst_neg) if tst_neg else 0.0

    false_accepts = [
        {"id": c.id, "question": c.question, "score": round(s, 4)}
        for c, s in zip(tst_neg_cases, tst_neg)
        if s >= frozen_thresh
    ]
    return {
        "cal_auroc": round(_auroc(cal_pos, cal_neg), 4),
        "cal_best_f1": round(best_f1, 4),
        "frozen_threshold": round(frozen_thresh, 4),
        "test_auroc": round(_auroc(tst_pos, tst_neg), 4),
        "test_pr_auc": round(_pr_auc(tst_pos, tst_neg), 4),
        "test_precision": round(t_prec, 4),
        "test_recall_tpr": round(t_rec, 4),
        "test_f1": round(t_f1, 4),
        "test_fpr": round(t_fpr, 4),
        "test_false_accepts": false_accepts,
    }


def main() -> None:
    tracemalloc.start()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    suite = _Crb2Suite.model_validate_json(QUERIES_PATH.read_text(encoding="utf-8"))
    chunks = build_chunks_from_corpus(CORPUS_DIR, chunk_size_chars=1000, overlap_chars=100)

    t_ast0 = time.perf_counter()
    ast_idx = Crb2SymbolASTIndex(manifest["files"], chunks)
    ast_ms = (time.perf_counter() - t_ast0) * 1000.0

    t0 = time.perf_counter()
    bm25_raw = BM25Retriever(chunks)
    vec_raw = VectorRAGRetriever(chunks)
    hyb_raw = HybridRetriever(bm25_raw, vec_raw)
    raw_idx_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dual_bm25 = DualBM25Retriever(chunks, raw_weight=1)
    dual_vec = DualVectorRetriever(chunks, raw_weight=1)
    dual_hyb = HybridRetriever(dual_bm25, dual_vec)  # type: ignore[arg-type]
    dual_idx_ms = (time.perf_counter() - t1) * 1000.0

    sym_ast = Crb2SymbolASTWrapper(chunks, dual_hyb, ast_idx, max_inject=2)

    r_bm25 = evaluate_retrieval("bm25_raw", bm25_raw, chunks, suite.cases, top_k=8)
    r_bm25["index_ms"] = round(raw_idx_ms, 2)
    r_hyb = evaluate_retrieval("hybrid_raw", hyb_raw, chunks, suite.cases, top_k=8)
    r_hyb["index_ms"] = round(raw_idx_ms, 2)
    r_dual = evaluate_retrieval("hybrid_dual_unweighted", dual_hyb, chunks, suite.cases, top_k=8)
    r_dual["index_ms"] = round(dual_idx_ms, 2)
    r_ast = evaluate_retrieval("hybrid_dual_symbol_ast", sym_ast, chunks, suite.cases, top_k=8)
    r_ast["index_ms"] = round(dual_idx_ms + ast_ms, 2)

    for r in (r_bm25, r_hyb, r_dual, r_ast):
        print(
            f"{r['name']:22s} | R@5={r['recall_at_5']:.3f} R@8={r['recall_at_8']:.3f} "
            f"MRR={r['mrr']:.3f} nDCG@8={r['ndcg_at_8']:.3f} | q={r['mean_query_ms']:.2f}ms"
        )

    # Disjoint calibration vs held-out test split for no-gold abstention
    cal_pos_c = [c for c in suite.cases if c.split == "cal" and not c.expected_abstention]
    cal_neg_c = [c for c in suite.cases if c.split == "cal" and c.expected_abstention]
    tst_pos_c = [c for c in suite.cases if c.split == "test" and not c.expected_abstention]
    tst_neg_c = [c for c in suite.cases if c.split == "test" and c.expected_abstention]

    def _scores(cases: list[_Crb2Case], fn: Any) -> list[float]:
        return [float(fn(c.question)) for c in cases]

    signals = {
        "bm25_raw": lambda q: (bm25_raw.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
        "dual_bm25_raw": lambda q: (dual_bm25.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
        "dual_vector_raw": lambda q: (dual_vec.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
        "unnorm_dual_bm25_plus_vec": lambda q: (
            (dual_bm25.retrieve(q, top_k=1) or [(0, 0.0)])[0][1]
            + 25.0 * (dual_vec.retrieve(q, top_k=1) or [(0, 0.0)])[0][1]
        ),
        "hybrid_normalized": lambda q: (dual_hyb.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
    }

    cal_report: dict[str, Any] = {}
    for sname, sfn in signals.items():
        res = eval_split_calibration(
            _scores(cal_pos_c, sfn),
            _scores(cal_neg_c, sfn),
            _scores(tst_pos_c, sfn),
            _scores(tst_neg_c, sfn),
            tst_neg_c,
        )
        cal_report[sname] = res
        print(
            f"Cal/Test {sname:26s} | cal_AUROC={res['cal_auroc']:.3f} th={res['frozen_threshold']:.2f} "
            f"| test_AUROC={res['test_auroc']:.3f} PR_AUC={res['test_pr_auc']:.3f} "
            f"F1={res['test_f1']:.3f} TPR={res['test_recall_tpr']:.3f} FPR={res['test_fpr']:.3f}"
        )

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ru = resource.getrusage(resource.RUSAGE_SELF)

    report = {
        "corpus": manifest["packages"],
        "file_count": manifest["file_count"],
        "chunk_count": len(chunks),
        "ast_ms": round(ast_ms, 2),
        "peak_tracemalloc_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "max_rss_mb": round(ru.ru_maxrss / (1024 * 1024), 2),
        "variants": [r_bm25, r_hyb, r_dual, r_ast],
        "no_gold_calibration": cal_report,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    main()
