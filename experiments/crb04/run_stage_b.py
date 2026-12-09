"""CRB-04 Stage B: Fresh 2-repo validation, lifecycle (add/change/delete/rename), and RSS."""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import os
import re
import resource
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

from engram.evals.framework import (
    BM25Retriever,
    HybridRetriever,
    IndexedChunk,
    build_chunks_from_corpus,
)
from experiments.crb01.run_crb01 import DualBM25Retriever, DualVectorRetriever
from experiments.crb02.run_crb02 import (
    _DOTTED_METHOD_RE,
    _IDENT_RE,
    _Crb2Case,
    _Crb2Suite,
    eval_split_calibration,
    evaluate_retrieval,
)
from experiments.crb03.run_crb03 import OnnxDenseRetriever
from experiments.crb04.run_stage_a_retrospective import (
    SemanticFallbackWrapper,
    ThreeWayRRFRetriever,
    _diff_queries,
)

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = ROOT / "corpus_manifest.json"
QUERIES_PATH = ROOT / "queries.json"
RESULTS_PATH = ROOT / "results_stage_b.json"


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


class Crb4SymbolASTIndex:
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

        self.def_docs: dict[str, set[str]] = {}
        self.def_chunks: dict[tuple[str, str], list[int]] = {}
        self.import_targets: dict[tuple[str, str], set[tuple[str, str]]] = {}
        self.method_docs: dict[tuple[str, str], set[str]] = {}

        for f in manifest_files:
            rel = f["rel_path"]
            doc_id = f["doc_id"]
            pkg_parts = rel.split("/")[:-1]
            tree = ast.parse((CORPUS_DIR / rel).read_text(encoding="utf-8"))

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
                            if alias.name != "*":
                                local_sym = alias.asname or alias.name
                                self.import_targets.setdefault((doc_id, local_sym), set()).add(
                                    (dst_doc, alias.name)
                                )

            for sym in defined_here:
                self.def_docs.setdefault(sym, set()).add(doc_id)
                pat = re.compile(rf"\b(?:def|async\s+def|class)\s+{re.escape(sym)}\b|\b{re.escape(sym)}\s*(?::|=)")
                matched = [c for c in self.doc_chunks.get(doc_id, []) if pat.search(chunks[c].text)]
                self.def_chunks[(doc_id, sym)] = matched or self.doc_chunks.get(doc_id, [])[:1]


class Crb4SymbolASTWrapper:
    def __init__(self, chunks: list[IndexedChunk], base: Any, ast_idx: Crb4SymbolASTIndex, max_inject: int = 2) -> None:
        self.chunks = chunks
        self.base = base
        self.ast_idx = ast_idx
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
        for cls_name, meth_name in _DOTTED_METHOD_RE.findall(query):
            for d in sorted(self.ast_idx.method_docs.get((cls_name, meth_name), set())):
                for cidx in self.ast_idx.def_chunks.get((d, meth_name), [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        for sym in dict.fromkeys(_IDENT_RE.findall(query)):
            resolved: list[tuple[str, str]] = []
            for sd in seed_docs:
                for dst_doc, orig_sym in sorted(self.ast_idx.import_targets.get((sd, sym), set())):
                    if (dst_doc, orig_sym) not in resolved:
                        resolved.append((dst_doc, orig_sym))
            if not resolved:
                defs = sorted(self.ast_idx.def_docs.get(sym, set()))
                if len(defs) <= 2:
                    resolved.extend((d, sym) for d in defs)
            for dst_doc, orig_sym in resolved:
                for cidx in self.ast_idx.def_chunks.get((dst_doc, orig_sym), [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        if not target_chunks:
            return selected
        inject = target_chunks[: self.max_inject]
        keep = selected[: max(0, top_k - len(inject))]
        return keep + inject


def run_incremental_lifecycle_test(dense: OnnxDenseRetriever) -> dict[str, Any]:
    """Verify SHA-256 incremental cache handles add, change, delete, and rename cleanly."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        work.mkdir()
        (work / "alpha.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
        (work / "beta.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
        (work / "gamma.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")

        def _sync_index(prev_state: dict[str, tuple[str, np.ndarray]]) -> tuple[dict[str, tuple[str, np.ndarray]], int, int]:
            curr_files = {
                p.relative_to(work).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(work.rglob("*.py"))
            }
            new_state: dict[str, tuple[str, np.ndarray]] = {}
            reused = 0
            encoded = 0
            # Content-hash lookup allows zero-recompute on pure renames
            by_hash = {sha: vec for sha, vec in prev_state.values()}
            for rel, sha in curr_files.items():
                if rel in prev_state and prev_state[rel][0] == sha:
                    new_state[rel] = prev_state[rel]
                    reused += 1
                elif sha in by_hash:
                    new_state[rel] = (sha, by_hash[sha])
                    reused += 1
                else:
                    vec = dense._encode_batch([(work / rel).read_text(encoding="utf-8")])[0]
                    new_state[rel] = (sha, vec)
                    encoded += 1
            return new_state, reused, encoded

        t0 = time.perf_counter()
        st1, r1, e1 = _sync_index({})
        cold_3_ms = (time.perf_counter() - t0) * 1000.0

        # Mutate: change alpha, delete beta, rename gamma -> gamma_renamed, add delta
        (work / "alpha.py").write_text("def alpha():\n    return 99\n", encoding="utf-8")
        (work / "beta.py").unlink()
        (work / "gamma.py").rename(work / "gamma_renamed.py")
        (work / "delta.py").write_text("def delta():\n    return 4\n", encoding="utf-8")

        t1 = time.perf_counter()
        st2, r2, e2 = _sync_index(st1)
        inc_ms = (time.perf_counter() - t1) * 1000.0

        assert sorted(st2.keys()) == ["alpha.py", "delta.py", "gamma_renamed.py"]
        assert "beta.py" not in st2 and "gamma.py" not in st2
        assert r2 == 1 and e2 == 2  # gamma_renamed reused via content hash; alpha + delta encoded
        return {
            "cold_3files_ms": round(cold_3_ms, 2),
            "incremental_4ops_ms": round(inc_ms, 2),
            "reused_via_hash": r2,
            "re_encoded": e2,
            "final_keys": sorted(st2.keys()),
        }


def main() -> None:
    rss_before = _rss_mb()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    suite = _Crb2Suite.model_validate_json(QUERIES_PATH.read_text(encoding="utf-8"))
    chunks = build_chunks_from_corpus(CORPUS_DIR, chunk_size_chars=1000, overlap_chars=100)

    t_ast0 = time.perf_counter()
    ast_idx = Crb4SymbolASTIndex(manifest["files"], chunks)
    ast_ms = (time.perf_counter() - t_ast0) * 1000.0

    t0 = time.perf_counter()
    bm25_raw = BM25Retriever(chunks)
    dual_b = DualBM25Retriever(chunks, raw_weight=1)
    dual_v = DualVectorRetriever(chunks, raw_weight=1)
    dual_h = HybridRetriever(dual_b, dual_v)  # type: ignore[arg-type]
    dual_ast = Crb4SymbolASTWrapper(chunks, dual_h, ast_idx, max_inject=2)
    lex_idx_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dense = OnnxDenseRetriever(chunks, batch_size=32, max_len=256)
    dense_cold_ms = (time.perf_counter() - t1) * 1000.0
    rss_peak_loaded = _rss_mb()

    three_way = Crb4SymbolASTWrapper(
        chunks, ThreeWayRRFRetriever(dual_b, dual_v, dense), ast_idx, max_inject=2
    )
    fallback = SemanticFallbackWrapper(dual_ast, dual_b, dense, bm25_thresh=22.0, max_fallback_inject=3)

    r_base = evaluate_retrieval("dual_ast", dual_ast, chunks, suite.cases, top_k=8)
    r_3way = evaluate_retrieval("three_way_rrf_ast", three_way, chunks, suite.cases, top_k=8)
    r_fb = evaluate_retrieval("semantic_fallback_ast", fallback, chunks, suite.cases, top_k=8)
    r_fb["fallback_triggers"] = fallback.fallback_triggers

    pos_ids = [c.id for c in suite.cases if not c.expected_abstention]
    diff_3way = _diff_queries(r_base, r_3way, pos_ids)
    diff_fb = _diff_queries(r_base, r_fb, pos_ids)

    lifecycle = run_incremental_lifecycle_test(dense)

    # Independent no_gold calibration (cal -> test)
    cal_pos = [c for c in suite.cases if c.split == "cal" and not c.expected_abstention]
    cal_neg = [c for c in suite.cases if c.split == "cal" and c.expected_abstention]
    tst_pos = [c for c in suite.cases if c.split == "test" and not c.expected_abstention]
    tst_neg = [c for c in suite.cases if c.split == "test" and c.expected_abstention]

    def _sc(cases: list[_Crb2Case], fn: Any) -> list[float]:
        return [float(fn(c.question)) for c in cases]

    dense_ref = dense
    cal_report = {}
    for sname, sfn in {
        "bm25_raw": lambda q: (bm25_raw.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
        "dual_bm25_raw": lambda q: (dual_b.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
        "dense_bge_cosine": lambda q: (dense_ref.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
    }.items():
        cal_report[sname] = eval_split_calibration(
            _sc(cal_pos, sfn), _sc(cal_neg, sfn), _sc(tst_pos, sfn), _sc(tst_neg, sfn), tst_neg
        )

    # Unload ONNX session and measure post-unload RSS
    del dense.session, dense.matrix, dense
    gc.collect()
    rss_post_unload = _rss_mb()

    for r in (r_base, r_3way, r_fb):
        print(
            f"{r['name']:22s} | R@5={r['recall_at_5']:.3f} R@8={r['recall_at_8']:.3f} "
            f"MRR={r['mrr']:.3f} nDCG@8={r['ndcg_at_8']:.3f} | q={r['mean_query_ms']:.2f}ms"
        )
        print("  by_cat:", {k: (v["recall_at_8"], v["mrr"]) for k, v in r["by_category"].items()})
        print("  by_pkg:", {k: (v["recall_at_8"], v["mrr"]) for k, v in r["by_pkg"].items()})
    print("3way diff:", diff_3way, "| fallback diff:", diff_fb, "| fb_triggers:", r_fb["fallback_triggers"])
    print("Lifecycle:", lifecycle)
    print(f"RSS MB: before={rss_before}, peak_loaded={rss_peak_loaded}, post_unload={rss_post_unload}")
    for k, v in cal_report.items():
        print(f"Cal/Test {k:18s}: test_AUROC={v['test_auroc']:.3f} F1={v['test_f1']:.3f} TPR={v['test_recall_tpr']:.3f} FPR={v['test_fpr']:.3f}")

    report = {
        "corpus": manifest["packages"],
        "file_count": manifest["file_count"],
        "chunk_count": len(chunks),
        "timing_ms": {"ast": round(ast_ms, 2), "lex_index": round(lex_idx_ms, 2), "dense_cold_index": round(dense_cold_ms, 2)},
        "rss_mb": {"before": rss_before, "peak_loaded": rss_peak_loaded, "post_unload": rss_post_unload},
        "lifecycle_test": lifecycle,
        "variants": [r_base, r_3way, r_fb],
        "diff_3way_vs_base": diff_3way,
        "diff_fallback_vs_base": diff_fb,
        "no_gold_calibration": cal_report,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    main()
