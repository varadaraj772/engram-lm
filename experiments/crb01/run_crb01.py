"""CRB-01: Pure-CPU retrieval comparison on frozen unseen Python repositories."""

from __future__ import annotations

import ast
import json
import math
import re
import resource
import time
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from engram.evals.framework import (
    BM25Retriever,
    HybridRetriever,
    IndexedChunk,
    VectorRAGRetriever,
    build_chunks_from_corpus,
    normalize_text,
)


class _CrbCase(BaseModel):
    id: str
    category: str
    question: str
    expected_answer: str
    expected_abstention: bool = False
    relevant_doc_ids: list[str] = Field(default_factory=list)


class _CrbSuite(BaseModel):
    name: str
    corpus_dir: str
    cases: list[_CrbCase]

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = ROOT / "corpus_manifest.json"
QUERIES_PATH = ROOT / "queries.json"
RESULTS_PATH = ROOT / "results_crb01_cpu.json"

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _generic_stem(tok: str) -> str:
    if not tok.isalpha() or len(tok) < 4:
        return tok
    for suffix, rep in (
        ("ations", "ate"), ("ation", "ate"),
        ("ssion", "ss"), ("ssed", "ss"),
        ("ments", ""), ("ment", ""),
        ("ities", "y"), ("ity", "y"),
        ("sion", ""), ("tion", ""),
        ("ings", ""), ("ing", ""),
        ("ied", "y"), ("ies", "y"),
        ("ed", ""), ("es", ""), ("ly", ""),
    ):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 4:
            return tok[: -len(suffix)] + rep
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) >= 5:
        return tok[:-1]
    return tok


def dual_emit_tokens(text: str, raw_weight: int = 1) -> list[str]:
    """Generic morphological + snake_case/camelCase splitter preserving exact identifiers."""
    out: list[str] = []
    # Preserve original case briefly for camelCase splitting, then lowercase
    raw_idents = re.findall(r"[A-Za-z0-9_\-]+", text)
    for raw in raw_idents:
        low = normalize_text(raw)
        if not low:
            continue
        for _ in range(raw_weight):
            out.append(low)
        # Split snake_case / kebab-case / camelCase into parts
        if "_" in raw or "-" in raw or any(c.isupper() for c in raw[1:]):
            camel_split = _CAMEL_RE.sub(" ", raw)
            for part in re.findall(r"[a-z0-9]+", camel_split.lower()):
                if part != low and len(part) >= 2:
                    out.append(part)
                    st = _generic_stem(part)
                    if st != part:
                        out.append(st)
        else:
            st = _generic_stem(low)
            if st != low:
                out.append(st)
    return out


class DualBM25Retriever:
    def __init__(self, chunks: list[IndexedChunk], raw_weight: int = 1) -> None:
        self._chunks = chunks
        self._raw_weight = raw_weight
        self._bm25 = (
            BM25Okapi([dual_emit_tokens(c.text, raw_weight=raw_weight) for c in chunks])
            if chunks
            else None
        )

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        if not self._chunks or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(dual_emit_tokens(query, raw_weight=self._raw_weight))
        ranked = sorted(range(len(self._chunks)), key=lambda i: float(scores[i]), reverse=True)
        return [(i, float(scores[i])) for i in ranked[:top_k]]


class DualVectorRetriever(VectorRAGRetriever):
    def __init__(self, chunks: list[IndexedChunk], dim: int = 1024, raw_weight: int = 1) -> None:
        self._raw_weight = raw_weight
        super().__init__(chunks, dim=dim)

    def _features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter(dual_emit_tokens(text, raw_weight=self._raw_weight))
        norm = normalize_text(text)
        for i in range(max(0, len(norm) - 3)):
            feats[f"c4:{norm[i : i + 4]}"] += 1
        return feats


def build_static_ast_graphs(
    manifest_files: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, Any]]:
    """Build import-edge and call-edge graphs via static ast.parse (zero code execution)."""
    rel_to_doc = {f["rel_path"]: f["doc_id"] for f in manifest_files}
    module_to_doc: dict[str, str] = {}
    for f in manifest_files:
        rel = f["rel_path"]
        mod = rel[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[: -len(".__init__")]
        module_to_doc[mod] = f["doc_id"]

    # Index symbol definitions -> defining doc_ids
    sym_to_docs: dict[str, set[str]] = {}
    trees: dict[str, tuple[str, ast.AST]] = {}
    for f in manifest_files:
        path = CORPUS_DIR / f["rel_path"]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        trees[f["rel_path"]] = (f["doc_id"], tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if len(node.name) >= 5 and node.name not in {"__init__", "setup", "close"}:
                    sym_to_docs.setdefault(node.name, set()).add(f["doc_id"])

    import_edges: dict[str, set[str]] = {f["doc_id"]: set() for f in manifest_files}
    call_edges: dict[str, set[str]] = {f["doc_id"]: set() for f in manifest_files}

    for rel, (src_doc, tree) in trees.items():
        pkg_parts = rel.split("/")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    target_mod = ".".join(base_parts + ([node.module] if node.module else []))
                else:
                    target_mod = node.module or ""
                if target_mod in module_to_doc:
                    dst = module_to_doc[target_mod]
                    if dst != src_doc:
                        import_edges[src_doc].add(dst)
                # Also resolve `from pkg import submod`
                for alias in node.names:
                    sub_mod = f"{target_mod}.{alias.name}" if target_mod else alias.name
                    if sub_mod in module_to_doc:
                        dst = module_to_doc[sub_mod]
                        if dst != src_doc:
                            import_edges[src_doc].add(dst)
            elif isinstance(node, ast.Call):
                callee_name: str | None = None
                if isinstance(node.func, ast.Name):
                    callee_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    callee_name = node.func.attr
                if callee_name and callee_name in sym_to_docs:
                    for dst in sym_to_docs[callee_name]:
                        if dst != src_doc:
                            call_edges[src_doc].add(dst)

    stats = {
        "import_edges_total": sum(len(v) for v in import_edges.values()),
        "call_edges_total": sum(len(v) for v in call_edges.values()),
        "files_indexed": len(rel_to_doc),
    }
    return import_edges, call_edges, stats


class StructuralHybridRetriever:
    """Hybrid retriever + optional 1-hop static AST neighbor expansion (capped)."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        base_retriever: Any,
        edges: dict[str, set[str]] | None = None,
        max_neighbors: int = 2,
    ) -> None:
        self.chunks = chunks
        self.base = base_retriever
        self.edges = edges or {}
        self.max_neighbors = max_neighbors
        self.doc_to_chunks: dict[str, list[int]] = {}
        for i, ch in enumerate(chunks):
            self.doc_to_chunks.setdefault(ch.doc_id, []).append(i)

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        cand_k = max(top_k * 4, 32)
        cands = cast(list[tuple[int, float]], self.base.retrieve(query, top_k=cand_k))
        if not self.edges or not cands:
            return cands[:top_k]

        cand_scores = dict(cands)
        selected = list(cands[:top_k])
        selected_idx = {idx for idx, _ in selected}

        # Expand from top-2 seed documents using static AST edges
        seed_docs: list[str] = []
        for idx, _ in selected:
            did = self.chunks[idx].doc_id
            if did not in seed_docs:
                seed_docs.append(did)
            if len(seed_docs) >= 2:
                break

        neighbor_cands: list[tuple[int, float]] = []
        for sd in seed_docs:
            for ndoc in self.edges.get(sd, set()):
                for cidx in self.doc_to_chunks.get(ndoc, []):
                    if cidx not in selected_idx:
                        neighbor_cands.append((cidx, cand_scores.get(cidx, 0.0)))

        if not neighbor_cands:
            return selected

        neighbor_cands.sort(key=lambda x: x[1], reverse=True)
        inject = neighbor_cands[: self.max_neighbors]
        # Replace lowest-scoring tail slots with static AST neighbors
        keep = selected[: max(0, top_k - len(inject))]
        return keep + inject


def evaluate_variant(
    name: str,
    retriever: Any,
    chunks: list[IndexedChunk],
    cases: list[_CrbCase],
    top_k: int = 8,
) -> dict[str, Any]:
    pos_cases = [c for c in cases if not c.expected_abstention]
    neg_cases = [c for c in cases if c.expected_abstention]

    r5 = r8 = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    lats_ms: list[float] = []
    by_cat: dict[str, list[tuple[int, int, float]]] = {}
    failures: list[dict[str, Any]] = []

    for c in pos_cases:
        t0 = time.perf_counter()
        hits = retriever.retrieve(c.question, top_k=top_k)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

        rel = set(c.relevant_doc_ids)
        seen_docs: list[str] = []
        for idx, _ in hits:
            did = chunks[idx].doc_id
            if did not in seen_docs:
                seen_docs.append(did)

        flags = [1 if d in rel else 0 for d in seen_docs]
        hit5 = 1 if any(flags[:5]) else 0
        hit8 = 1 if any(flags[:8]) else 0
        r5 += hit5
        r8 += hit8

        rr = 0.0
        for rank, f in enumerate(flags, 1):
            if f:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        dcg = sum(f / math.log2(rank + 1) for rank, f in enumerate(flags[:8], 1))
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(rel), 8) + 1))
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

        by_cat.setdefault(c.category, []).append((hit5, hit8, rr))
        if not hit8:
            failures.append({
                "id": c.id,
                "category": c.category,
                "question": c.question,
                "expected_docs": c.relevant_doc_ids,
                "top3_retrieved": [
                    {"doc_id": chunks[idx].doc_id, "title": chunks[idx].title, "score": round(sc, 4)}
                    for idx, sc in hits[:3]
                ],
            })

    no_gold_top_scores: list[float] = []
    for c in neg_cases:
        t0 = time.perf_counter()
        hits = retriever.retrieve(c.question, top_k=top_k)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        no_gold_top_scores.append(hits[0][1] if hits else 0.0)

    cat_summary = {
        cat: {
            "count": len(vals),
            "recall_at_5": round(sum(v[0] for v in vals) / len(vals), 4),
            "recall_at_8": round(sum(v[1] for v in vals) / len(vals), 4),
            "mrr": round(sum(v[2] for v in vals) / len(vals), 4),
        }
        for cat, vals in sorted(by_cat.items())
    }
    n = len(pos_cases)
    return {
        "name": name,
        "recall_at_5": round(r5 / n, 4),
        "recall_at_8": round(r8 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "ndcg_at_8": round(ndcg_sum / n, 4),
        "mean_query_ms": round(float(np.mean(lats_ms)), 3),
        "no_gold_max_score": round(max(no_gold_top_scores), 4),
        "no_gold_mean_top1_score": round(float(np.mean(no_gold_top_scores)), 4),
        "by_category": cat_summary,
        "failures": failures,
    }


def main() -> None:
    tracemalloc.start()
    t_start = time.perf_counter()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    suite = _CrbSuite.model_validate_json(QUERIES_PATH.read_text(encoding="utf-8"))

    t_chunk0 = time.perf_counter()
    chunks = build_chunks_from_corpus(CORPUS_DIR, chunk_size_chars=1000, overlap_chars=100)
    chunk_ms = (time.perf_counter() - t_chunk0) * 1000.0

    t_ast0 = time.perf_counter()
    import_edges, call_edges, ast_stats = build_static_ast_graphs(manifest["files"])
    ast_ms = (time.perf_counter() - t_ast0) * 1000.0
    both_edges = {
        k: import_edges.get(k, set()) | call_edges.get(k, set())
        for k in set(import_edges) | set(call_edges)
    }

    variants_report: list[dict[str, Any]] = []

    def _bench_build_and_eval(name: str, builder_fn: Any) -> None:
        t_idx0 = time.perf_counter()
        ret = builder_fn()
        idx_ms = (time.perf_counter() - t_idx0) * 1000.0
        res = evaluate_variant(name, ret, chunks, suite.cases, top_k=8)
        res["index_ms"] = round(idx_ms, 2)
        variants_report.append(res)
        print(
            f"{name:22s} | R@5={res['recall_at_5']:.3f} R@8={res['recall_at_8']:.3f} "
            f"MRR={res['mrr']:.3f} nDCG@8={res['ndcg_at_8']:.3f} | "
            f"idx={idx_ms:.1f}ms q={res['mean_query_ms']:.2f}ms"
        )

    _bench_build_and_eval("bm25_raw", lambda: BM25Retriever(chunks))
    _bench_build_and_eval(
        "hybrid_raw",
        lambda: HybridRetriever(BM25Retriever(chunks), VectorRAGRetriever(chunks)),
    )
    _bench_build_and_eval(
        "hybrid_dual_unweighted",
        lambda: HybridRetriever(
            DualBM25Retriever(chunks, raw_weight=1),  # type: ignore[arg-type]
            DualVectorRetriever(chunks, raw_weight=1),
        ),
    )
    _bench_build_and_eval(
        "hybrid_dual_weighted",
        lambda: HybridRetriever(
            DualBM25Retriever(chunks, raw_weight=2),  # type: ignore[arg-type]
            DualVectorRetriever(chunks, raw_weight=2),
        ),
    )

    # Reuse dual_weighted index for AST edge variants
    dual_w_base = HybridRetriever(
        DualBM25Retriever(chunks, raw_weight=2),  # type: ignore[arg-type]
        DualVectorRetriever(chunks, raw_weight=2),
    )
    _bench_build_and_eval(
        "hybrid_dual_import",
        lambda: StructuralHybridRetriever(chunks, dual_w_base, edges=import_edges, max_neighbors=2),
    )
    _bench_build_and_eval(
        "hybrid_dual_call",
        lambda: StructuralHybridRetriever(chunks, dual_w_base, edges=call_edges, max_neighbors=2),
    )
    _bench_build_and_eval(
        "hybrid_dual_ast_all",
        lambda: StructuralHybridRetriever(chunks, dual_w_base, edges=both_edges, max_neighbors=2),
    )

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_cpu_s = time.perf_counter() - t_start
    ru = resource.getrusage(resource.RUSAGE_SELF)

    report = {
        "corpus": manifest["packages"],
        "file_count": manifest["file_count"],
        "chunk_count": len(chunks),
        "chunk_ms": round(chunk_ms, 2),
        "ast_ms": round(ast_ms, 2),
        "ast_stats": ast_stats,
        "total_wall_s": round(total_cpu_s, 3),
        "peak_tracemalloc_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "max_rss_mb": round(ru.ru_maxrss / (1024 * 1024), 2),
        "variants": variants_report,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", RESULTS_PATH)
    print(f"Peak tracemalloc: {report['peak_tracemalloc_mb']} MB | Max RSS: {report['max_rss_mb']} MB | Wall: {report['total_wall_s']}s")


if __name__ == "__main__":
    main()
