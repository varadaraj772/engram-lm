"""CRB-03: Semantic Dense Encoder (bge-small ONNX) vs Dual-Emission + Symbol AST."""

from __future__ import annotations

import ast
import json
import os
import re
import resource
import time
import tracemalloc
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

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

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = ROOT / "corpus_manifest.json"
QUERIES_PATH = ROOT / "queries.json"
RESULTS_PATH = ROOT / "results_crb03.json"
DENSE_MODEL_ID = "BAAI/bge-small-en-v1.5"


class Crb3SymbolASTIndex:
    """Static AST symbol & import index scoped to CRB-03 corpus."""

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
                pat = re.compile(rf"\b(?:def|async\s+def|class)\s+{re.escape(sym)}\b")
                matched = [c for c in self.doc_chunks.get(doc_id, []) if pat.search(chunks[c].text)]
                self.def_chunks[(doc_id, sym)] = matched or self.doc_chunks.get(doc_id, [])[:1]


class Crb3SymbolASTWrapper:
    def __init__(
        self,
        chunks: list[IndexedChunk],
        base_retriever: Any,
        ast_index: Crb3SymbolASTIndex,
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
        for cls_name, meth_name in _DOTTED_METHOD_RE.findall(query):
            for d in sorted(self.ast_index.method_docs.get((cls_name, meth_name), set())):
                for cidx in self.ast_index.def_chunks.get((d, meth_name), [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        for sym in dict.fromkeys(_IDENT_RE.findall(query)):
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


class OnnxDenseRetriever:
    """Offline BAAI/bge-small-en-v1.5 dense retriever using onnxruntime."""

    def __init__(self, chunks: list[IndexedChunk], batch_size: int = 32, max_len: int = 256) -> None:
        self.chunks = chunks
        self.max_len = max_len
        tok_path = hf_hub_download(DENSE_MODEL_ID, "tokenizer.json", local_files_only=True)
        mod_path = hf_hub_download(DENSE_MODEL_ID, "onnx/model.onnx", local_files_only=True)
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=max_len)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(mod_path, opts, providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}

        texts = [f"{ch.title}\n{ch.text}" for ch in chunks]
        embs = []
        for i in range(0, len(texts), batch_size):
            embs.append(self._encode_batch(texts[i : i + batch_size]))
        self.matrix = np.vstack(embs) if embs else np.zeros((0, 384), dtype=np.float32)

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encs = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        out = self.session.run(None, feeds)[0]  # (B, L, 384)
        cls_emb = out[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
        return cast(np.ndarray, cls_emb / np.maximum(norms, 1e-8))

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        q_vec = self._encode_batch([f"Represent this sentence for searching relevant passages: {query}"])[0]
        sims = self.matrix @ q_vec
        ranked = sorted(range(len(self.chunks)), key=lambda i: float(sims[i]), reverse=True)
        return [(i, float(sims[i])) for i in ranked[:top_k]]


class DenseLexicalHybridRetriever:
    """RRF fusion of Dual-BM25 and ONNX Dense retriever."""

    def __init__(self, dual_bm25: DualBM25Retriever, dense: OnnxDenseRetriever, rrf_k: int = 60) -> None:
        self.dual_bm25 = dual_bm25
        self.dense = dense
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        cand_k = max(top_k * 4, 32)
        b_hits = self.dual_bm25.retrieve(query, top_k=cand_k)
        d_hits = self.dense.retrieve(query, top_k=cand_k)
        scores: dict[int, float] = {}
        for rk, (idx, sc) in enumerate(b_hits, 1):
            if sc > 0.0:
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rk)
        for rk, (idx, _) in enumerate(d_hits, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rk)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def main() -> None:
    tracemalloc.start()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    suite = _Crb2Suite.model_validate_json(QUERIES_PATH.read_text(encoding="utf-8"))
    chunks = build_chunks_from_corpus(CORPUS_DIR, chunk_size_chars=1000, overlap_chars=100)

    t_ast0 = time.perf_counter()
    ast_idx = Crb3SymbolASTIndex(manifest["files"], chunks)
    ast_ms = (time.perf_counter() - t_ast0) * 1000.0

    t0 = time.perf_counter()
    bm25_raw = BM25Retriever(chunks)
    bm25_idx_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dual_bm25 = DualBM25Retriever(chunks, raw_weight=1)
    dual_vec = DualVectorRetriever(chunks, raw_weight=1)
    dual_hyb = HybridRetriever(dual_bm25, dual_vec)  # type: ignore[arg-type]
    dual_idx_ms = (time.perf_counter() - t1) * 1000.0
    dual_ast = Crb3SymbolASTWrapper(chunks, dual_hyb, ast_idx, max_inject=2)

    t2 = time.perf_counter()
    dense = OnnxDenseRetriever(chunks, batch_size=32, max_len=256)
    dense_idx_ms = (time.perf_counter() - t2) * 1000.0
    dense_lex_ast = Crb3SymbolASTWrapper(
        chunks, DenseLexicalHybridRetriever(dual_bm25, dense), ast_idx, max_inject=2
    )

    r_bm25 = evaluate_retrieval("bm25_raw", bm25_raw, chunks, suite.cases, top_k=8)
    r_bm25["index_ms"] = round(bm25_idx_ms, 2)
    r_dual_ast = evaluate_retrieval("dual_emission_symbol_ast", dual_ast, chunks, suite.cases, top_k=8)
    r_dual_ast["index_ms"] = round(dual_idx_ms + ast_ms, 2)
    r_dense = evaluate_retrieval("dense_bge_small", dense, chunks, suite.cases, top_k=8)
    r_dense["index_ms"] = round(dense_idx_ms, 2)
    r_fused = evaluate_retrieval("dense_lexical_ast", dense_lex_ast, chunks, suite.cases, top_k=8)
    r_fused["index_ms"] = round(dense_idx_ms + dual_idx_ms + ast_ms, 2)

    for r in (r_bm25, r_dual_ast, r_dense, r_fused):
        print(
            f"{r['name']:24s} | R@5={r['recall_at_5']:.3f} R@8={r['recall_at_8']:.3f} "
            f"MRR={r['mrr']:.3f} nDCG@8={r['ndcg_at_8']:.3f} | idx={r['index_ms']:.0f}ms q={r['mean_query_ms']:.2f}ms"
        )
        print("  by_cat:", {k: (v["recall_at_8"], v["mrr"]) for k, v in r["by_category"].items()})

    # Independent no_gold calibration (cal -> test)
    cal_pos = [c for c in suite.cases if c.split == "cal" and not c.expected_abstention]
    cal_neg = [c for c in suite.cases if c.split == "cal" and c.expected_abstention]
    tst_pos = [c for c in suite.cases if c.split == "test" and not c.expected_abstention]
    tst_neg = [c for c in suite.cases if c.split == "test" and c.expected_abstention]

    def _sc(cases: list[_Crb2Case], fn: Any) -> list[float]:
        return [float(fn(c.question)) for c in cases]

    cal_report = {}
    for sname, sfn in {
        "bm25_raw": lambda q: (bm25_raw.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
        "dual_bm25_raw": lambda q: (dual_bm25.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
        "dense_bge_cosine": lambda q: (dense.retrieve(q, top_k=1) or [(0, 0.0)])[0][1],
    }.items():
        res = eval_split_calibration(
            _sc(cal_pos, sfn), _sc(cal_neg, sfn), _sc(tst_pos, sfn), _sc(tst_neg, sfn), tst_neg
        )
        cal_report[sname] = res
        print(f"Cal/Test {sname:18s} | test_AUROC={res['test_auroc']:.3f} F1={res['test_f1']:.3f} TPR={res['test_recall_tpr']:.3f} FPR={res['test_fpr']:.3f}")

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ru = resource.getrusage(resource.RUSAGE_SELF)

    report = {
        "corpus": manifest["packages"],
        "file_count": manifest["file_count"],
        "chunk_count": len(chunks),
        "dense_model": DENSE_MODEL_ID,
        "peak_tracemalloc_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "max_rss_mb": round(ru.ru_maxrss / (1024 * 1024), 2),
        "variants": [r_bm25, r_dual_ast, r_dense, r_fused],
        "no_gold_calibration": cal_report,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", RESULTS_PATH)


if __name__ == "__main__":
    main()
