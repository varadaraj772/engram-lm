"""Production default retriever: Dual-BM25 + Dual-Vector + Symbol-Targeted AST."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, Field

from engram.evals.framework import BM25Retriever, HybridRetriever, IndexedChunk
from engram.retrieval.ast_index import SymbolASTData
from engram.retrieval.semantic import SemanticEncoder, chunk_passage_text
from engram.retrieval.store import LoadedIndex
from engram.retrieval.tokenizer import DualBM25Retriever, DualVectorRetriever

if TYPE_CHECKING:
    from engram.retrieval.store import IndexStore

_IDENT_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]*|[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*|[A-Z]{2,}[A-Z0-9_]*)\b"
)
_DOTTED_METHOD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


class RetrievalHit(BaseModel):
    """Single ranked chunk returned by `CodeRetriever`."""

    chunk_index: int
    doc_id: str
    title: str
    text: str
    score: float
    ast_injected: bool = False


class RetrievalResult(BaseModel):
    """Ranked hits plus decoupled `bm25_raw_top1` abstention telemetry."""

    query: str
    hits: list[RetrievalHit] = Field(default_factory=list)
    bm25_raw_top1: float = 0.0
    abstention_recommended: bool = False


class CodeRetriever:
    """Default zero-optional-dependency code & document retriever."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        ast_data: SymbolASTData | None = None,
        max_inject: int = 2,
        abstention_bm25_threshold: float = 10.0,
        semantic_encoder: SemanticEncoder | None = None,
        semantic_matrix: np.ndarray | None = None,
        rrf_k: int = 60,
        w_bm25: float = 1.0,
        w_vec: float = 1.0,
        w_dense: float = 0.5,
    ) -> None:
        self.chunks = chunks
        self.ast_data = ast_data or SymbolASTData()
        self.max_inject = max_inject
        self.abstention_bm25_threshold = abstention_bm25_threshold
        self._semantic_encoder = semantic_encoder
        self._semantic_matrix: np.ndarray | None = None
        self.rrf_k = rrf_k
        self.w_bm25 = w_bm25
        self.w_vec = w_vec
        self.w_dense = w_dense

        if semantic_matrix is not None:
            if semantic_encoder is None:
                raise ValueError("semantic_matrix provided without semantic_encoder")
            expected_shape = (len(chunks), semantic_encoder.embedding_dim)
            if (
                semantic_matrix.ndim != 2
                or semantic_matrix.shape != expected_shape
                or not np.isfinite(semantic_matrix).all()
            ):
                raise ValueError(
                    f"Incompatible semantic_matrix shape {semantic_matrix.shape}; expected {expected_shape}"
                )
            self._semantic_matrix = semantic_matrix.astype(np.float32, copy=False)

        self._bm25_raw = BM25Retriever(chunks)
        self._dual_bm25 = DualBM25Retriever(chunks, raw_weight=1)
        self._dual_vector = DualVectorRetriever(chunks, raw_weight=1)
        self._hybrid = HybridRetriever(
            self._dual_bm25,  # type: ignore[arg-type]
            self._dual_vector,
        )

    @property
    def semantic_enabled(self) -> bool:
        """Return True when optional semantic three-way RRF is enabled."""
        return self._semantic_encoder is not None

    @classmethod
    def from_loaded_index(
        cls,
        loaded: LoadedIndex,
        max_inject: int = 2,
        abstention_bm25_threshold: float = 10.0,
        semantic_encoder: SemanticEncoder | None = None,
        store: IndexStore | None = None,
        rrf_k: int = 60,
        w_bm25: float = 1.0,
        w_vec: float = 1.0,
        w_dense: float = 0.5,
    ) -> CodeRetriever:
        """Construct a `CodeRetriever` from a persisted `LoadedIndex`."""
        semantic_matrix: np.ndarray | None = None
        if semantic_encoder is not None and store is not None:
            semantic_matrix, _ = store.sync_semantic(loaded, semantic_encoder)
        return cls(
            chunks=loaded.chunks,
            ast_data=loaded.ast_data,
            max_inject=max_inject,
            abstention_bm25_threshold=abstention_bm25_threshold,
            semantic_encoder=semantic_encoder,
            semantic_matrix=semantic_matrix,
            rrf_k=rrf_k,
            w_bm25=w_bm25,
            w_vec=w_vec,
            w_dense=w_dense,
        )

    def _ensure_semantic_matrix(self) -> np.ndarray:
        assert self._semantic_encoder is not None
        if self._semantic_matrix is None:
            texts = [chunk_passage_text(ch) for ch in self.chunks]
            self._semantic_matrix = self._semantic_encoder.encode_texts(texts)
        return self._semantic_matrix

    def unload_semantic(self, clear_matrix: bool = False) -> None:
        """Unload the optional semantic encoder session (and optionally cached matrix)."""
        if self._semantic_encoder is not None:
            self._semantic_encoder.unload()
        if clear_matrix:
            self._semantic_matrix = None

    def _three_way_rrf_candidates(self, query: str, cand_k: int) -> list[tuple[int, float]]:
        assert self._semantic_encoder is not None
        scores: dict[int, float] = {}
        for rk, (idx, sc) in enumerate(self._dual_bm25.retrieve(query, top_k=cand_k), 1):
            if sc > 0.0:
                scores[idx] = scores.get(idx, 0.0) + self.w_bm25 / (self.rrf_k + rk)
        for rk, (idx, sc) in enumerate(self._dual_vector.retrieve(query, top_k=cand_k), 1):
            if sc > 0.0:
                scores[idx] = scores.get(idx, 0.0) + self.w_vec / (self.rrf_k + rk)

        matrix = self._ensure_semantic_matrix()
        q_vec = self._semantic_encoder.encode_query(query)
        sims = matrix @ q_vec
        dense_ranked = sorted(range(len(self.chunks)), key=lambda i: float(sims[i]), reverse=True)[:cand_k]
        for rk, idx in enumerate(dense_ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + self.w_dense / (self.rrf_k + rk)

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:cand_k]

    def _resolve_ast_candidates(
        self,
        query: str,
        selected: list[tuple[int, float]],
        cand_scores: dict[int, float],
    ) -> list[tuple[int, float]]:
        selected_idx = {idx for idx, _ in selected}
        seed_docs: list[str] = []
        for idx, _ in selected[:4]:
            d = self.chunks[idx].doc_id
            if d not in seed_docs:
                seed_docs.append(d)

        target_chunks: list[tuple[int, float]] = []

        for cls_name, meth_name in _DOTTED_METHOD_RE.findall(query):
            mkey = f"{cls_name}\0{meth_name}"
            for d in self.ast_data.method_docs.get(mkey, []):
                ckey = f"{d}\0{meth_name}"
                for cidx in self.ast_data.def_chunks.get(ckey, [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        for sym in dict.fromkeys(_IDENT_RE.findall(query)):
            resolved: list[tuple[str, str]] = []
            for sd in seed_docs:
                ikey = f"{sd}\0{sym}"
                for dst_doc, orig_sym in self.ast_data.import_targets.get(ikey, []):
                    pair = (dst_doc, orig_sym)
                    if pair not in resolved:
                        resolved.append(pair)
            if not resolved:
                defs = self.ast_data.def_docs.get(sym, [])
                if len(defs) <= 2:
                    resolved.extend((d, sym) for d in defs)

            for dst_doc, orig_sym in resolved:
                ckey = f"{dst_doc}\0{orig_sym}"
                for cidx in self.ast_data.def_chunks.get(ckey, [])[:1]:
                    if cidx not in selected_idx and all(x[0] != cidx for x in target_chunks):
                        target_chunks.append((cidx, cand_scores.get(cidx, 0.5)))

        return target_chunks

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        """Return top-k `(chunk_idx, score)` pairs matching CRB-04 `dual_ast`."""
        return [(h.chunk_index, h.score) for h in self.search(query, top_k=top_k).hits]

    def search(self, query: str, top_k: int = 8) -> RetrievalResult:
        """Search chunks and return ranked hits alongside decoupled `bm25_raw_top1`."""
        if not self.chunks or not query.strip():
            return RetrievalResult(query=query, hits=[], bm25_raw_top1=0.0, abstention_recommended=True)

        raw_top = self._bm25_raw.retrieve(query, top_k=1)
        bm25_raw_top1 = float(raw_top[0][1]) if raw_top else 0.0
        abstention_rec = bm25_raw_top1 < self.abstention_bm25_threshold

        cand_k = max(top_k * 4, 32)
        if self._semantic_encoder is not None:
            cands = self._three_way_rrf_candidates(query, cand_k)
        else:
            cands = self._hybrid.retrieve(query, top_k=cand_k)
        if not cands:
            return RetrievalResult(
                query=query,
                hits=[],
                bm25_raw_top1=round(bm25_raw_top1, 4),
                abstention_recommended=True,
            )

        selected = list(cands[:top_k])
        cand_scores = dict(cands)
        ast_targets = self._resolve_ast_candidates(query, selected, cand_scores)
        injected_indices: set[int] = set()

        if ast_targets and self.max_inject > 0:
            inject = ast_targets[: self.max_inject]
            injected_indices = {idx for idx, _ in inject}
            keep = selected[: max(0, top_k - len(inject))]
            final_pairs = keep + inject
        else:
            final_pairs = selected

        hits = [
            RetrievalHit(
                chunk_index=idx,
                doc_id=self.chunks[idx].doc_id,
                title=self.chunks[idx].title,
                text=self.chunks[idx].text,
                score=round(float(sc), 4),
                ast_injected=idx in injected_indices,
            )
            for idx, sc in final_pairs
        ]
        return RetrievalResult(
            query=query,
            hits=hits,
            bm25_raw_top1=round(bm25_raw_top1, 4),
            abstention_recommended=abstention_rec,
        )
