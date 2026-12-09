"""Dual-emission morphological + identifier-splitting tokenization for code & docs."""

from __future__ import annotations

import re
from collections import Counter

from rank_bm25 import BM25Okapi

from engram.evals.framework import IndexedChunk, VectorRAGRetriever, normalize_text

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_RAW_IDENT_RE = re.compile(r"[A-Za-z0-9_\-]+")
_PART_RE = re.compile(r"[a-z0-9]+")


def _generic_stem(tok: str) -> str:
    """Apply conservative English suffix normalization to pure-alphabetic prose words."""
    if not tok.isalpha() or len(tok) < 4:
        return tok
    for suffix, rep in (
        ("ations", "ate"),
        ("ation", "ate"),
        ("ssion", "ss"),
        ("ssed", "ss"),
        ("ments", ""),
        ("ment", ""),
        ("ities", "y"),
        ("ity", "y"),
        ("sion", ""),
        ("tion", ""),
        ("ings", ""),
        ("ing", ""),
        ("ied", "y"),
        ("ies", "y"),
        ("ed", ""),
        ("es", ""),
        ("ly", ""),
    ):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 4:
            return tok[: -len(suffix)] + rep
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) >= 5:
        return tok[:-1]
    return tok


def dual_emit_tokens(text: str, raw_weight: int = 1) -> list[str]:
    """Emit exact tokens alongside split snake/camel parts and prose stems.

    Preserves exact technical identifiers (e.g. `KRN-8412-Q`, `tenant_id`, `v4`)
    while expanding compound identifiers and English prose inflections.
    """
    out: list[str] = []
    for raw in _RAW_IDENT_RE.findall(text):
        low = normalize_text(raw)
        if not low:
            continue
        for _ in range(raw_weight):
            out.append(low)
        if "_" in raw or "-" in raw or any(c.isupper() for c in raw[1:]):
            camel_split = _CAMEL_RE.sub(" ", raw)
            for part in _PART_RE.findall(camel_split.lower()):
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
    """BM25 retriever using dual-emission tokenization."""

    def __init__(self, chunks: list[IndexedChunk], raw_weight: int = 1) -> None:
        self._chunks = chunks
        self._raw_weight = raw_weight
        self._bm25 = (
            BM25Okapi([dual_emit_tokens(c.text, raw_weight=raw_weight) for c in chunks])
            if chunks
            else None
        )

    def retrieve(self, query: str, top_k: int = 8) -> list[tuple[int, float]]:
        """Return top-k `(chunk_idx, bm25_score)` pairs."""
        if not self._chunks or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(dual_emit_tokens(query, raw_weight=self._raw_weight))
        ranked = sorted(range(len(self._chunks)), key=lambda i: float(scores[i]), reverse=True)
        return [(i, float(scores[i])) for i in ranked[:top_k]]


class DualVectorRetriever(VectorRAGRetriever):
    """TF-IDF + char-4gram retriever using dual-emission tokenization."""

    def __init__(self, chunks: list[IndexedChunk], dim: int = 1024, raw_weight: int = 1) -> None:
        self._raw_weight = raw_weight
        super().__init__(chunks, dim=dim)

    def _features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter(dual_emit_tokens(text, raw_weight=self._raw_weight))
        norm = normalize_text(text)
        for i in range(max(0, len(norm) - 3)):
            feats[f"c4:{norm[i : i + 4]}"] += 1
        return feats
