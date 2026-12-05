"""Reproducible evaluation framework comparing Engram, BM25, Vector RAG, and Hybrid RAG."""

from __future__ import annotations

import inspect
import math
import re
import time
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from engram.synth.chunker import CorpusDocument, chunk_document, load_corpus
from engram.train.dataset import load_training_split

EvalCategory = Literal[
    "direct",
    "paraphrased",
    "multi_hop",
    "cross_file",
    "distractor",
    "conflicting",
    "unanswerable",
    "misleading_premise",
]


class EvalCase(BaseModel):
    """Single held-out evaluation item with category and abstention expectation."""

    id: str
    question: str
    expected_answer: str
    category: EvalCategory = "direct"
    expected_abstention: bool = False
    provenance: Literal["automatic", "manual_verified"] = "manual_verified"
    relevant_doc_ids: list[str] = Field(default_factory=list)


class EvalSuite(BaseModel):
    """Reproducible evaluation suite loadable from JSON for unseen codebases/corpora."""

    name: str
    seed: int = 42
    cases: list[EvalCase]

    @classmethod
    def from_json(cls, path: Path) -> EvalSuite:
        """Load an EvalSuite from a JSON file."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class MethodMetrics(BaseModel):
    """Aggregated evaluation metrics with 95% Wilson confidence interval."""

    method: str
    n_total: int
    n_answerable: int
    n_unanswerable: int
    accuracy: float
    ci_95_low: float
    ci_95_high: float
    abstention_precision: float
    abstention_recall: float
    hallucination_rate: float
    mean_latency_ms: float
    p95_latency_ms: float


class RetrievalMetrics(BaseModel):
    """Track A: Pure retrieval quality metrics (BM25, VectorRAG, HybridRAG only)."""

    method: str
    n_queries: int
    k: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    mean_latency_ms: float
    p95_latency_ms: float
    relevance_source: Literal[
        "explicit_doc_ids",
        "expected_answer_substring_fallback",
        "mixed",
    ]


class LeakageReport(BaseModel):
    """Result of checking held-out eval cases against train, valid, and sync splits."""

    train_path: str
    checked_sources: list[str] = Field(default_factory=list)
    leaked_case_ids: list[str] = Field(default_factory=list)
    leakage_reasons: dict[str, list[str]] = Field(default_factory=dict)
    limitations: list[str] = Field(
        default_factory=lambda: [
            "Lexical normalization and token-Jaccard checks cannot detect low-overlap semantic "
            "paraphrases without an embedding or LLM judge."
        ]
    )

    @property
    def has_leakage(self) -> bool:
        """Return True if any eval case overlaps with checked training/validation/sync data."""
        return len(self.leaked_case_ids) > 0


class BenchmarkReport(BaseModel):
    """Full reproducible benchmark report with independent Track A (retrieval) and Track B (QA)."""

    suite_name: str
    corpus_dir: str
    seed: int
    leakage: LeakageReport | None = None
    retrieval_results: list[RetrievalMetrics] = Field(default_factory=list)
    qa_results: list[MethodMetrics] = Field(default_factory=list)
    results: list[MethodMetrics] = Field(default_factory=list)
    architectural_notes: list[str] = Field(default_factory=list)


def normalize_text(text: str) -> str:
    """Fold accents and lowercase for robust matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_only.lower()).strip()


def tokenize_words(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words/identifiers."""
    return re.findall(r"[a-z0-9_\-]+", normalize_text(text))


def wilson_ci(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def check_benchmark_leakage(
    cases: list[EvalCase],
    train_jsonl: Path | None = None,
    valid_jsonl: Path | None = None,
    sync_jsonl_paths: list[Path] | None = None,
    jaccard_threshold: float = 0.85,
) -> LeakageReport:
    """Detect question and potential answer leakage across train, valid, and sync JSONL splits."""
    sources: list[tuple[str, Path]] = []
    if train_jsonl is not None:
        sources.append(("train", train_jsonl))
    if valid_jsonl is not None:
        sources.append(("valid", valid_jsonl))
    for idx, sp in enumerate(sync_jsonl_paths or []):
        sources.append((f"sync_{idx}", sp))

    checked_sources: list[str] = []
    split_questions: set[str] = set()
    split_token_sets: list[set[str]] = []
    split_answers: set[str] = set()

    for label, path in sources:
        if not path.exists():
            continue
        checked_sources.append(f"{label}:{path}")
        for ex in load_training_split(path):
            nq = normalize_text(ex.question)
            na = normalize_text(ex.answer)
            if nq:
                split_questions.add(nq)
                q_toks = set(tokenize_words(ex.question))
                if q_toks:
                    split_token_sets.append(q_toks)
            if na:
                split_answers.add(na)

    leaked: list[str] = []
    reasons: dict[str, list[str]] = {}
    for case in cases:
        case_reasons: list[str] = []
        nq = normalize_text(case.question)
        if nq and nq in split_questions:
            case_reasons.append("question_exact")
        else:
            q_tokens = set(tokenize_words(case.question))
            if q_tokens:
                for t_tokens in split_token_sets:
                    union = len(q_tokens | t_tokens)
                    if union and (len(q_tokens & t_tokens) / union) >= jaccard_threshold:
                        case_reasons.append("question_near_duplicate")
                        break

        if not case.expected_abstention:
            na = normalize_text(case.expected_answer)
            ans_tokens = tokenize_words(case.expected_answer)
            is_nontrivial_ans = len(na) >= 8 or len(ans_tokens) >= 2
            if is_nontrivial_ans and na in split_answers:
                case_reasons.append("expected_answer_overlap")

        if case_reasons:
            leaked.append(case.id)
            reasons[case.id] = case_reasons

    return LeakageReport(
        train_path=str(train_jsonl) if train_jsonl is not None else "",
        checked_sources=checked_sources,
        leaked_case_ids=leaked,
        leakage_reasons=reasons,
    )


@dataclass(frozen=True)
class IndexedChunk:
    """Chunk with source doc metadata for retrieval baselines."""

    doc_id: str
    title: str
    text: str


def build_chunks_from_corpus(corpus_dir: Path) -> list[IndexedChunk]:
    """Load and chunk all supported files from `corpus_dir`."""
    docs: list[CorpusDocument] = load_corpus(corpus_dir)
    out: list[IndexedChunk] = []
    for doc in docs:
        for ch in chunk_document(doc):
            out.append(IndexedChunk(doc_id=doc.doc_id, title=doc.title, text=ch.content))
    return out


class BM25Retriever:
    """Lexical BM25 baseline over chunked corpus documents."""

    def __init__(self, chunks: list[IndexedChunk]) -> None:
        self._chunks = chunks
        self._bm25 = BM25Okapi([tokenize_words(c.text) for c in chunks]) if chunks else None

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        """Return top-k `(chunk_idx, score)` pairs."""
        if not self._chunks or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize_words(query))
        ranked = sorted(range(len(self._chunks)), key=lambda i: float(scores[i]), reverse=True)
        return [(i, float(scores[i])) for i in ranked[:top_k]]


class VectorRAGRetriever:
    """Deterministic L2-normalized TF-IDF + char-ngram dense vector RAG baseline."""

    def __init__(self, chunks: list[IndexedChunk], dim: int = 1024) -> None:
        self._chunks = chunks
        self._dim = dim
        self._idf: dict[str, float] = {}
        self._matrix = self._build_index(chunks)

    def _features(self, text: str) -> Counter[str]:
        words = tokenize_words(text)
        feats: Counter[str] = Counter(words)
        norm = normalize_text(text)
        for i in range(max(0, len(norm) - 3)):
            feats[f"c4:{norm[i : i + 4]}"] += 1
        return feats

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        feats = self._features(text)
        for tok, tf in feats.items():
            idf = self._idf.get(tok, 1.0)
            idx = zlib.crc32(tok.encode("utf-8")) % self._dim
            vec[idx] += float(tf) * idf
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def _build_index(self, chunks: list[IndexedChunk]) -> np.ndarray:
        if not chunks:
            return np.zeros((0, self._dim), dtype=np.float32)
        df: Counter[str] = Counter()
        for ch in chunks:
            for tok in self._features(ch.text):
                df[tok] += 1
        n_docs = len(chunks)
        self._idf = {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
        mat = np.stack([self._embed(ch.text) for ch in chunks], axis=0)
        return mat

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        """Return top-k `(chunk_idx, cosine_similarity)` pairs."""
        if not self._chunks:
            return []
        q_vec = self._embed(query)
        sims = self._matrix @ q_vec
        ranked = sorted(range(len(self._chunks)), key=lambda i: float(sims[i]), reverse=True)
        return [(i, float(sims[i])) for i in ranked[:top_k]]


class HybridRetriever:
    """Reciprocal Rank Fusion (RRF) combining BM25 and VectorRAG."""

    def __init__(
        self,
        bm25: BM25Retriever,
        vector: VectorRAGRetriever,
        rrf_k: int = 60,
        vector_threshold: float = 0.12,
    ) -> None:
        self._bm25 = bm25
        self._vector = vector
        self._rrf_k = rrf_k
        self._vector_threshold = vector_threshold

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[int, float]]:
        """Fuse BM25 and VectorRAG rankings via RRF."""
        b_res = [(i, s) for i, s in self._bm25.retrieve(query, top_k=max(top_k * 3, 10)) if s > 0.0]
        v_res = [
            (i, s)
            for i, s in self._vector.retrieve(query, top_k=max(top_k * 3, 10))
            if s >= self._vector_threshold
        ]
        rrf: dict[int, float] = {}
        for rank, (idx, _) in enumerate(b_res, 1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self._rrf_k + rank)
        for rank, (idx, _) in enumerate(v_res, 1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self._rrf_k + rank)
        ranked = sorted(rrf.items(), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]


def _is_abstention(text: str) -> bool:
    low = text.lower()
    return "not_in_corpus" in low or "i don't know" in low or "not present in the memory" in low


GradeMode = Literal["normalized", "exact"]
AnswerGrader = Callable[[EvalCase, str, bool], bool | Awaitable[bool]]
RAGGenerator = Callable[[str, list[IndexedChunk]], Awaitable[str]]

DEFAULT_RAG_SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Answer the question using ONLY the "
    "provided context snippets. If the context does not contain enough information to answer "
    "the question, respond with exactly 'NOT_IN_CORPUS'."
)


def default_answer_grader(
    case: EvalCase,
    pred_text: str,
    abstained: bool,
    mode: GradeMode = "normalized",
) -> bool:
    """Grade a single prediction independently of retrieval implementation."""
    if case.expected_abstention:
        return abstained
    if abstained:
        return False
    if mode == "exact":
        return pred_text.strip() == case.expected_answer.strip()
    norm_exp = normalize_text(case.expected_answer)
    norm_pred = normalize_text(pred_text)
    if not norm_exp:
        return False
    if norm_pred == norm_exp:
        return True
    return len(norm_exp) >= 4 and norm_exp in norm_pred


def make_openai_rag_runner(
    client: Any,
    model: str,
    system_prompt: str = DEFAULT_RAG_SYSTEM_PROMPT,
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> RAGGenerator:
    """Build a shared answering-model runner for BM25, VectorRAG, and HybridRAG."""

    async def _run(question: str, context_chunks: list[IndexedChunk]) -> str:
        if not context_chunks:
            return "NOT_IN_CORPUS"
        ctx = "\n\n".join(
            f"[{i + 1}] ({ch.title} / {ch.doc_id})\n{ch.text}"
            for i, ch in enumerate(context_chunks)
        )
        resp = await client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    return _run


async def _compute_metrics(
    method: str,
    cases: list[EvalCase],
    predictions: list[tuple[str, bool, float]],
    grader: AnswerGrader | None = None,
    grade_mode: GradeMode = "normalized",
) -> MethodMetrics:
    """Compute accuracy, Wilson CI, abstention P/R, hallucination rate, and latency."""
    n_total = len(cases)
    n_ans = sum(1 for c in cases if not c.expected_abstention)
    n_unans = n_total - n_ans

    hits = 0
    tp_abs = 0
    fp_abs = 0
    fn_abs = 0
    hallucinations = 0
    latencies: list[float] = []

    for case, (pred_text, abstained, lat_ms) in zip(cases, predictions):
        latencies.append(lat_ms)
        if case.expected_abstention:
            if abstained:
                hits += 1
                tp_abs += 1
            else:
                fn_abs += 1
                hallucinations += 1
        else:
            if abstained:
                fp_abs += 1
            else:
                if grader is not None:
                    res = grader(case, pred_text, abstained)
                    is_correct = await res if inspect.isawaitable(res) else bool(res)
                else:
                    is_correct = default_answer_grader(case, pred_text, abstained, mode=grade_mode)
                if is_correct:
                    hits += 1

    acc = round(hits / n_total, 4) if n_total else 0.0
    ci_low, ci_high = wilson_ci(hits, n_total)
    abs_prec = (
        round(tp_abs / (tp_abs + fp_abs), 4)
        if (tp_abs + fp_abs)
        else (0.0 if fn_abs > 0 else 1.0)
    )
    abs_rec = round(tp_abs / (tp_abs + fn_abs), 4) if (tp_abs + fn_abs) else 1.0
    hall_rate = round(hallucinations / n_unans, 4) if n_unans else 0.0

    mean_lat = round(float(np.mean(latencies)), 2) if latencies else 0.0
    p95_lat = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0

    return MethodMetrics(
        method=method,
        n_total=n_total,
        n_answerable=n_ans,
        n_unanswerable=n_unans,
        accuracy=acc,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        abstention_precision=abs_prec,
        abstention_recall=abs_rec,
        hallucination_rate=hall_rate,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
    )


def evaluate_retrieval_track(
    suite: EvalSuite,
    chunks: list[IndexedChunk],
    retrievers: dict[str, Any],
    top_k: int = 5,
) -> list[RetrievalMetrics]:
    """Track A: Evaluate pure retrieval quality (Recall@1/3/5, Precision@K, MRR, nDCG@K)."""
    answerable = [c for c in suite.cases if not c.expected_abstention]
    explicit_count = sum(1 for c in answerable if c.relevant_doc_ids)
    if not answerable or explicit_count == len(answerable):
        rel_source: Literal["explicit_doc_ids", "expected_answer_substring_fallback", "mixed"] = (
            "explicit_doc_ids"
        )
    elif explicit_count == 0:
        rel_source = "expected_answer_substring_fallback"
    else:
        rel_source = "mixed"

    eval_k = max(1, top_k)
    fetch_k = max(eval_k, 5)
    out: list[RetrievalMetrics] = []

    for name, retriever in retrievers.items():
        r1_sum = 0.0
        r3_sum = 0.0
        r5_sum = 0.0
        p_sum = 0.0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        latencies: list[float] = []

        for case in answerable:
            t0 = time.perf_counter()
            hits = retriever.retrieve(case.question, top_k=fetch_k)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            if case.relevant_doc_ids:
                rel_docs = set(case.relevant_doc_ids)
                # Deduplicate retrieved doc_ids in rank order for doc-level recall/MRR/nDCG
                seen_docs: list[str] = []
                for idx, _ in hits:
                    did = chunks[idx].doc_id
                    if did not in seen_docs:
                        seen_docs.append(did)
                rel_flags = [1.0 if did in rel_docs else 0.0 for did in seen_docs]
                total_rel = len(rel_docs)
            else:
                norm_ans = normalize_text(case.expected_answer)
                rel_flags = [
                    1.0 if (norm_ans and norm_ans in normalize_text(chunks[idx].text)) else 0.0
                    for idx, _ in hits
                ]
                total_rel = sum(
                    1
                    for ch in chunks
                    if norm_ans and norm_ans in normalize_text(ch.text)
                )

            if total_rel > 0:
                r1_sum += sum(rel_flags[:1]) / total_rel
                r3_sum += sum(rel_flags[:3]) / total_rel
                r5_sum += sum(rel_flags[:5]) / total_rel

            top_k_flags = rel_flags[:eval_k]
            p_sum += sum(top_k_flags) / eval_k

            rr = 0.0
            for rank_idx, flag in enumerate(rel_flags, 1):
                if flag > 0.0:
                    rr = 1.0 / rank_idx
                    break
            mrr_sum += rr

            dcg = sum(flag / math.log2(rank_idx + 1) for rank_idx, flag in enumerate(top_k_flags, 1))
            ideal_hits = min(total_rel, eval_k)
            idcg = sum(1.0 / math.log2(rank_idx + 1) for rank_idx in range(1, ideal_hits + 1))
            ndcg_sum += (dcg / idcg) if idcg > 0.0 else 0.0

        n = len(answerable)
        out.append(
            RetrievalMetrics(
                method=name,
                n_queries=n,
                k=eval_k,
                recall_at_1=round(r1_sum / n, 4) if n else 0.0,
                recall_at_3=round(r3_sum / n, 4) if n else 0.0,
                recall_at_5=round(r5_sum / n, 4) if n else 0.0,
                precision_at_k=round(p_sum / n, 4) if n else 0.0,
                mrr=round(mrr_sum / n, 4) if n else 0.0,
                ndcg_at_k=round(ndcg_sum / n, 4) if n else 0.0,
                mean_latency_ms=round(float(np.mean(latencies)), 2) if latencies else 0.0,
                p95_latency_ms=round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
                relevance_source=rel_source,
            )
        )
    return out


async def evaluate_qa_track(
    suite: EvalSuite,
    chunks: list[IndexedChunk],
    retrievers: dict[str, Any],
    rag_runner: RAGGenerator | None = None,
    engram_runner: Callable[[str], Awaitable[str]] | None = None,
    top_k: int = 3,
    vector_abstention_threshold: float = 0.12,
    grader: AnswerGrader | None = None,
    grade_mode: GradeMode = "normalized",
) -> list[MethodMetrics]:
    """Track B: End-to-end QA evaluation using a shared answering model for RAG baselines."""
    qa_results: list[MethodMetrics] = []

    for name, retriever in retrievers.items():
        preds: list[tuple[str, bool, float]] = []
        for case in suite.cases:
            t0 = time.perf_counter()
            hits = retriever.retrieve(case.question, top_k=top_k)
            if not hits:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                preds.append(("NOT_IN_CORPUS", True, lat_ms))
                continue

            top_score = hits[0][1]
            retrieval_abstained = (
                top_score < vector_abstention_threshold
                if name == "VectorRAG"
                else top_score <= 0.0
            )
            retrieved_chunks = [chunks[idx] for idx, _ in hits]
            if rag_runner is not None:
                if retrieval_abstained:
                    ans = "NOT_IN_CORPUS"
                else:
                    ans = await rag_runner(case.question, retrieved_chunks)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                preds.append((ans, _is_abstention(ans), lat_ms))
            else:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                combined = " ".join(ch.text for ch in retrieved_chunks)
                preds.append((combined, retrieval_abstained, lat_ms))

        qa_results.append(
            await _compute_metrics(name, suite.cases, preds, grader=grader, grade_mode=grade_mode)
        )

    if engram_runner is not None:
        engram_preds: list[tuple[str, bool, float]] = []
        for case in suite.cases:
            t0 = time.perf_counter()
            ans = await engram_runner(case.question)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            engram_preds.append((ans, _is_abstention(ans), lat_ms))
        qa_results.append(
            await _compute_metrics(
                "Engram (MeMo)", suite.cases, engram_preds, grader=grader, grade_mode=grade_mode
            )
        )

    return qa_results


async def run_comparative_benchmark(
    suite: EvalSuite,
    corpus_dir: Path,
    engram_runner: Callable[[str], Awaitable[str]] | None = None,
    rag_runner: RAGGenerator | None = None,
    train_jsonl: Path | None = None,
    valid_jsonl: Path | None = None,
    sync_jsonl_paths: list[Path] | None = None,
    top_k: int = 3,
    vector_abstention_threshold: float = 0.12,
    grader: AnswerGrader | None = None,
    grade_mode: GradeMode = "normalized",
) -> BenchmarkReport:
    """Run independent Track A (retrieval) and Track B (end-to-end QA) benchmarks."""
    chunks = build_chunks_from_corpus(corpus_dir)
    bm25 = BM25Retriever(chunks)
    vector = VectorRAGRetriever(chunks)
    hybrid = HybridRetriever(bm25, vector, vector_threshold=vector_abstention_threshold)
    retrievers = {"BM25": bm25, "VectorRAG": vector, "HybridRAG": hybrid}

    leakage = (
        check_benchmark_leakage(
            suite.cases,
            train_jsonl=train_jsonl,
            valid_jsonl=valid_jsonl,
            sync_jsonl_paths=sync_jsonl_paths,
        )
        if any(p is not None for p in (train_jsonl, valid_jsonl)) or sync_jsonl_paths
        else None
    )

    retrieval_results = evaluate_retrieval_track(suite, chunks, retrievers, top_k=max(top_k, 5))
    qa_results = await evaluate_qa_track(
        suite=suite,
        chunks=chunks,
        retrievers=retrievers,
        rag_runner=rag_runner,
        engram_runner=engram_runner,
        top_k=top_k,
        vector_abstention_threshold=vector_abstention_threshold,
        grader=grader,
        grade_mode=grade_mode,
    )

    notes = [
        "Track A evaluates pure chunk retrieval (BM25, VectorRAG, HybridRAG); Engram is excluded because parametric LoRA weights do not expose chunk rankings.",
        (
            "Track B feeds retrieved chunks from BM25, VectorRAG, and HybridRAG into the same answering model, system prompt, and token budget."
            if rag_runner is not None
            else "Track B ran RAG baselines without an answering LLM (retrieval-only chunk concatenation); pass rag_runner for end-to-end RAG vs. Engram comparison."
        ),
        "Engram uses parametric LoRA memory + 3-stage EM interrogation rather than non-parametric chunk prompting; architectural differences prevent a strictly identical comparison.",
    ]

    return BenchmarkReport(
        suite_name=suite.name,
        corpus_dir=str(corpus_dir),
        seed=suite.seed,
        leakage=leakage,
        retrieval_results=retrieval_results,
        qa_results=qa_results,
        results=qa_results,
        architectural_notes=notes,
    )
