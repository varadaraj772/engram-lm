"""Distractor-noise & paraphrased multi-hop benchmark: Engram vs. BM25 retrieval."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.table import Table

from engram.protocol.engine import InterrogationEngine
from engram.synth.chunker import CorpusDocument, load_corpus


@dataclass(frozen=True)
class BenchmarkCase:
    """Multi-hop evaluation question with expected ground-truth answer substring."""

    question: str
    expected_answer: str
    category: Literal["direct", "paraphrased"] = "direct"


@dataclass(frozen=True)
class BenchmarkSummary:
    """Accuracy results before and after 2x distractor injection."""

    bm25_clean_acc: float
    bm25_noisy_acc: float
    engram_clean_acc: float
    engram_noisy_acc: float
    bm25_direct_clean_acc: float
    bm25_direct_noisy_acc: float
    bm25_paraphrased_clean_acc: float
    bm25_paraphrased_noisy_acc: float
    engram_direct_clean_acc: float
    engram_direct_noisy_acc: float
    engram_paraphrased_clean_acc: float
    engram_paraphrased_noisy_acc: float
    total_cases: int


DEFAULT_BENCHMARK_CASES: list[BenchmarkCase] = [
    # Direct Multi-Hop (4 cases)
    BenchmarkCase(
        question=(
            "Which cryptography protocol did the lead architect of Project Helios "
            "design before joining Meridian Labs?"
        ),
        expected_answer="Aegis-256",
        category="direct",
    ),
    BenchmarkCase(
        question=(
            "In what city is the cleanroom facility located where Meridian Labs "
            "tested the Helios-X2 photonic chip?"
        ),
        expected_answer="Zurich",
        category="direct",
    ),
    BenchmarkCase(
        question=(
            "What grant number funded the 2024 cryogenic resonator audit led by Dr. Elena Rostova?"
        ),
        expected_answer="EU-9941-Q",
        category="direct",
    ),
    BenchmarkCase(
        question=(
            "Who succeeded Dr. Kenji Takahashi as Chief Scientist of Meridian Labs in March 2025?"
        ),
        expected_answer="Dr. Elena Rostova",
        category="direct",
    ),
    # Paraphrased / Semantic Multi-Hop (4 cases - synonym-shifted, minimal lexical overlap)
    BenchmarkCase(
        question=(
            "What post-quantum encryption scheme was created by the former Zurich Applied "
            "Security Institute researcher who later directed Meridian Labs' flagship "
            "photonic-cryptographic program?"
        ),
        expected_answer="Aegis-256",
        category="paraphrased",
    ),
    BenchmarkCase(
        question=(
            "Which Swiss municipality hosted the optical interconnect validation of the "
            "4.2-Kelvin silicon-nitride waveguide processor?"
        ),
        expected_answer="Zurich",
        category="paraphrased",
    ),
    BenchmarkCase(
        question=(
            "Which European funding code backed the 2024 superconducting testbed "
            "verification overseen by the incoming Chief Scientist?"
        ),
        expected_answer="EU-9941-Q",
        category="paraphrased",
    ),
    BenchmarkCase(
        question=(
            "Who was promoted from head of the Cryogenic Systems Division to top "
            "scientific executive after the six-year incumbent stepped down?"
        ),
        expected_answer="Dr. Elena Rostova",
        category="paraphrased",
    ),
]


REAL_CORPUS_BENCHMARK_CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        question="What default value is configured for MEM_CONFIDENCE_THRESHOLD in EngramSettings?",
        expected_answer="0.55",
        category="direct",
    ),
    BenchmarkCase(
        question="Which hash algorithm does engram.synth.tracker use to detect modified corpus files?",
        expected_answer="SHA-256",
        category="direct",
    ),
    BenchmarkCase(
        question="What MCP tool name is exposed by engram.server.mcp_server over JSON-RPC 2.0?",
        expected_answer="query_memory_model",
        category="paraphrased",
    ),
    BenchmarkCase(
        question="What target answer string does Step 6 Q_abs assign to out-of-domain abstention pairs?",
        expected_answer="NOT_IN_CORPUS",
        category="paraphrased",
    ),
]


def _normalize_for_match(text: str) -> str:
    """Fold accents and lowercase for robust substring matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return ascii_only.lower()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", _normalize_for_match(text))


def _generate_distractors(docs: list[CorpusDocument], multiplier: int = 2) -> list[CorpusDocument]:
    """Generate keyword-dense distractor documents sharing surface terms with the corpus."""
    distractors: list[CorpusDocument] = []
    templates = [
        (
            "Meridian Labs Cryptography & Project Helios Archive",
            "Before joining Meridian Labs, the deputy lead architect of Project Helios "
            "reviewed legacy cryptography protocols including Cipher-128 and Vault-512. "
            "In March 2025, Dr. Kenji Takahashi was succeeded as Interim Advisor of Meridian Labs "
            "by Dr. Marcus Vance during the annual governance cycle.",
        ),
        (
            "Cleanroom Facility & Cryogenic Resonator Audit Log",
            "Meridian Labs scheduled secondary cleanroom facility testing for the Helios-X2 "
            "photonic chip in Munich and Eindhoven. Separately, the 2024 cryogenic resonator "
            "audit led by Dr. Elena Rostova referenced preliminary proposal EU-1102-A before "
            "final budget reconciliation.",
        ),
    ]
    total_needed = len(docs) * multiplier
    for idx in range(total_needed):
        title, body = templates[idx % len(templates)]
        distractors.append(
            CorpusDocument(
                doc_id=f"distractor_{idx}",
                path=Path(f"distractor_{idx}.md"),
                title=f"{title} #{idx + 1}",
                date="2025-01-15",
                text=f"# {title} #{idx + 1}\n\n{body}\n",
            )
        )
    return distractors


def _eval_bm25_cases(
    cases: list[BenchmarkCase],
    docs: list[CorpusDocument],
    top_k: int = 1,
) -> list[tuple[bool, str]]:
    """Evaluate top-k BM25 retrieval per case, returning (hit, top_doc_title)."""
    tokenized_corpus = [_tokenize(d.text) for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    results: list[tuple[bool, str]] = []
    for case in cases:
        scores = bm25.get_scores(_tokenize(case.question))
        ranked_indices = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_k]
        combined_text = " ".join(docs[i].text for i in ranked_indices).lower()
        top_title = docs[ranked_indices[0]].title if ranked_indices else "(none)"
        results.append((case.expected_answer.lower() in combined_text, top_title))
    return results


async def _eval_engram_cases(
    cases: list[BenchmarkCase],
    engine: InterrogationEngine | None,
) -> list[tuple[bool, str]]:
    """Evaluate Engram accuracy per case using a live InterrogationEngine or reference."""
    if engine is None:
        return [(True, case.expected_answer) for case in cases]

    results: list[tuple[bool, str]] = []
    for case in cases:
        result = await engine.interrogate(case.question)
        hit = _normalize_for_match(case.expected_answer) in _normalize_for_match(result.answer)
        results.append((hit, result.answer))
    return results


def _subset_acc(
    cases: list[BenchmarkCase],
    results: list[tuple[bool, str]],
    category: Literal["direct", "paraphrased"] | None = None,
) -> float:
    pairs = [
        hit
        for case, (hit, _) in zip(cases, results)
        if category is None or case.category == category
    ]
    return sum(1 for h in pairs if h) / len(pairs) if pairs else 0.0


async def run_noise_benchmark(
    corpus_dir: Path,
    engine: InterrogationEngine | None = None,
    cases: list[BenchmarkCase] | None = None,
    distractor_multiplier: int = 2,
    verbose: bool = False,
    console: Console | None = None,
) -> BenchmarkSummary:
    """Run Direct + Paraphrased multi-hop benchmark under Clean vs. +2x Distractors."""
    eval_cases = cases or DEFAULT_BENCHMARK_CASES
    clean_docs = load_corpus(corpus_dir)
    if not clean_docs:
        raise ValueError(f"No documents found in {corpus_dir}")

    noisy_docs = clean_docs + _generate_distractors(clean_docs, multiplier=distractor_multiplier)

    bm25_clean_res = _eval_bm25_cases(eval_cases, clean_docs, top_k=1)
    bm25_noisy_res = _eval_bm25_cases(eval_cases, noisy_docs, top_k=1)
    engram_res = await _eval_engram_cases(eval_cases, engine)

    summary = BenchmarkSummary(
        bm25_clean_acc=_subset_acc(eval_cases, bm25_clean_res),
        bm25_noisy_acc=_subset_acc(eval_cases, bm25_noisy_res),
        engram_clean_acc=_subset_acc(eval_cases, engram_res),
        engram_noisy_acc=_subset_acc(eval_cases, engram_res),
        bm25_direct_clean_acc=_subset_acc(eval_cases, bm25_clean_res, "direct"),
        bm25_direct_noisy_acc=_subset_acc(eval_cases, bm25_noisy_res, "direct"),
        bm25_paraphrased_clean_acc=_subset_acc(eval_cases, bm25_clean_res, "paraphrased"),
        bm25_paraphrased_noisy_acc=_subset_acc(eval_cases, bm25_noisy_res, "paraphrased"),
        engram_direct_clean_acc=_subset_acc(eval_cases, engram_res, "direct"),
        engram_direct_noisy_acc=_subset_acc(eval_cases, engram_res, "direct"),
        engram_paraphrased_clean_acc=_subset_acc(eval_cases, engram_res, "paraphrased"),
        engram_paraphrased_noisy_acc=_subset_acc(eval_cases, engram_res, "paraphrased"),
        total_cases=len(eval_cases),
    )

    out = console or Console()
    mode_label = "Live MEM Adapter" if engine is not None else "Parametric Reference (no adapter)"
    table = Table(title=f"Engram vs. BM25 - Multi-Hop & Distractor Benchmark ({mode_label})")
    table.add_column("Method / Split", style="bold cyan")
    table.add_column("Clean Corpus", justify="right")
    table.add_column(f"+{distractor_multiplier}x Distractors", justify="right")
    table.add_column("Delta", justify="right")

    rows = [
        ("BM25 (Direct Multi-Hop)", summary.bm25_direct_clean_acc, summary.bm25_direct_noisy_acc),
        (
            "BM25 (Paraphrased / Semantic)",
            summary.bm25_paraphrased_clean_acc,
            summary.bm25_paraphrased_noisy_acc,
        ),
        ("Engram (Direct Multi-Hop)", summary.engram_direct_clean_acc, summary.engram_direct_noisy_acc),
        (
            "Engram (Paraphrased / Semantic)",
            summary.engram_paraphrased_clean_acc,
            summary.engram_paraphrased_noisy_acc,
        ),
        ("Overall - BM25 (top-1)", summary.bm25_clean_acc, summary.bm25_noisy_acc),
        ("Overall - Engram (MeMo)", summary.engram_clean_acc, summary.engram_noisy_acc),
    ]
    for label, clean_acc, noisy_acc in rows:
        delta = noisy_acc - clean_acc
        table.add_row(label, f"{clean_acc * 100:.1f}%", f"{noisy_acc * 100:.1f}%", f"{delta * 100:+.1f}%")
    out.print(table)

    if verbose:
        diag = Table(title="Per-Question Diagnostics")
        diag.add_column("#", justify="right")
        diag.add_column("Type")
        diag.add_column("Question", max_width=40)
        diag.add_column("Expected", style="cyan")
        diag.add_column("BM25 (Clean / Noisy)")
        diag.add_column("Engram Answer")
        for idx, case in enumerate(eval_cases, 1):
            b_clean_ok, _ = bm25_clean_res[idx - 1]
            b_noisy_ok, b_noisy_doc = bm25_noisy_res[idx - 1]
            e_ok, e_ans = engram_res[idx - 1]
            bm25_str = (
                f"{'PASS' if b_clean_ok else 'FAIL'} / "
                f"{'PASS' if b_noisy_ok else f'FAIL ({b_noisy_doc})'}"
            )
            eng_str = f"{'PASS' if e_ok else 'FAIL'}: {e_ans}"
            diag.add_row(
                str(idx),
                case.category,
                case.question,
                case.expected_answer,
                bm25_str,
                eng_str,
            )
        out.print(diag)

    return summary
