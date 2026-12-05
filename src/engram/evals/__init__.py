"""Evaluation benchmarks for engram-lm."""

from engram.evals.framework import (
    BenchmarkReport,
    BM25Retriever,
    EvalCase,
    EvalSuite,
    HybridRetriever,
    LeakageReport,
    MethodMetrics,
    RetrievalMetrics,
    VectorRAGRetriever,
    check_benchmark_leakage,
    default_answer_grader,
    evaluate_qa_track,
    evaluate_retrieval_track,
    make_openai_rag_runner,
    run_comparative_benchmark,
)
from engram.evals.noise_benchmark import (
    DEFAULT_BENCHMARK_CASES,
    REAL_CORPUS_BENCHMARK_CASES,
    BenchmarkCase,
    BenchmarkSummary,
    run_noise_benchmark,
)

__all__ = [
    "BM25Retriever",
    "BenchmarkCase",
    "BenchmarkReport",
    "BenchmarkSummary",
    "DEFAULT_BENCHMARK_CASES",
    "EvalCase",
    "EvalSuite",
    "HybridRetriever",
    "LeakageReport",
    "MethodMetrics",
    "REAL_CORPUS_BENCHMARK_CASES",
    "RetrievalMetrics",
    "VectorRAGRetriever",
    "check_benchmark_leakage",
    "default_answer_grader",
    "evaluate_qa_track",
    "evaluate_retrieval_track",
    "make_openai_rag_runner",
    "run_comparative_benchmark",
    "run_noise_benchmark",
]
