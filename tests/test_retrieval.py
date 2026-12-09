"""Unit tests for production retrieval package (`src/engram/retrieval/`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from engram.retrieval import (
    CodeRetriever,
    IndexStore,
    dual_emit_tokens,
    parse_python_file_ast,
)


def test_dual_emit_tokens_preserves_identifiers_and_normalizes_prose() -> None:
    toks = dual_emit_tokens("RequestBodyLimitMiddleware uses tenant_id and compression KRN-8412-Q")
    # Exact identifiers preserved
    assert "requestbodylimitmiddleware" in toks
    assert "tenant_id" in toks
    assert "krn-8412-q" in toks
    # CamelCase and snake_case parts emitted
    assert "request" in toks
    assert "middleware" in toks
    assert "tenant" in toks
    # Prose morphological stem emitted
    assert "compress" in toks
    # Compressed also stems to compress
    assert "compress" in dual_emit_tokens("compressed SSTable blocks")


def test_static_ast_never_executes_and_handles_syntax_errors(tmp_path: Path) -> None:
    bad = tmp_path / "broken.py"
    bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
    assert parse_python_file_ast(bad, "broken.py").defined_symbols == []

    bomb = tmp_path / "no_exec.py"
    bomb.write_text(
        "raise RuntimeError('MUST NOT EXECUTE')\n"
        "def safe_symbol():\n    return 1\n",
        encoding="utf-8",
    )
    summary = parse_python_file_ast(bomb, "no_exec.py")
    assert "safe_symbol" in summary.defined_symbols


def test_index_store_crash_safe_and_conservative_sync(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "alpha.py").write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")
    (corpus / "beta.py").write_text("from .alpha import alpha_fn as fn_alias\n", encoding="utf-8")
    (corpus / "dup_a.py").write_text("SHARED = 'identical'\n", encoding="utf-8")
    (corpus / "dup_b.py").write_text("SHARED = 'identical'\n", encoding="utf-8")

    store = IndexStore(tmp_path / "index")
    loaded1, stat1 = store.build_or_sync(corpus)
    assert stat1.added == 4
    assert stat1.total_files == 4
    gen1 = loaded1.generation_id

    # Simulate crashed staging write: uncommitted staging dir must not corrupt load()
    crashed_staging = (tmp_path / "index" / "generations" / ".staging_deadbeef")
    crashed_staging.mkdir(parents=True)
    (crashed_staging / "manifest.json").write_text("{corrupt json", encoding="utf-8")
    assert store.load().generation_id == gen1

    # Sync: modify alpha, unique-rename beta -> beta_moved, delete dup_a & add dup_c (same content as dup_b!)
    (corpus / "alpha.py").write_text("def alpha_fn():\n    return 42\n", encoding="utf-8")
    (corpus / "beta.py").rename(corpus / "beta_moved.py")
    (corpus / "dup_a.py").unlink()
    (corpus / "dup_c.py").write_text("SHARED = 'identical'\n", encoding="utf-8")

    loaded2, stat2 = store.build_or_sync(corpus)
    assert loaded2.generation_id != gen1
    assert stat2.unchanged == 1  # dup_b.py
    assert stat2.modified == 1  # alpha.py
    assert stat2.renamed == 1  # beta.py -> beta_moved.py (unique hash)
    assert stat2.deleted == 1  # dup_a.py (not guessed as rename due to duplicate content!)
    assert stat2.added == 1  # dup_c.py
    assert not crashed_staging.exists()

    reloaded = store.load()
    assert len(reloaded.chunks) == len(loaded2.chunks)
    assert "beta_moved.py" in reloaded.manifest.files
    assert "beta.py" not in reloaded.manifest.files


def test_code_retriever_resolves_imports_methods_and_abstains(tmp_path: Path) -> None:
    corpus = tmp_path / "repo"
    (corpus / "pkg").mkdir(parents=True)
    (corpus / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (corpus / "pkg" / "core.py").write_text(
        "class WorkerPool:\n"
        "    def dispatch_task(self):\n"
        "        return 'ok'\n",
        encoding="utf-8",
    )
    (corpus / "pkg" / "entry.py").write_text(
        "from .core import WorkerPool as Pool\n"
        "def run_entry():\n"
        "    return Pool().dispatch_task()\n",
        encoding="utf-8",
    )
    # Add filler files so top-k isn't trivial
    for i in range(10):
        (corpus / "pkg" / f"extra_{i}.py").write_text(
            f"def helper_{i}():\n    return {i}\n", encoding="utf-8"
        )

    store = IndexStore(tmp_path / "idx")
    loaded, _ = store.build_or_sync(corpus)
    retriever = CodeRetriever.from_loaded_index(loaded, max_inject=2, abstention_bm25_threshold=1.0)

    res = retriever.search("How does WorkerPool.dispatch_task work?", top_k=5)
    core_doc_id = loaded.manifest.files["pkg/core.py"].doc_id
    assert any(h.doc_id == core_doc_id for h in res.hits)
    assert res.bm25_raw_top1 > 1.0
    assert res.abstention_recommended is False

    no_gold = retriever.search("Where is KubernetesKafkaTelemetryExporter defined?", top_k=5)
    assert no_gold.bm25_raw_top1 == 0.0
    assert no_gold.abstention_recommended is True


def test_crb04_parity_when_frozen_corpus_present(tmp_path: Path) -> None:
    crb4_corpus = Path("experiments/crb04/corpus")
    crb4_queries = Path("experiments/crb04/queries.json")
    if not crb4_corpus.exists() or not crb4_queries.exists():
        pytest.skip("CRB-04 local frozen corpus not present")

    store = IndexStore(tmp_path / "crb4_idx")
    loaded, _ = store.build_or_sync(crb4_corpus, chunk_size_chars=1000, overlap_chars=100)
    retriever = CodeRetriever.from_loaded_index(loaded, max_inject=2)
    raw_cases = json.loads(crb4_queries.read_text(encoding="utf-8"))["cases"]
    pos_cases = [c for c in raw_cases if not c.get("expected_abstention", False)]

    r5 = r8 = 0
    for c in pos_cases:
        hits = retriever.retrieve(c["question"], top_k=8)
        rel = set(c["relevant_doc_ids"])
        seen_docs: list[str] = []
        for idx, _ in hits:
            d = loaded.chunks[idx].doc_id
            if d not in seen_docs:
                seen_docs.append(d)
        if any(d in rel for d in seen_docs[:5]):
            r5 += 1
        if any(d in rel for d in seen_docs[:8]):
            r8 += 1

    assert r8 / len(pos_cases) == pytest.approx(0.975, abs=0.01)
    assert r5 / len(pos_cases) >= 0.90
    shutil.rmtree(tmp_path / "crb4_idx", ignore_errors=True)
