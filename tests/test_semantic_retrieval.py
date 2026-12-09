"""Tests for Milestone 2: optional BGE-small ONNX semantic retrieval and 3-way RRF."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from engram.evals.framework import IndexedChunk
from engram.retrieval import (
    CodeRetriever,
    IndexStore,
    OnnxBgeEncoder,
    SemanticDependencyError,
    SemanticModelError,
)
from engram.retrieval.semantic import DEFAULT_SEMANTIC_DIM, QUERY_INSTRUCTION_PREFIX


class _StubSemanticEncoder:
    """Deterministic lightweight stub implementing `SemanticEncoder` without ONNX."""

    def __init__(
        self,
        model_id: str = "stub/bge-small",
        max_len: int = 256,
        embedding_dim: int = 8,
        keyword_dims: dict[str, int] | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.keyword_dims = keyword_dims or {}
        self.encoded_batches: list[list[str]] = []
        self.unloaded = False

    def _vec_for(self, text: str) -> np.ndarray:
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        lowered = text.lower()
        for kw, dim in self.keyword_dims.items():
            if kw.lower() in lowered:
                vec[dim % self.embedding_dim] += 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[0] = 0.1
        vec /= max(float(np.linalg.norm(vec)), 1e-8)
        return vec

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        self.encoded_batches.append(list(texts))
        return np.vstack([self._vec_for(t) for t in texts]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._vec_for(query)

    def unload(self) -> None:
        self.unloaded = True


def test_disabled_mode_does_not_import_onnx_or_tokenizers(tmp_path: Path) -> None:
    """Default retrieval must never import onnxruntime or tokenizers."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "worker.py").write_text(
        "class WorkerPool:\n    def dispatch_task(self, job_id: str) -> str:\n        return job_id\n",
        encoding="utf-8",
    )

    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from engram.retrieval import CodeRetriever, IndexStore, OnnxBgeEncoder\n"
        f"store = IndexStore(Path({str(tmp_path / 'idx')!r}))\n"
        f"loaded, _ = store.build_or_sync(Path({str(corpus)!r}))\n"
        "ret = CodeRetriever.from_loaded_index(loaded)\n"
        "res = ret.search('WorkerPool.dispatch_task', top_k=4)\n"
        "enc = OnnxBgeEncoder()\n"
        "assert not enc.is_loaded\n"
        "assert res.hits\n"
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime should not be imported'\n"
        "assert 'tokenizers' not in sys.modules, 'tokenizers should not be imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_missing_optional_dependencies_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing onnxruntime/tokenizers should raise SemanticDependencyError on encode."""
    enc = OnnxBgeEncoder()
    assert not enc.is_loaded

    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name in {"onnxruntime", "tokenizers"}:
            raise ImportError(f"No module named '{name}'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    with pytest.raises(SemanticDependencyError, match=r"engram-lm\[semantic\]"):
        enc.encode_texts(["hello world"])
    assert not enc.is_loaded


def test_missing_offline_model_files_raises_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing local model_dir or offline HF cache should raise SemanticModelError."""
    enc_dir = OnnxBgeEncoder(model_dir=tmp_path / "missing_model")
    real_import = importlib.import_module

    def _mock_runtime(name: str, package: str | None = None) -> Any:
        if name in {"onnxruntime", "tokenizers"}:
            return SimpleNamespace()
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_runtime)
    with pytest.raises(SemanticModelError, match="Missing BGE ONNX model files"):
        enc_dir.encode_texts(["hello"])

    fake_hf = SimpleNamespace(
        hf_hub_download=lambda *args, **kwargs: (_ for _ in ()).throw(
            FileNotFoundError("not in local cache")
        )
    )

    def _mock_hf(name: str, package: str | None = None) -> Any:
        if name == "huggingface_hub":
            return fake_hf
        return _mock_runtime(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_hf)
    enc_hf = OnnxBgeEncoder(local_files_only=True)
    with pytest.raises(SemanticModelError, match="local_files_only=True"):
        enc_hf.encode_query("find auth handler")


def test_lazy_offline_onnx_loading_normalization_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mocked ONNX Runtime loading, CLS normalization, query prefix, and unload."""
    model_dir = tmp_path / "bge_local"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "onnx" / "model.onnx").write_bytes(b"fake-onnx")

    recorded: dict[str, Any] = {}

    class _FakeTokenizer:
        def enable_padding(self, **kwargs: Any) -> None:
            recorded["padding"] = kwargs

        def enable_truncation(self, **kwargs: Any) -> None:
            recorded["truncation"] = kwargs

        def encode_batch(self, texts: list[str]) -> list[SimpleNamespace]:
            recorded.setdefault("encoded_texts", []).append(list(texts))
            return [SimpleNamespace(ids=[101, 102], attention_mask=[1, 1]) for _ in texts]

    class _FakeSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(name="input_ids"),
                SimpleNamespace(name="attention_mask"),
                SimpleNamespace(name="token_type_ids"),
            ]

        def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            recorded["feeds"] = feeds
            bsz = feeds["input_ids"].shape[0]
            out = np.zeros((bsz, 2, DEFAULT_SEMANTIC_DIM), dtype=np.float32)
            out[:, 0, 0] = 3.0
            out[:, 0, 1] = 4.0
            return [out]

    fake_ort = SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(intra_op_num_threads=0),
        InferenceSession=lambda path, opts, providers: (
            recorded.update({"model_path": path, "providers": providers, "threads": opts.intra_op_num_threads})
            or _FakeSession()
        ),
    )
    fake_tok_mod = SimpleNamespace(
        Tokenizer=SimpleNamespace(from_file=lambda p: recorded.update({"tok_path": p}) or _FakeTokenizer())
    )
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "onnxruntime":
            return fake_ort
        if name == "tokenizers":
            return fake_tok_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    enc = OnnxBgeEncoder(model_dir=model_dir, batch_size=2, max_len=256)
    assert not enc.is_loaded

    vecs = enc.encode_texts(["passage one", "passage two", "passage three"])
    assert enc.is_loaded
    assert vecs.shape == (3, DEFAULT_SEMANTIC_DIM)
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert np.allclose(vecs[0, :2], [0.6, 0.8], atol=1e-5)
    assert recorded["providers"] == ["CPUExecutionProvider"]
    assert recorded["threads"] == 4
    assert "token_type_ids" in recorded["feeds"]

    q_vec = enc.encode_query("my query")
    assert q_vec.shape == (DEFAULT_SEMANTIC_DIM,)
    assert recorded["encoded_texts"][-1] == [f"{QUERY_INSTRUCTION_PREFIX}my query"]

    enc.unload()
    assert not enc.is_loaded


def test_three_way_rrf_improves_nl_while_preserving_ast_and_abstention(tmp_path: Path) -> None:
    """3-way RRF should lift semantic hits while preserving AST injection and BM25 abstention."""
    corpus = tmp_path / "repo"
    corpus.mkdir()
    (corpus / "entry.py").write_text(
        "from helpers import exact_token_parser\n\n"
        "def run_pipeline(raw: str) -> dict:\n"
        "    return exact_token_parser(raw)\n",
        encoding="utf-8",
    )
    (corpus / "helpers.py").write_text(
        "def exact_token_parser(raw: str) -> dict:\n"
        "    return {'len': len(raw)}\n",
        encoding="utf-8",
    )
    (corpus / "auth_guard.py").write_text(
        "def verify_bearer_credentials(header_value: str) -> bool:\n"
        "    return header_value.startswith('Bearer ')\n",
        encoding="utf-8",
    )
    (corpus / "noise_a.py").write_text("def unrelated_math(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    (corpus / "noise_b.py").write_text("def unrelated_io(path: str) -> str:\n    return path\n", encoding="utf-8")

    store = IndexStore(tmp_path / "idx")
    loaded, _ = store.build_or_sync(corpus)

    stub = _StubSemanticEncoder(
        keyword_dims={
            "verify_bearer_credentials": 1,
            "authenticate user session": 1,
        }
    )

    default_ret = CodeRetriever.from_loaded_index(loaded)
    sem_ret = CodeRetriever.from_loaded_index(loaded, semantic_encoder=stub, store=store)
    assert not default_ret.semantic_enabled
    assert sem_ret.semantic_enabled

    # 1. NL query with zero lexical overlap: semantic 3-way RRF lifts auth_guard into top_k
    nl_q = "authenticate user session"
    res_def = default_ret.search(nl_q, top_k=2)
    res_sem = sem_ret.search(nl_q, top_k=2)
    assert res_def.hits[0].title != "auth_guard"
    assert any(h.title == "auth_guard" for h in res_sem.hits)
    assert res_sem.bm25_raw_top1 == res_def.bm25_raw_top1 == 0.0
    assert res_sem.abstention_recommended is True

    # 2. Symbol / import-edge query still preserves SymbolTargetedAST injection
    sym_res = sem_ret.search("run_pipeline exact_token_parser", top_k=2)
    assert any(h.title == "helpers" for h in sym_res.hits)

    # 3. Unknown query keeps bm25_raw abstention even if semantic vector matches
    nogold_res = sem_ret.search("authenticate user session", top_k=3)
    assert nogold_res.abstention_recommended is True


def test_persistent_semantic_cache_reuse_incremental_sync_and_invalidation(tmp_path: Path) -> None:
    """Verify persistent cache reuse, rename/edit incremental encoding, and stale/incompatible safety."""
    corpus = tmp_path / "repo"
    corpus.mkdir()
    (corpus / "alpha.py").write_text("def alpha_fn():\n    return 'alpha_signal'\n", encoding="utf-8")
    (corpus / "beta.py").write_text("def beta_fn():\n    return 'beta_signal'\n", encoding="utf-8")
    (corpus / "gamma.py").write_text("def gamma_fn():\n    return 'gamma_signal'\n", encoding="utf-8")

    store = IndexStore(tmp_path / "idx")
    enc = _StubSemanticEncoder(keyword_dims={"alpha_signal": 1, "beta_signal": 2, "gamma_signal": 3})

    loaded1, _ = store.build_or_sync(corpus, semantic_encoder=enc)
    assert len(enc.encoded_batches) == 1
    assert len(enc.encoded_batches[0]) == 3

    # Reload from disk: full cache hit -> 0 encodings
    enc.encoded_batches.clear()
    loaded_reloaded = store.load()
    mat2, stats2 = store.sync_semantic(loaded_reloaded, enc)
    assert stats2.cache_hit is True
    assert stats2.reused == 3
    assert stats2.encoded == 0
    assert mat2.shape == (3, enc.embedding_dim)
    assert enc.encoded_batches == []

    # Mutate corpus: edit alpha, delete beta, rename gamma -> gamma_renamed, add delta
    (corpus / "alpha.py").write_text("def alpha_fn():\n    return 'alpha_v2'\n", encoding="utf-8")
    (corpus / "beta.py").unlink()
    (corpus / "gamma.py").rename(corpus / "gamma_renamed.py")
    (corpus / "delta.py").write_text("def delta_fn():\n    return 'delta_signal'\n", encoding="utf-8")

    loaded2, sync_sum = store.build_or_sync(corpus, semantic_encoder=enc)
    assert sync_sum.renamed == 1
    # Only alpha_v2 and delta_signal should be encoded; gamma_renamed reused by content hash!
    assert len(enc.encoded_batches) == 1
    assert len(enc.encoded_batches[0]) == 2
    assert store.load_semantic_embeddings(loaded2, model_id=enc.model_id, max_len=enc.max_len, embedding_dim=enc.embedding_dim) is not None

    # Incompatible model_id / max_len / embedding_dim must be rejected safely
    assert store.load_semantic_embeddings(loaded2, model_id="other/model", max_len=256, embedding_dim=enc.embedding_dim) is None
    assert store.load_semantic_embeddings(loaded2, model_id=enc.model_id, max_len=128, embedding_dim=enc.embedding_dim) is None
    assert store.load_semantic_embeddings(loaded2, model_id=enc.model_id, max_len=256, embedding_dim=384) is None

    # Corrupt / stale cache handling
    gen_dir = tmp_path / "idx" / "generations" / loaded2.generation_id
    meta_path = gen_dir / "semantic_meta.json"
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_obj["chunk_hashes"][0] = "stale-hash"
    meta_path.write_text(json.dumps(meta_obj), encoding="utf-8")
    assert store.load_semantic_embeddings(loaded2, model_id=enc.model_id, max_len=enc.max_len, embedding_dim=enc.embedding_dim) is None

    # sync_semantic recovers from stale/corrupt cache cleanly
    enc.encoded_batches.clear()
    repaired_mat, repair_stats = store.sync_semantic(loaded2, enc)
    assert repaired_mat.shape == (3, enc.embedding_dim)
    assert repair_stats.encoded == 1  # only the 1 stale chunk hash re-encoded!

    # Direct CodeRetriever shape guard
    with pytest.raises(ValueError, match="Incompatible semantic_matrix"):
        CodeRetriever(
            [IndexedChunk(doc_id="d1", title="t", text="body")],
            semantic_encoder=enc,
            semantic_matrix=np.zeros((2, enc.embedding_dim), dtype=np.float32),
        )


def test_real_bge_small_offline_when_cached(tmp_path: Path) -> None:
    """Optional offline integration test when BAAI/bge-small-en-v1.5 and onnxruntime are cached."""
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
        from huggingface_hub import hf_hub_download

        hf_hub_download("BAAI/bge-small-en-v1.5", "tokenizer.json", local_files_only=True)
        hf_hub_download("BAAI/bge-small-en-v1.5", "onnx/model.onnx", local_files_only=True)
    except Exception:
        pytest.skip("BAAI/bge-small-en-v1.5 or onnxruntime not cached locally")

    os.environ["HF_HUB_OFFLINE"] = "1"
    corpus = tmp_path / "repo"
    corpus.mkdir()
    (corpus / "auth.py").write_text(
        "def authenticate_bearer_token(token: str) -> bool:\n    return bool(token)\n",
        encoding="utf-8",
    )
    (corpus / "math_ops.py").write_text(
        "def compute_moving_average(values: list[float]) -> float:\n    return sum(values) / len(values)\n",
        encoding="utf-8",
    )

    store = IndexStore(tmp_path / "idx")
    enc = OnnxBgeEncoder(local_files_only=True)
    loaded, _ = store.build_or_sync(corpus, semantic_encoder=enc)
    ret = CodeRetriever.from_loaded_index(loaded, semantic_encoder=enc, store=store)
    res = ret.search("validate user login credential", top_k=2)
    assert res.hits[0].title == "auth"
    assert enc.is_loaded
    ret.unload_semantic()
    assert not enc.is_loaded
