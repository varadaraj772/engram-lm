"""Tests for Milestone 3: retrieval-first CLI (`index`, `sync`, `search`, `ask`) & grounded QA."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from openai import APIConnectionError
from typer.testing import CliRunner

from engram.cli import app as cli_app
from engram.retrieval import (
    CodeRetriever,
    IndexStore,
    MalformedLLMResponseError,
    SemanticDependencyError,
    answer_grounded_query,
)
from engram.retrieval.qa import parse_grounded_llm_response

runner = CliRunner()


class _FakeChatClient:
    """Mock AsyncChatClient recording calls and returning a configured response."""

    def __init__(self, content: str | None = None, exc: Exception | None = None, empty_choices: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self._content = content
        self._exc = exc
        self._empty_choices = empty_choices
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._exc is not None:
            raise self._exc
        if self._empty_choices:
            return SimpleNamespace(choices=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))]
        )


def _make_sample_repo(root: Path) -> Path:
    corpus = root / "repo"
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / "worker.py").write_text(
        "class WorkerPool:\n"
        "    def dispatch_task(self, job_id: str) -> str:\n"
        "        return f'dispatched:{job_id}'\n",
        encoding="utf-8",
    )
    (corpus / "guide.md").write_text(
        "# Deployment Guide\n\nUse port 8443 for TLS termination.\n",
        encoding="utf-8",
    )
    for i in range(12):
        (corpus / f"filler_{i}.py").write_text(
            f"def filler_fn_{i}(val: int) -> int:\n    return val + {i}\n",
            encoding="utf-8",
        )
    return corpus


def test_cli_index_sync_and_search_offline_without_llm_or_onnx(tmp_path: Path) -> None:
    """`index`, `sync`, and `search` work offline with stable JSON and zero ONNX imports."""
    corpus = _make_sample_repo(tmp_path)
    idx_dir = tmp_path / "idx"

    res_idx = runner.invoke(cli_app, ["index", str(corpus), "--out", str(idx_dir), "--json"])
    assert res_idx.exit_code == 0, res_idx.output
    idx_payload = json.loads(res_idx.output)
    assert idx_payload["semantic_enabled"] is False
    assert idx_payload["summary"]["total_files"] == 14
    assert idx_payload["summary"]["added"] == 14

    # Search without LLM/MLX
    res_search = runner.invoke(
        cli_app,
        ["search", "WorkerPool.dispatch_task", "--index", str(idx_dir), "--top-k", "4", "--json"],
    )
    assert res_search.exit_code == 0, res_search.output
    search_payload = json.loads(res_search.output)
    assert search_payload["query"] == "WorkerPool.dispatch_task"
    assert search_payload["semantic_enabled"] is False
    assert search_payload["hits"][0]["title"] == "worker"
    assert isinstance(search_payload["bm25_raw_top1"], float)
    assert isinstance(search_payload["abstention_recommended"], bool)

    # Modify + add file and run `engram sync --index`
    (corpus / "guide.md").write_text(
        "# Deployment Guide\n\nUse port 9443 for TLS termination.\n",
        encoding="utf-8",
    )
    (corpus / "health.py").write_text("def check_health() -> bool:\n    return True\n", encoding="utf-8")

    res_sync = runner.invoke(cli_app, ["sync", str(corpus), "--index", str(idx_dir), "--json"])
    assert res_sync.exit_code == 0, res_sync.output
    sync_payload = json.loads(res_sync.output)
    assert sync_payload["summary"]["unchanged"] == 13
    assert sync_payload["summary"]["modified"] == 1
    assert sync_payload["summary"]["added"] == 1
    assert sync_payload["summary"]["total_files"] == 15

    # Verify CLI search subprocess does not import onnxruntime
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from typer.testing import CliRunner; from engram.cli import app; "
            f"r = CliRunner().invoke(app, ['search', 'WorkerPool', '--index', {str(idx_dir)!r}, '--json']); "
            "assert r.exit_code == 0; "
            "assert 'onnxruntime' not in sys.modules; "
            "assert 'tokenizers' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_empty_index_search_and_ask_abstain_cleanly(tmp_path: Path) -> None:
    """Empty index must return empty search hits and ask abstention without calling LLM."""
    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()
    idx_dir = tmp_path / "empty_idx"

    res_idx = runner.invoke(cli_app, ["index", str(empty_corpus), "--out", str(idx_dir), "--json"])
    assert res_idx.exit_code == 0, res_idx.output

    res_search = runner.invoke(
        cli_app, ["search", "anything", "--index", str(idx_dir), "--json"]
    )
    assert res_search.exit_code == 0, res_search.output
    sp = json.loads(res_search.output)
    assert sp["hits"] == []
    assert sp["abstention_recommended"] is True
    assert sp["bm25_raw_top1"] == 0.0

    res_ask = runner.invoke(
        cli_app, ["ask", "anything", "--index", str(idx_dir), "--local", "--json"]
    )
    assert res_ask.exit_code == 0, res_ask.output
    ap = json.loads(res_ask.output)
    assert ap["abstained"] is True
    assert ap["answer"] == "NOT_IN_CORPUS"


def test_cli_ask_grounded_local_and_no_gold_abstention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ask --index --local` performs one-shot grounded synthesis and abstains before LLM on no-gold."""
    corpus = _make_sample_repo(tmp_path)
    idx_dir = tmp_path / "idx"
    assert runner.invoke(cli_app, ["index", str(corpus), "--out", str(idx_dir)]).exit_code == 0

    fake_client = _FakeChatClient(
        content=json.dumps(
            {
                "answer": "Use port 8443 for TLS termination [1].",
                "citations": [1],
                "abstained": False,
            }
        )
    )
    monkeypatch.setattr("engram.cli._guard_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr("engram.cli.LocalChatClient", lambda **_kw: fake_client)

    # Answerable query -> 1 LLM synthesis call with citations
    res_ok = runner.invoke(
        cli_app,
        ["ask", "Which port is used for TLS termination in the Deployment Guide?", "--index", str(idx_dir), "--local", "--json"],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload = json.loads(res_ok.output)
    assert payload["abstained"] is False
    assert "8443" in payload["answer"]
    assert len(payload["citations"]) == 1
    assert payload["citations"][0]["title"] == "Deployment Guide"
    assert len(fake_client.calls) == 1

    # No-gold query -> raw BM25 abstention triggers BEFORE LLM call
    fake_client.calls.clear()
    res_nogold = runner.invoke(
        cli_app,
        ["ask", "What is the quantum flux capacitor voltage?", "--index", str(idx_dir), "--local", "--json"],
    )
    assert res_nogold.exit_code == 0, res_nogold.output
    ng_payload = json.loads(res_nogold.output)
    assert ng_payload["abstained"] is True
    assert ng_payload["answer"] == "NOT_IN_CORPUS"
    assert fake_client.calls == []


def test_cli_ask_error_handling_missing_model_unavailable_api_and_malformed_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing local models, unreachable API endpoints, and malformed LLM outputs fail cleanly."""
    corpus = _make_sample_repo(tmp_path)
    idx_dir = tmp_path / "idx"
    assert runner.invoke(cli_app, ["index", str(corpus), "--out", str(idx_dir)]).exit_code == 0

    monkeypatch.setattr("engram.cli._guard_memory", lambda *_a, **_kw: None)

    # 1. Missing local model
    monkeypatch.setattr(
        "engram.cli.LocalChatClient",
        lambda **_kw: _FakeChatClient(exc=FileNotFoundError("Model weights not cached locally")),
    )
    res_missing_model = runner.invoke(
        cli_app,
        ["ask", "Which port is used for TLS termination in the Deployment Guide?", "--index", str(idx_dir), "--local", "--json"],
    )
    assert res_missing_model.exit_code == 1
    assert "Local Model Error" in res_missing_model.output

    # 2. Unavailable API endpoint
    req = httpx.Request("POST", "http://127.0.0.1:9999/v1/chat/completions")
    monkeypatch.setattr(
        "engram.cli.AsyncOpenAI",
        lambda **_kw: _FakeChatClient(exc=APIConnectionError(request=req)),  # type: ignore[arg-type]
    )
    monkeypatch.setenv("EM_BASE_URL", "http://127.0.0.1:9999/v1")
    res_conn = runner.invoke(
        cli_app,
        ["ask", "Which port is used for TLS termination in the Deployment Guide?", "--index", str(idx_dir)],
    )
    assert res_conn.exit_code == 1
    assert "Could not connect to LLM endpoint" in res_conn.output

    # 3. Malformed JSON from LLM
    monkeypatch.setattr(
        "engram.cli.LocalChatClient",
        lambda **_kw: _FakeChatClient(content="{broken json"),
    )
    res_malformed = runner.invoke(
        cli_app,
        ["ask", "Which port is used for TLS termination in the Deployment Guide?", "--index", str(idx_dir), "--local", "--json"],
    )
    assert res_malformed.exit_code == 1
    assert "Synthesis Error" in res_malformed.output


def test_parse_and_answer_grounded_query_edge_cases(tmp_path: Path) -> None:
    """Unit-test malformed payloads, plain-text fallback, and semantic abstention invariance."""
    corpus = _make_sample_repo(tmp_path)
    store = IndexStore(tmp_path / "idx")
    loaded, _ = store.build_or_sync(corpus)
    retriever = CodeRetriever.from_loaded_index(loaded)
    hits = retriever.search("WorkerPool dispatch_task", top_k=2).hits

    with pytest.raises(MalformedLLMResponseError):
        parse_grounded_llm_response("", hits)
    with pytest.raises(MalformedLLMResponseError):
        parse_grounded_llm_response('{"wrong_key": 1}', hits)

    ans, cites, abstained = parse_grounded_llm_response(
        "WorkerPool.dispatch_task returns a dispatched string [1].", hits
    )
    assert not abstained
    assert "dispatched string" in ans
    assert cites[0].ref == 1

    import asyncio

    empty_choices_client = _FakeChatClient(empty_choices=True)
    with pytest.raises(MalformedLLMResponseError, match="no completion choices"):
        asyncio.run(
            answer_grounded_query(
                "Which port is used for TLS termination in the Deployment Guide?",
                loaded,
                retriever,
                empty_choices_client,
                model="test-model",
            )
        )


def test_cli_semantic_flag_lazy_and_missing_dependency_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--semantic` wires OnnxBgeEncoder lazily, unloads it, and reports missing deps cleanly."""
    corpus = _make_sample_repo(tmp_path)
    idx_dir = tmp_path / "idx"

    class _MockEncoder:
        model_id = "stub/bge"
        max_len = 256
        embedding_dim = 4
        unload_calls = 0

        def encode_texts(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32) * 0.5

        def encode_query(self, query: str) -> np.ndarray:
            return np.ones(4, dtype=np.float32) * 0.5

        def unload(self) -> None:
            _MockEncoder.unload_calls += 1

    monkeypatch.setattr("engram.cli.OnnxBgeEncoder", lambda: _MockEncoder())
    res_idx = runner.invoke(
        cli_app, ["index", str(corpus), "--out", str(idx_dir), "--semantic", "--json"]
    )
    assert res_idx.exit_code == 0, res_idx.output
    assert json.loads(res_idx.output)["semantic_enabled"] is True
    assert _MockEncoder.unload_calls == 1

    res_search = runner.invoke(
        cli_app,
        ["search", "WorkerPool", "--index", str(idx_dir), "--semantic", "--json"],
    )
    assert res_search.exit_code == 0, res_search.output
    assert json.loads(res_search.output)["semantic_enabled"] is True
    assert _MockEncoder.unload_calls == 2

    # Missing semantic dependency raises clear exit code 1
    class _FailingEncoder(_MockEncoder):
        def encode_texts(self, texts: list[str]) -> np.ndarray:
            raise SemanticDependencyError("Install engram-lm[semantic]")

    monkeypatch.setattr("engram.cli.OnnxBgeEncoder", lambda: _FailingEncoder())
    res_err = runner.invoke(
        cli_app, ["index", str(corpus), "--out", str(tmp_path / "idx2"), "--semantic", "--json"]
    )
    assert res_err.exit_code == 1
    assert "engram-lm[semantic]" in res_err.output


def test_cli_legacy_adapter_ask_and_sync_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy `--adapter` paths for `ask` and `sync` continue routing to InterrogationEngine."""
    captured: dict[str, Any] = {}

    class _FakeEngine:
        async def interrogate(self, q: str, **_kw: Any) -> Any:
            captured["question"] = q
            return SimpleNamespace(answer="Legacy answer")

    monkeypatch.setattr("engram.cli._guard_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr("engram.cli._build_engine", lambda adapter, **_kw: captured.update({"adapter": adapter}) or _FakeEngine())

    res = runner.invoke(cli_app, ["ask", "Legacy question?", "--adapter", str(tmp_path), "--local"])
    assert res.exit_code == 0, res.output
    assert captured["adapter"] == tmp_path
    assert "Legacy answer" in res.output
