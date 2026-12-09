"""Tests for Milestone 4: HTTP API (`/v1/search`, `/v1/ask`) and MCP stdio (`search_index`, `ask_index`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

from engram.retrieval import IndexStore, SemanticDependencyError
from engram.server.app import create_app
from engram.server.mcp_server import handle_rpc_request


class _MockChatClient:
    def __init__(self, content: str | None = None, exc: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._content = content
        self._exc = exc
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))]
        )


def _build_test_index(root: Path) -> Path:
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
    idx_dir = root / "idx"
    IndexStore(idx_dir).build_or_sync(corpus)
    return idx_dir


def test_http_search_and_ask_success_abstention_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `/v1/search` and `/v1/ask` success, abstention, empty/missing index, and LLM errors."""
    idx_dir = _build_test_index(tmp_path)
    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()
    empty_idx = tmp_path / "empty_idx"
    IndexStore(empty_idx).build_or_sync(empty_corpus)

    mock_client = _MockChatClient(
        content=json.dumps(
            {
                "answer": "Use port 8443 for TLS termination [1].",
                "citations": [1],
                "abstained": False,
            }
        )
    )
    app = create_app(
        engine=None,
        default_index_dir=idx_dir,
        chat_client=mock_client,
        qa_model="mock-qa",
    )
    client = TestClient(app)

    # 1. /v1/search success
    s_resp = client.post("/v1/search", json={"query": "WorkerPool.dispatch_task", "top_k": 4})
    assert s_resp.status_code == 200
    s_body = s_resp.json()
    assert s_body["hits"][0]["title"] == "worker"
    assert s_body["semantic_enabled"] is False

    # 2. /v1/ask grounded answer
    a_resp = client.post(
        "/v1/ask",
        json={"query": "Which port is used for TLS termination in the Deployment Guide?"},
    )
    assert a_resp.status_code == 200
    a_body = a_resp.json()
    assert a_body["abstained"] is False
    assert "8443" in a_body["answer"]
    assert a_body["citations"][0]["title"] == "Deployment Guide"
    assert len(mock_client.calls) == 1

    # 3. /v1/ask pre-synthesis abstention on no-gold (LLM NOT called)
    mock_client.calls.clear()
    ng_resp = client.post(
        "/v1/ask",
        json={"query": "What is the quantum flux capacitor voltage?"},
    )
    assert ng_resp.status_code == 200
    ng_body = ng_resp.json()
    assert ng_body["abstained"] is True
    assert ng_body["answer"] == "NOT_IN_CORPUS"
    assert mock_client.calls == []

    # 4. Empty index
    e_resp = client.post(
        "/v1/ask",
        json={"query": "Anything", "index_dir": str(empty_idx)},
    )
    assert e_resp.status_code == 200
    assert e_resp.json()["abstained"] is True

    # 5. Missing index -> 404
    m_search = client.post(
        "/v1/search",
        json={"query": "WorkerPool", "index_dir": str(tmp_path / "does_not_exist")},
    )
    assert m_search.status_code == 404

    # 6. Legacy routes return 503 cleanly when engine=None
    assert client.post("/v1/interrogate", json={"query": "hi"}).status_code == 503

    # 7. Malformed LLM response -> 502
    bad_app = create_app(
        default_index_dir=idx_dir,
        chat_client=_MockChatClient(content="{broken json"),
        qa_model="mock-qa",
    )
    bad_client = TestClient(bad_app)
    bad_resp = bad_client.post(
        "/v1/ask",
        json={"query": "Which port is used for TLS termination in the Deployment Guide?"},
    )
    assert bad_resp.status_code == 502

    # 8. Unavailable API / missing local model -> 503
    req = httpx.Request("POST", "http://127.0.0.1:9999/v1/chat/completions")
    down_app = create_app(
        default_index_dir=idx_dir,
        chat_client=_MockChatClient(exc=APIConnectionError(request=req)),  # type: ignore[arg-type]
        qa_model="mock-qa",
    )
    down_resp = TestClient(down_app).post(
        "/v1/ask",
        json={"query": "Which port is used for TLS termination in the Deployment Guide?"},
    )
    assert down_resp.status_code == 503

    # 9. Missing semantic deps -> 503
    monkeypatch.setattr(
        "engram.retrieval.qa.OnnxBgeEncoder",
        lambda: SimpleNamespace(
            model_id="stub",
            max_len=256,
            embedding_dim=4,
            encode_texts=lambda _t: (_ for _ in ()).throw(SemanticDependencyError("missing onnx")),
            encode_query=lambda _q: None,
            unload=lambda: None,
        ),
    )
    sem_err = client.post(
        "/v1/search",
        json={"query": "WorkerPool", "semantic": True},
    )
    assert sem_err.status_code == 503


@pytest.mark.asyncio
async def test_mcp_search_index_ask_index_and_errors(tmp_path: Path) -> None:
    """Verify MCP `tools/list`, `search_index`, `ask_index`, abstention, and error handling."""
    idx_dir = _build_test_index(tmp_path)
    mock_client = _MockChatClient(
        content=json.dumps(
            {
                "answer": "Port 8443 is used for TLS termination [1].",
                "citations": [1],
                "abstained": False,
            }
        )
    )

    tools_resp = await handle_rpc_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        engine=None,
        default_index_dir=idx_dir,
    )
    assert tools_resp is not None
    tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert tool_names == ["query_memory_model", "search_index", "ask_index"]

    search_resp = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "search_index", "arguments": {"query": "WorkerPool.dispatch_task", "top_k": 3}},
        },
        engine=None,
        default_index_dir=idx_dir,
    )
    assert search_resp is not None
    assert "isError" not in search_resp["result"]
    assert search_resp["result"]["structuredContent"]["hits"][0]["title"] == "worker"

    ask_resp = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ask_index",
                "arguments": {"query": "Which port is used for TLS termination in the Deployment Guide?"},
            },
        },
        engine=None,
        default_index_dir=idx_dir,
        chat_client=mock_client,
        qa_model="mock-qa",
    )
    assert ask_resp is not None
    ask_struct = ask_resp["result"]["structuredContent"]
    assert ask_struct["abstained"] is False
    assert "8443" in ask_struct["answer"]
    assert ask_struct["citations"][0]["title"] == "Deployment Guide"

    # Abstention on no-gold
    mock_client.calls.clear()
    ng_resp = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "ask_index", "arguments": {"query": "quantum flux capacitor voltage"}},
        },
        engine=None,
        default_index_dir=idx_dir,
        chat_client=mock_client,
        qa_model="mock-qa",
    )
    assert ng_resp is not None
    assert ng_resp["result"]["structuredContent"]["abstained"] is True
    assert mock_client.calls == []

    # Missing index returns clean isError tool result (never crashes)
    err_resp = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "search_index",
                "arguments": {"query": "x", "index_dir": str(tmp_path / "missing")},
            },
        },
        engine=None,
    )
    assert err_resp is not None
    assert err_resp["result"]["isError"] is True
    assert "FileNotFoundError" in err_resp["result"]["content"][0]["text"]

    # Legacy query_memory_model without engine returns clean isError
    leg_err = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "query_memory_model", "arguments": {"query": "hello"}},
        },
        engine=None,
    )
    assert leg_err is not None
    assert leg_err["result"]["isError"] is True


def test_mcp_stdio_stdout_is_protocol_clean_and_no_optional_imports(tmp_path: Path) -> None:
    """Real MCP stdio subprocess emits only JSON-RPC on stdout and avoids MLX/ONNX on startup."""
    idx_dir = _build_test_index(tmp_path)

    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "search_index", "arguments": {"query": "WorkerPool.dispatch_task"}},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "search_index",
                        "arguments": {"query": "x", "index_dir": str(tmp_path / "missing")},
                    },
                }
            ),
        ]
    ) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "engram.server.mcp_server", "--index", str(idx_dir)],
        input=requests,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 4  # notification produces no stdout line
    parsed = [json.loads(ln) for ln in lines]
    assert [p["id"] for p in parsed] == [1, 2, 3, 4]
    assert parsed[2]["result"]["structuredContent"]["hits"][0]["title"] == "worker"
    assert parsed[3]["result"]["isError"] is True
    assert "[engram-mcp] FileNotFoundError" in proc.stderr

    # Verify default server startup does not import onnxruntime, tokenizers, or mlx
    iso_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from fastapi.testclient import TestClient; "
            "from engram.server.app import create_app; "
            f"app = create_app(default_index_dir={str(idx_dir)!r}); "
            "r = TestClient(app).post('/v1/search', json={'query': 'WorkerPool'}); "
            "assert r.status_code == 200; "
            "assert 'onnxruntime' not in sys.modules; "
            "assert 'tokenizers' not in sys.modules; "
            "assert 'mlx' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert iso_proc.returncode == 0, iso_proc.stderr
