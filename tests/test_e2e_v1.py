"""End-to-end Milestone 5 verification: live Uvicorn TCP, MCP stdio, and cross-interface parity."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import uvicorn
from typer.testing import CliRunner

from engram.cli import app as cli_app
from engram.retrieval import IndexStore
from engram.server.app import create_app
from engram.server.mcp_server import handle_rpc_request


class _MockQAChatClient:
    def __init__(self) -> None:
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **_kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "answer": "Use port 8443 for TLS termination [1].",
                                "citations": [1],
                                "abstained": False,
                            }
                        )
                    )
                )
            ]
        )


def _build_e2e_index(root: Path) -> Path:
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
        (corpus / f"mod_{i}.py").write_text(
            f"def helper_mod_{i}(x: int) -> int:\n    return x + {i}\n",
            encoding="utf-8",
        )
    idx_dir = root / "idx"
    IndexStore(idx_dir).build_or_sync(corpus)
    return idx_dir


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_live_uvicorn_tcp_and_cross_interface_consistency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real Uvicorn TCP server and CLI/HTTP/MCP retrieval & abstention parity."""
    idx_dir = _build_e2e_index(tmp_path)
    mock_client = _MockQAChatClient()
    app = create_app(
        engine=None,
        default_index_dir=idx_dir,
        chat_client=mock_client,
        qa_model="mock-qa",
    )

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url, timeout=5.0) as http:
            # Wait for Uvicorn socket readiness
            ready = False
            for _ in range(50):
                try:
                    r = http.get("/health")
                    if r.status_code == 200:
                        ready = True
                        break
                except httpx.ConnectError:
                    time.sleep(0.05)
            assert ready, "Uvicorn server did not become ready in time"

            pg = http.get("/")
            assert pg.status_code == 200
            assert "Grounded Retrieval" in pg.text
            assert "Detective Trace Playground" in pg.text

            # Real TCP /v1/search
            http_search = http.post(
                "/v1/search",
                json={"query": "WorkerPool.dispatch_task", "top_k": 4},
            ).json()
            assert http_search["hits"][0]["title"] == "worker"

            # Real TCP /v1/ask (grounded)
            http_ask = http.post(
                "/v1/ask",
                json={"query": "Which port is used for TLS termination in the Deployment Guide?"},
            ).json()
            assert http_ask["abstained"] is False
            assert "8443" in http_ask["answer"]

            # Real TCP /v1/ask (no-gold abstention)
            calls_before = mock_client.calls
            http_ng = http.post(
                "/v1/ask",
                json={"query": "What is the quantum flux capacitor voltage?"},
            ).json()
            assert http_ng["abstained"] is True
            assert mock_client.calls == calls_before
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    # Compare against CLI and MCP on the exact same index & queries
    runner = CliRunner()
    monkeypatch.setattr("engram.cli._guard_memory", lambda *_a, **_kw: None)
    monkeypatch.setattr("engram.cli.LocalChatClient", lambda **_kw: mock_client)

    cli_search = json.loads(
        runner.invoke(
            cli_app,
            ["search", "WorkerPool.dispatch_task", "--index", str(idx_dir), "--top-k", "4", "--json"],
        ).output
    )
    cli_ng = json.loads(
        runner.invoke(
            cli_app,
            ["ask", "What is the quantum flux capacitor voltage?", "--index", str(idx_dir), "--local", "--json"],
        ).output
    )

    mcp_search_raw = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "search_index", "arguments": {"query": "WorkerPool.dispatch_task", "top_k": 4}},
        },
        engine=None,
        default_index_dir=idx_dir,
    )
    assert mcp_search_raw is not None
    mcp_search = mcp_search_raw["result"]["structuredContent"]

    mcp_ng_raw = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "ask_index", "arguments": {"query": "What is the quantum flux capacitor voltage?"}},
        },
        engine=None,
        default_index_dir=idx_dir,
        chat_client=mock_client,
        qa_model="mock-qa",
    )
    assert mcp_ng_raw is not None
    mcp_ng = mcp_ng_raw["result"]["structuredContent"]

    assert http_search["hits"] == cli_search["hits"] == mcp_search["hits"]
    assert http_search["bm25_raw_top1"] == cli_search["bm25_raw_top1"] == mcp_search["bm25_raw_top1"]
    assert http_ng["abstained"] is cli_ng["abstained"] is mcp_ng["abstained"] is True


def test_cli_optional_semantic_e2e_when_cached(tmp_path: Path) -> None:
    """Verify CLI `index --semantic` + `search --semantic` offline when BGE-small is cached."""
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
        from huggingface_hub import hf_hub_download

        hf_hub_download("BAAI/bge-small-en-v1.5", "tokenizer.json", local_files_only=True)
        hf_hub_download("BAAI/bge-small-en-v1.5", "onnx/model.onnx", local_files_only=True)
    except Exception:
        pytest.skip("BAAI/bge-small-en-v1.5 or onnxruntime not cached locally")

    os.environ["HF_HUB_OFFLINE"] = "1"
    _build_e2e_index(tmp_path)
    corpus = tmp_path / "repo"
    idx_dir = tmp_path / "sem_idx"
    runner = CliRunner()

    res_idx = runner.invoke(cli_app, ["index", str(corpus), "--out", str(idx_dir), "--semantic", "--json"])
    assert res_idx.exit_code == 0, res_idx.output
    assert json.loads(res_idx.output)["semantic_enabled"] is True

    res_search = runner.invoke(
        cli_app,
        ["search", "WorkerPool.dispatch_task", "--index", str(idx_dir), "--semantic", "--json"],
    )
    assert res_search.exit_code == 0, res_search.output
    sp = json.loads(res_search.output)
    assert sp["semantic_enabled"] is True
    assert sp["hits"][0]["title"] == "worker"
