"""Tests for FastAPI server, MCP stdio tool, noise benchmark, and CLI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from engram.cli import app as cli_app
from engram.evals.noise_benchmark import run_noise_benchmark
from engram.protocol.engine import InterrogationEngine
from engram.server.app import create_app
from engram.server.mcp_server import handle_rpc_request


@dataclass
class _Msg:
    content: str


@dataclass
class _Choice:
    message: _Msg


@dataclass
class _Resp:
    choices: list[_Choice]


class _ServerMockEMCompletions:
    async def create(self, **kwargs: Any) -> _Resp:
        prompt = kwargs["messages"][0]["content"]
        if "Stage 1 — Grounding" in prompt:
            payload: dict[str, Any] = {"sub_questions": ["Who led Project Helios?"]}
        elif "Stage 2 (Entity Identification / Converge)" in prompt:
            payload = {
                "status": "converged",
                "next_question": None,
                "identified_entities": ["Dr. Lukas Meyer", "Aegis-256"],
                "known_facts": ["Dr. Lukas Meyer designed Aegis-256."],
                "reasoning": "Converged.",
            }
        elif "Stage 3 (Answer Seeking — Verify)" in prompt:
            payload = {"needs_verification": False, "verification_question": None}
        else:
            payload = {
                "final_answer": "Aegis-256",
                "justification": "Dr. Lukas Meyer designed Aegis-256.",
            }
        return _Resp([_Choice(_Msg(json.dumps(payload)))])


class _ServerMockEMClient:
    def __init__(self) -> None:
        class _Chat:
            completions = _ServerMockEMCompletions()

        self.chat = _Chat()


class _ServerMockMEMClient:
    async def query(self, question: str, temperature: float = 0.0) -> str:
        return "Dr. Lukas Meyer led Project Helios and designed Aegis-256."


def _make_mock_engine() -> InterrogationEngine:
    return InterrogationEngine(
        em_client=_ServerMockEMClient(),
        em_model="mock-em",
        mem_client=_ServerMockMEMClient(),
        max_grounding_questions=4,
        max_entity_turns=3,
    )


def test_fastapi_endpoints() -> None:
    engine = _make_mock_engine()
    fastapi_app = create_app(engine)
    client = TestClient(fastapi_app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    playground_resp = client.get("/")
    assert playground_resp.status_code == 200
    assert "Detective Trace Playground" in playground_resp.text

    interrogate_resp = client.post(
        "/v1/interrogate",
        json={"query": "Which protocol did Dr. Lukas Meyer design?"},
    )
    assert interrogate_resp.status_code == 200
    body = interrogate_resp.json()
    assert body["answer"] == "Aegis-256"
    assert body["trace"]["stage2"]["final_status"] == "converged"

    chat_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "engram-memo",
            "messages": [{"role": "user", "content": "Which protocol did Dr. Lukas Meyer design?"}],
        },
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["choices"][0]["message"]["content"] == "Aegis-256"
    assert "engram_trace" in chat_body

    bad_chat = client.post(
        "/v1/chat/completions",
        json={"model": "engram-memo", "messages": [{"role": "system", "content": "hi"}]},
    )
    assert bad_chat.status_code == 400


@pytest.mark.asyncio
async def test_mcp_stdio_handlers() -> None:
    engine = _make_mock_engine()

    init_resp = await handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, engine)
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "engram-lm"

    tools_resp = await handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, engine)
    assert tools_resp is not None
    assert tools_resp["result"]["tools"][0]["name"] == "query_memory_model"

    call_resp = await handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "query_memory_model",
                "arguments": {"query": "Which protocol did Dr. Lukas Meyer design?"},
            },
        },
        engine,
    )
    assert call_resp is not None
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["answer"] == "Aegis-256"


@pytest.mark.asyncio
async def test_noise_benchmark_on_sample_corpus() -> None:
    summary = await run_noise_benchmark(
        corpus_dir=Path("examples/sample_corpus"),
        engine=None,
        distractor_multiplier=2,
    )
    assert summary.total_cases == 8
    assert 0.0 <= summary.bm25_noisy_acc <= 1.0
    assert summary.engram_noisy_acc == 1.0


def test_cli_help_and_eval_and_ask(monkeypatch: Any, tmp_path: Path) -> None:
    runner = CliRunner()

    help_res = runner.invoke(cli_app, ["--help"])
    assert help_res.exit_code == 0
    assert "ingest" in help_res.output
    assert "train" in help_res.output
    assert "ask" in help_res.output
    assert "serve" in help_res.output
    assert "eval" in help_res.output

    eval_res = runner.invoke(cli_app, ["eval", "--corpus", "examples/sample_corpus"])
    assert eval_res.exit_code == 0
    assert "BM25" in eval_res.output
    assert "Engram" in eval_res.output

    monkeypatch.setattr(
        "engram.cli._build_engine",
        lambda _adapter, **_kwargs: _make_mock_engine(),
    )
    ask_res = runner.invoke(
        cli_app,
        ["ask", "Which protocol?", "--adapter", str(tmp_path), "--local", "--trace"],
    )
    assert ask_res.exit_code == 0
    assert "Aegis-256" in ask_res.output
    assert "Stage 1" in ask_res.output


def test_cli_connection_error_shows_helpful_hint(monkeypatch: Any, tmp_path: Path) -> None:
    runner = CliRunner()

    class _FailingEngine:
        async def interrogate(
            self, _query: str, adversarial: bool = False, depth: str = "standard"
        ) -> Any:
            raise RuntimeError("LLM JSON call failed after retries: Connection error.")

    monkeypatch.setattr(
        "engram.cli._build_engine",
        lambda _adapter, **_kwargs: _FailingEngine(),
    )
    res = runner.invoke(cli_app, ["ask", "Who led?", "--adapter", str(tmp_path)])
    assert res.exit_code == 1
    assert "--local" in res.output
    assert "LLM Connection Error" in res.output
