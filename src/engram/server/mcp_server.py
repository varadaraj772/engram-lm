"""MCP stdio server exposing retrieval-first and legacy MEM tools over JSON-RPC 2.0."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
from openai import APIConnectionError, APIError

from engram.config import get_settings
from engram.protocol.engine import InterrogationEngine
from engram.protocol.memory_client import LocalMemoryClient
from engram.retrieval import (
    MalformedLLMResponseError,
    SemanticUnavailableError,
    run_index_ask,
    run_index_search,
)
from engram.server.app import QAClientManager, _resolve_qa_client

TOOL_DEFINITION: dict[str, Any] = {
    "name": "query_memory_model",
    "description": (
        "[Legacy] Interrogate the local parametric Memory Model (MEM) via the 3-stage MeMo "
        "protocol (Grounding, Entity Identification, Answer Seeking) and return a "
        "grounded answer with trace."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The multi-hop or factual question to answer from parametric memory.",
            }
        },
        "required": ["query"],
    },
}

SEARCH_INDEX_TOOL: dict[str, Any] = {
    "name": "search_index",
    "description": (
        "Search a persistent Engram code/document index using Dual-BM25 + Dual-Vector + "
        "Symbol-Targeted AST (and optional BGE-small semantic three-way RRF) without an LLM."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query string."},
            "index_dir": {
                "type": "string",
                "description": "Optional persistent index directory path.",
            },
            "top_k": {
                "type": "integer",
                "description": "Maximum number of ranked chunks to return (default 8).",
                "default": 8,
            },
            "semantic": {
                "type": "boolean",
                "description": "Enable optional BGE-small ONNX three-way RRF retrieval.",
                "default": False,
            },
        },
        "required": ["query"],
    },
}

ASK_INDEX_TOOL: dict[str, Any] = {
    "name": "ask_index",
    "description": (
        "Answer a question over a persistent Engram index with a single grounded synthesis "
        "pass, source citations, and pre-synthesis raw-BM25 abstention."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Question to answer from indexed evidence."},
            "index_dir": {
                "type": "string",
                "description": "Optional persistent index directory path.",
            },
            "top_k": {
                "type": "integer",
                "description": "Number of retrieved chunks for grounded synthesis (default 8).",
                "default": 8,
            },
            "semantic": {
                "type": "boolean",
                "description": "Enable optional BGE-small ONNX three-way RRF retrieval.",
                "default": False,
            },
            "local": {
                "type": "boolean",
                "description": "Override whether to use the local MLX/Torch model for synthesis.",
            },
        },
        "required": ["query"],
    },
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    TOOL_DEFINITION,
    SEARCH_INDEX_TOOL,
    ASK_INDEX_TOOL,
]


def _tool_error_result(exc: Exception) -> dict[str, Any]:
    detail = str(exc)
    sys.stderr.write(f"[engram-mcp] {type(exc).__name__}: {detail}\n")
    sys.stderr.flush()
    payload = {"error": type(exc).__name__, "detail": detail}
    return {
        "isError": True,
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "structuredContent": payload,
    }


async def handle_rpc_request(
    request: dict[str, Any],
    engine: InterrogationEngine | None = None,
    *,
    default_index_dir: Path | None = None,
    chat_client: Any = None,
    qa_model: str | None = None,
    client_manager: QAClientManager | None = None,
) -> dict[str, Any] | None:
    """Handle a single JSON-RPC 2.0 request and return a response (or None for notifications)."""
    req_id = request.get("id")
    method = request.get("method", "")
    params = request.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "engram-lm", "version": "1.0.0"},
            },
        }

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOL_DEFINITIONS},
        }

    if method == "tools/call":
        tool_name = params.get("name")
        if tool_name not in {"query_memory_model", "search_index", "ask_index"}:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
            }
        arguments = params.get("arguments") or {}
        query = str(arguments.get("query", "")).strip()
        if not query:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Missing required argument: query"},
            }

        try:
            if tool_name == "query_memory_model":
                if engine is None:
                    raise RuntimeError(
                        "Legacy InterrogationEngine is not configured; use search_index or ask_index."
                    )
                result = await engine.interrogate(query)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    result.model_dump(), ensure_ascii=False, indent=2
                                ),
                            }
                        ]
                    },
                }

            raw_idx = arguments.get("index_dir")
            target_index = (
                Path(str(raw_idx))
                if raw_idx
                else (default_index_dir or get_settings().index_dir)
            )
            top_k = int(arguments.get("top_k", 8))
            semantic = bool(arguments.get("semantic", False))

            if tool_name == "search_index":
                search_out = run_index_search(
                    query=query,
                    index_dir=target_index,
                    top_k=top_k,
                    semantic=semantic,
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": search_out.model_dump_json(indent=2),
                            }
                        ],
                        "structuredContent": search_out.model_dump(),
                    },
                }

            local_arg = arguments.get("local")
            local_override = bool(local_arg) if local_arg is not None else None
            factory = (
                (lambda: client_manager.resolve(local_override))
                if client_manager is not None
                else (lambda: _resolve_qa_client(local_override, chat_client, qa_model))
            )
            ask_out = await run_index_ask(
                query=query,
                index_dir=target_index,
                top_k=top_k,
                semantic=semantic,
                client_factory=factory,
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": ask_out.model_dump_json(indent=2),
                        }
                    ],
                    "structuredContent": ask_out.model_dump(),
                },
            }
        except (
            FileNotFoundError,
            SemanticUnavailableError,
            MalformedLLMResponseError,
            ImportError,
            OSError,
            APIConnectionError,
            httpx.ConnectError,
            ConnectionError,
            APIError,
            RuntimeError,
            ValueError,
        ) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": _tool_error_result(exc),
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


async def run_stdio_loop(
    engine: InterrogationEngine | None = None,
    *,
    default_index_dir: Path | None = None,
) -> None:
    """Read newline-delimited JSON-RPC requests from stdin and write responses to stdout."""
    client_manager = QAClientManager()
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue

            response = await handle_rpc_request(
                request,
                engine,
                default_index_dir=default_index_dir,
                client_manager=client_manager,
            )
            if response is not None:
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
    finally:
        await client_manager.aclose()


def main() -> None:
    """Entry point for `python -m engram.server.mcp_server`."""
    parser = argparse.ArgumentParser(description="engram-lm MCP stdio server")
    parser.add_argument(
        "--index",
        type=Path,
        default=None,
        help="Default persistent retrieval index directory for search_index / ask_index",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="[Legacy] Path to trained MEM adapter directory (contains manifest.json)",
    )
    args = parser.parse_args()

    settings = get_settings()
    engine: InterrogationEngine | None = None
    adapter_dir = args.adapter or (settings.mem_adapter_dir / "demo")
    if args.adapter is not None or (adapter_dir / "manifest.json").exists():
        mem_client = LocalMemoryClient(adapter_dir=adapter_dir)
        engine = InterrogationEngine.from_config(
            em_base_url=settings.em_base_url,
            em_api_key=settings.em_api_key,
            em_model=settings.em_model,
            mem_client=mem_client,
            max_grounding_questions=settings.max_grounding_questions,
            max_entity_turns=settings.max_entity_turns,
            dead_end_threshold=settings.dead_end_threshold,
        )
    asyncio.run(
        run_stdio_loop(
            engine,
            default_index_dir=args.index or settings.index_dir,
        )
    )


if __name__ == "__main__":
    main()
