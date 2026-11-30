"""MCP stdio server exposing `query_memory_model` over JSON-RPC 2.0."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from engram.config import get_settings
from engram.protocol.engine import InterrogationEngine
from engram.protocol.memory_client import LocalMemoryClient

TOOL_DEFINITION: dict[str, Any] = {
    "name": "query_memory_model",
    "description": (
        "Interrogate the local parametric Memory Model (MEM) via the 3-stage MeMo "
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


async def handle_rpc_request(
    request: dict[str, Any],
    engine: InterrogationEngine,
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
                "serverInfo": {"name": "engram-lm", "version": "0.1.0"},
            },
        }

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": [TOOL_DEFINITION]},
        }

    if method == "tools/call":
        tool_name = params.get("name")
        if tool_name != "query_memory_model":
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
        result = await engine.interrogate(query)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
                    }
                ]
            },
        }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


async def run_stdio_loop(engine: InterrogationEngine) -> None:
    """Read newline-delimited JSON-RPC requests from stdin and write responses to stdout."""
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

        response = await handle_rpc_request(request, engine)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


def main() -> None:
    """Entry point for `python -m engram.server.mcp_server`."""
    parser = argparse.ArgumentParser(description="engram-lm MCP stdio server")
    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="Path to trained MEM adapter directory (contains manifest.json)",
    )
    args = parser.parse_args()

    settings = get_settings()
    adapter_dir = args.adapter or (settings.mem_adapter_dir / "demo")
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
    asyncio.run(run_stdio_loop(engine))


if __name__ == "__main__":
    main()
