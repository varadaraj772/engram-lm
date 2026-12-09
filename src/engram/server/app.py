"""OpenAI-compatible FastAPI server, interrogation endpoint, and trace playground."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from openai import APIConnectionError, APIError, AsyncOpenAI
from pydantic import BaseModel, Field

from engram.config import get_settings
from engram.local_llm import LocalChatClient
from engram.protocol.engine import InterrogationEngine, InterrogationResult
from engram.retrieval import (
    GroundedAnswer,
    MalformedLLMResponseError,
    SearchOutput,
    SemanticUnavailableError,
    run_index_ask,
    run_index_search,
)

PLAYGROUND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>engram-lm - Detective Trace Playground</title>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --accent: #1d4ed8;
      --accent-soft: #eff6ff;
      --ok: #15803d;
      --ok-bg: #f0fdf4;
      --warn: #b45309;
      --warn-bg: #fffbeb;
      --err: #b91c1c;
      --err-bg: #fef2f2;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    main {
      max-width: 920px;
      margin: 36px auto;
      padding: 0 20px;
    }
    header { margin-bottom: 24px; }
    h1 { font-size: 1.5rem; margin: 0 0 4px 0; }
    .subtitle { color: var(--muted); font-size: 0.95rem; margin: 0; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
      margin-bottom: 16px;
    }
    form { display: flex; gap: 10px; }
    input[type="text"] {
      flex: 1;
      padding: 10px 12px;
      font-size: 0.95rem;
      border: 1px solid var(--border);
      border-radius: 8px;
      color: var(--text);
      background: #fff;
    }
    button {
      padding: 10px 18px;
      font-size: 0.95rem;
      font-weight: 600;
      border: none;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      cursor: pointer;
    }
    button:disabled { opacity: 0.6; cursor: wait; }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }
    .badge-ok { background: var(--ok-bg); color: var(--ok); }
    .badge-warn { background: var(--warn-bg); color: var(--warn); }
    .badge-err { background: var(--err-bg); color: var(--err); }
    .badge-info { background: var(--accent-soft); color: var(--accent); }
    .stage-title {
      font-size: 1rem;
      font-weight: 600;
      margin: 0 0 12px 0;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .probe {
      border-left: 3px solid var(--border);
      padding: 6px 12px;
      margin-bottom: 10px;
    }
    .probe-q { font-weight: 600; font-size: 0.92rem; }
    .probe-a { color: var(--muted); font-size: 0.92rem; margin-top: 2px; }
    .answer-box {
      font-size: 1.15rem;
      font-weight: 600;
      color: var(--ok);
      margin: 0 0 8px 0;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>engram-lm - Detective Trace Playground &amp; Grounded Retrieval</h1>
      <p class="subtitle">Search &amp; ask over persistent Dual-BM25 + Dual-Vector + Symbol-Targeted AST indexes, or inspect legacy MeMo interrogation traces.</p>
    </header>
    <section class="card">
      <div class="stage-title">Grounded Retrieval &amp; One-Shot QA</div>
      <form id="retrieval-form" style="flex-wrap:wrap;">
        <input id="ret-query" type="text" placeholder="Search code/docs or ask a grounded question..." required />
        <label style="display:flex;align-items:center;gap:6px;font-size:0.88rem;color:var(--muted);">
          <input id="ret-semantic" type="checkbox" /> Semantic (BGE)
        </label>
        <button id="ret-search-btn" type="button">Search</button>
        <button id="ret-ask-btn" type="submit">Ask</button>
      </form>
      <div id="ret-output" class="hidden" style="margin-top:12px;"></div>
    </section>
    <section class="card">
      <div class="stage-title">Legacy MeMo Interrogation</div>
      <form id="query-form">
        <input id="query-input" type="text" placeholder="Ask a multi-hop question..." required />
        <label style="display:flex;align-items:center;gap:6px;font-size:0.88rem;color:var(--muted);">
          <input id="adv-toggle" type="checkbox" /> Adversarial
        </label>
        <button id="submit-btn" type="submit">Interrogate</button>
      </form>
    </section>
    <section id="error-box" class="card hidden"></section>
    <div id="results" class="hidden">
      <section class="card">
        <div class="stage-title">Final Answer</div>
        <p id="final-answer" class="answer-box"></p>
        <p id="justification" class="subtitle"></p>
      </section>
      <section class="card">
        <div class="stage-title">Stage 1 - Grounding (Cast Wide) <span id="s1-count" class="badge badge-info"></span></div>
        <div id="s1-probes"></div>
      </section>
      <section class="card">
        <div class="stage-title">Stage 2 - Entity Identification <span id="s2-status" class="badge"></span></div>
        <div id="s2-entities" class="subtitle" style="margin-bottom: 10px;"></div>
        <div id="s2-turns"></div>
        <div id="s2-adv" style="margin-top: 12px;"></div>
      </section>
      <section class="card">
        <div class="stage-title">Stage 3 - Answer Seeking (Verify &amp; Synthesize)</div>
        <div id="s3-verify"></div>
      </section>
    </div>
  </main>
  <script>
    const form = document.getElementById("query-form");
    const input = document.getElementById("query-input");
    const btn = document.getElementById("submit-btn");
    const results = document.getElementById("results");
    const errBox = document.getElementById("error-box");

    function esc(text) {
      const d = document.createElement("div");
      d.textContent = text || "";
      return d.innerHTML;
    }

    function renderProbe(p) {
      const pct = ((p.confidence ?? 1.0) * 100).toFixed(1) + "% confidence";
      const cls = p.low_confidence ? "badge-err" : "badge-ok";
      const lowTxt = p.low_confidence ? " - LOW" : "";
      const cartTxt = p.adapter_name ? " | " + esc(p.adapter_name) : "";
      return `<div class="probe">
        <div class="probe-q">Q: ${esc(p.question)} <span class="badge ${cls}">${pct}${lowTxt}${cartTxt}</span></div>
        <div class="probe-a">A: ${esc(p.answer)}</div>
      </div>`;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = input.value.trim();
      const adversarial = document.getElementById("adv-toggle").checked;
      if (!query) return;
      btn.disabled = true;
      btn.textContent = "Running...";
      errBox.classList.add("hidden");
      try {
        const res = await fetch("/v1/interrogate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, adversarial }),
        });
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        document.getElementById("final-answer").textContent = data.answer;
        document.getElementById("justification").textContent = data.justification;

        const s1 = data.trace.stage1;
        document.getElementById("s1-count").textContent = s1.probes.length + " probes";
        document.getElementById("s1-probes").innerHTML = s1.probes.map(renderProbe).join("");

        const s2 = data.trace.stage2;
        const stEl = document.getElementById("s2-status");
        stEl.textContent = s2.final_status;
        stEl.className = "badge " + (s2.final_status === "converged" ? "badge-ok" : "badge-warn");
        document.getElementById("s2-entities").textContent =
          s2.identified_entities.length ? "Entities: " + s2.identified_entities.join(", ") : "No entities converged";
        document.getElementById("s2-turns").innerHTML = s2.turns.map((t) => {
          const probeHtml = t.probe ? renderProbe(t.probe) : "";
          return `<div class="probe"><div class="probe-q">Turn ${t.turn} (${esc(t.decision.status)})</div><div class="probe-a">${esc(t.decision.reasoning)}</div>${probeHtml}</div>`;
        }).join("");

        const advChecks = s2.adversarial_checks || [];
        document.getElementById("s2-adv").innerHTML = advChecks.length
          ? `<div class="stage-title" style="font-size:0.95rem;">Adversarial Cross-Examination</div>` + advChecks.map((c) => {
              const b = c.corroborated ? `<span class="badge badge-ok">CORROBORATED</span>` : `<span class="badge badge-err">REJECTED</span>`;
              return `<div class="probe"><div class="probe-q">${b} ${esc(c.claim)}</div><div class="probe-a">Trap Q: ${esc(c.trap_question)}<br/>Trap A (${(c.trap_confidence*100).toFixed(1)}%): ${esc(c.trap_answer)}</div></div>`;
            }).join("")
          : "";

        const vp = data.trace.stage3.verification_probe;
        document.getElementById("s3-verify").innerHTML = vp
          ? renderProbe(vp)
          : `<p class="subtitle">No additional verification probe required.</p>`;

        results.classList.remove("hidden");
      } catch (err) {
        errBox.textContent = "Error: " + err.message;
        errBox.classList.remove("hidden");
      } finally {
        btn.disabled = false;
        btn.textContent = "Interrogate";
      }
    });

    const retForm = document.getElementById("retrieval-form");
    const retInput = document.getElementById("ret-query");
    const retSemantic = document.getElementById("ret-semantic");
    const retSearchBtn = document.getElementById("ret-search-btn");
    const retAskBtn = document.getElementById("ret-ask-btn");
    const retOutput = document.getElementById("ret-output");

    async function runRetrieval(mode) {
      const query = retInput.value.trim();
      if (!query) return;
      const semantic = retSemantic.checked;
      retSearchBtn.disabled = true;
      retAskBtn.disabled = true;
      retOutput.classList.remove("hidden");
      retOutput.innerHTML = `<p class="subtitle">Running ${mode}...</p>`;
      try {
        const res = await fetch(mode === "search" ? "/v1/search" : "/v1/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, semantic }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || ("HTTP " + res.status));
        if (mode === "search") {
          const hitsHtml = (data.hits || []).map((h, i) =>
            `<div class="probe"><div class="probe-q">[${i + 1}] ${esc(h.title)} <span class="badge badge-info">score=${Number(h.score).toFixed(4)}</span></div><div class="probe-a">${esc((h.text || "").slice(0, 220))}</div></div>`
          ).join("");
          retOutput.innerHTML = `<p class="subtitle">bm25_raw_top1=${Number(data.bm25_raw_top1).toFixed(2)} | abstain=${Boolean(data.abstention_recommended)}</p>${hitsHtml || "<p class='subtitle'>No hits.</p>"}`;
        } else {
          const badge = data.abstained ? `<span class="badge badge-warn">ABSTAINED</span>` : `<span class="badge badge-ok">GROUNDED</span>`;
          const cites = (data.citations || []).map((c) => `<li>[${c.ref}] ${esc(c.title)} (${esc(c.doc_id)})</li>`).join("");
          retOutput.innerHTML = `<p class="answer-box">${badge} ${esc(data.answer)}</p>${cites ? `<ul>${cites}</ul>` : ""}`;
        }
      } catch (err) {
        retOutput.innerHTML = `<p class="subtitle" style="color:var(--err);">Error: ${esc(err.message)}</p>`;
      } finally {
        retSearchBtn.disabled = false;
        retAskBtn.disabled = false;
      }
    }
    retSearchBtn.addEventListener("click", () => runRetrieval("search"));
    retForm.addEventListener("submit", (e) => { e.preventDefault(); runRetrieval("ask"); });
  </script>
</body>
</html>
"""


class InterrogateRequest(BaseModel):
    """Request body for `/v1/interrogate`."""

    query: str = Field(..., min_length=1)
    adversarial: bool = False


class ChatMessageIn(BaseModel):
    """Incoming chat message for `/v1/chat/completions`."""

    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionsRequest(BaseModel):
    """OpenAI-compatible `/v1/chat/completions` request payload."""

    model: str = "engram-memo"
    messages: list[ChatMessageIn] = Field(..., min_length=1)
    temperature: float = 0.0
    max_tokens: int | None = None


class SearchRequest(BaseModel):
    """Request body for `/v1/search`."""

    query: str = Field(..., min_length=1)
    index_dir: str | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    semantic: bool = False


class AskRequest(BaseModel):
    """Request body for `/v1/ask`."""

    query: str = Field(..., min_length=1)
    index_dir: str | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    semantic: bool = False
    local: bool | None = None
    max_tokens: int = Field(default=512, ge=1, le=4096)


class QAClientManager:
    """Thread-safe cache for reusing LocalChatClient and AsyncOpenAI clients cleanly."""

    def __init__(
        self,
        injected_client: Any = None,
        injected_model: str | None = None,
    ) -> None:
        self._injected_client = injected_client
        self._injected_model = injected_model
        self._clients: dict[tuple[str, str, str, str], Any] = {}
        self._openai_clients: list[AsyncOpenAI] = []

    def resolve(self, local_override: bool | None) -> tuple[Any, str]:
        if self._injected_client is not None:
            return self._injected_client, self._injected_model or "engram-qa"
        settings = get_settings()
        base_url = "local" if local_override is True else settings.em_base_url
        if local_override is False and base_url.strip().lower() == "local":
            raise ValueError("Cannot disable local mode when EM_BASE_URL is set to 'local'.")
        if base_url.strip().lower() == "local":
            model = (
                settings.em_model
                if "/" in settings.em_model and ":" not in settings.em_model
                else "Qwen/Qwen2.5-3B-Instruct"
            )
            key = ("local", "local", "", model)
            if key not in self._clients:
                self._clients[key] = LocalChatClient(model=model, max_tokens=512)
            return self._clients[key], model

        key = ("openai", base_url, settings.em_api_key, settings.em_model)
        if key not in self._clients:
            client = AsyncOpenAI(base_url=base_url, api_key=settings.em_api_key)
            self._clients[key] = client
            self._openai_clients.append(client)
        return self._clients[key], settings.em_model

    async def aclose(self) -> None:
        for client in self._openai_clients:
            await client.close()
        self._openai_clients.clear()
        self._clients.clear()


def _resolve_qa_client(
    local_override: bool | None,
    injected_client: Any,
    injected_model: str | None,
) -> tuple[Any, str]:
    return QAClientManager(injected_client, injected_model).resolve(local_override)


def create_app(
    engine: InterrogationEngine | None = None,
    model_name: str = "engram-memo",
    default_index_dir: Path | None = None,
    chat_client: Any = None,
    qa_model: str | None = None,
) -> FastAPI:
    """Create a FastAPI app wired to retrieval-first QA and optional legacy `InterrogationEngine`."""
    client_manager = QAClientManager(injected_client=chat_client, injected_model=qa_model)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await client_manager.aclose()

    app = FastAPI(
        title="engram-lm",
        version="1.0.0",
        description="Local-first code retrieval and grounded QA server.",
        lifespan=_lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def playground() -> HTMLResponse:
        return HTMLResponse(content=PLAYGROUND_HTML)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/search", response_model=SearchOutput)
    async def search(req: SearchRequest) -> SearchOutput:
        target_index = (
            Path(req.index_dir)
            if req.index_dir
            else (default_index_dir or get_settings().index_dir)
        )
        try:
            return run_index_search(
                query=req.query,
                index_dir=target_index,
                top_k=req.top_k,
                semantic=req.semantic,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SemanticUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/ask", response_model=GroundedAnswer)
    async def ask(req: AskRequest) -> GroundedAnswer:
        target_index = (
            Path(req.index_dir)
            if req.index_dir
            else (default_index_dir or get_settings().index_dir)
        )
        try:
            return await run_index_ask(
                query=req.query,
                index_dir=target_index,
                top_k=req.top_k,
                semantic=req.semantic,
                max_tokens=req.max_tokens,
                client_factory=lambda: client_manager.resolve(req.local),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except MalformedLLMResponseError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (
            SemanticUnavailableError,
            ImportError,
            OSError,
            APIConnectionError,
            httpx.ConnectError,
            ConnectionError,
            APIError,
        ) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/interrogate", response_model=InterrogationResult)
    async def interrogate(req: InterrogateRequest) -> InterrogationResult:
        if engine is None:
            raise HTTPException(
                status_code=503,
                detail="Legacy InterrogationEngine is not configured; use /v1/search or /v1/ask.",
            )
        return await engine.interrogate(req.query, adversarial=req.adversarial)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionsRequest) -> dict[str, Any]:
        if engine is None:
            raise HTTPException(
                status_code=503,
                detail="Legacy InterrogationEngine is not configured; use /v1/search or /v1/ask.",
            )
        user_messages = [m.content for m in req.messages if m.role == "user"]
        if not user_messages:
            raise HTTPException(status_code=400, detail="At least one user message is required.")
        query = user_messages[-1]
        result = await engine.interrogate(query)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result.answer,
                    },
                    "finish_reason": "stop",
                }
            ],
            "engram_trace": result.trace.model_dump(),
        }

    return app
