"""Grounded one-shot QA synthesis over `CodeRetriever` evidence."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from engram.retrieval.engine import CodeRetriever, RetrievalHit, RetrievalResult
from engram.retrieval.semantic import OnnxBgeEncoder
from engram.retrieval.store import IndexStore, LoadedIndex

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_CITE_REF_RE = re.compile(r"\[(\d+)\]")


class MalformedLLMResponseError(RuntimeError):
    """Raised when the synthesis LLM returns an empty, missing, or malformed response."""


class AsyncChatCompletions(Protocol):
    """Minimal async chat completions protocol compatible with OpenAI and LocalChatClient."""

    async def create(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> Any: ...


class AsyncChatClient(Protocol):
    """Minimal async chat client protocol."""

    @property
    def chat(self) -> Any: ...


class SearchOutput(BaseModel):
    """Stable machine-readable JSON output for `engram search`."""

    query: str
    index_dir: str
    generation_id: str
    semantic_enabled: bool
    bm25_raw_top1: float
    abstention_recommended: bool
    hits: list[RetrievalHit] = Field(default_factory=list)


class GroundedCitation(BaseModel):
    """Source reference linking a grounded answer back to a retrieved chunk."""

    ref: int
    doc_id: str
    title: str
    chunk_index: int
    score: float
    ast_injected: bool = False


class GroundedAnswer(BaseModel):
    """Stable output for one-shot grounded `engram ask --index`."""

    query: str
    answer: str
    abstained: bool
    bm25_raw_top1: float
    semantic_enabled: bool
    generation_id: str | None = None
    model: str | None = None
    citations: list[GroundedCitation] = Field(default_factory=list)
    hits: list[RetrievalHit] = Field(default_factory=list)


def build_grounded_messages(query: str, hits: list[RetrievalHit]) -> list[dict[str, str]]:
    """Build a single-pass grounded synthesis prompt with numbered evidence."""
    evidence_blocks = []
    for idx, hit in enumerate(hits, start=1):
        evidence_blocks.append(
            f"[{idx}] title={hit.title} | doc_id={hit.doc_id} | chunk={hit.chunk_index}\n"
            f"{hit.text}"
        )
    evidence_str = "\n\n---\n\n".join(evidence_blocks)
    system_prompt = (
        "You are a precise code and technical documentation assistant. "
        "Answer the user's question using ONLY the provided evidence snippets. "
        "Cite supporting evidence inline using [1], [2], etc. "
        "If the evidence does not contain enough information to answer, abstain.\n"
        'Respond strictly as JSON: {"answer": "<answer with [N] citations or NOT_IN_CORPUS>", '
        '"citations": [<int 1-based ref>], "abstained": <bool>}.'
    )
    user_prompt = f"Question: {query}\n\nEvidence:\n{evidence_str}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _citations_from_refs(refs: list[int], hits: list[RetrievalHit]) -> list[GroundedCitation]:
    seen: set[int] = set()
    out: list[GroundedCitation] = []
    for ref in refs:
        if 1 <= ref <= len(hits) and ref not in seen:
            seen.add(ref)
            h = hits[ref - 1]
            out.append(
                GroundedCitation(
                    ref=ref,
                    doc_id=h.doc_id,
                    title=h.title,
                    chunk_index=h.chunk_index,
                    score=h.score,
                    ast_injected=h.ast_injected,
                )
            )
    return out


def parse_grounded_llm_response(
    raw_text: str,
    hits: list[RetrievalHit],
) -> tuple[str, list[GroundedCitation], bool]:
    """Parse JSON or plain-text grounded synthesis output, rejecting malformed payloads."""
    stripped = raw_text.strip()
    if not stripped:
        raise MalformedLLMResponseError("LLM returned an empty response.")

    fence_match = _JSON_FENCE_RE.search(stripped)
    candidate_json = fence_match.group(1).strip() if fence_match else stripped
    looks_like_json = fence_match is not None or candidate_json.startswith(("{", "["))

    if looks_like_json:
        try:
            payload = json.loads(candidate_json)
        except json.JSONDecodeError as exc:
            raise MalformedLLMResponseError(f"Malformed JSON from LLM: {exc}") from exc

        if not isinstance(payload, dict) or "answer" not in payload:
            raise MalformedLLMResponseError(
                "Malformed LLM JSON payload: expected an object with an 'answer' field."
            )

        answer = str(payload["answer"]).strip()
        if not answer:
            raise MalformedLLMResponseError("Malformed LLM JSON payload: 'answer' is empty.")

        abstained = bool(payload.get("abstained", False)) or answer.upper() == "NOT_IN_CORPUS"
        if abstained:
            return "NOT_IN_CORPUS", [], True

        raw_cites = payload.get("citations", [])
        refs: list[int] = []
        if isinstance(raw_cites, list):
            for item in raw_cites:
                if isinstance(item, int) and not isinstance(item, bool):
                    refs.append(item)
        if not refs:
            refs = [int(m) for m in _CITE_REF_RE.findall(answer)]
        citations = _citations_from_refs(refs, hits)
        if not citations and hits:
            # Grounded synthesis still attaches top retrieved hit if model omitted explicit [N]
            citations = _citations_from_refs([1], hits)
        return answer, citations, False

    if stripped.upper() == "NOT_IN_CORPUS":
        return "NOT_IN_CORPUS", [], True

    refs = [int(m) for m in _CITE_REF_RE.findall(stripped)]
    citations = _citations_from_refs(refs, hits)
    if not citations and hits:
        citations = _citations_from_refs([1], hits)
    return stripped, citations, False


async def answer_grounded_query(
    query: str,
    loaded: LoadedIndex,
    retriever: CodeRetriever,
    chat_client: AsyncChatClient | None,
    model: str | None = None,
    top_k: int = 8,
    max_tokens: int = 512,
) -> GroundedAnswer:
    """Run retrieval, raw-BM25 abstention check, and one-shot grounded synthesis."""
    if not loaded.chunks:
        return GroundedAnswer(
            query=query,
            answer="NOT_IN_CORPUS",
            abstained=True,
            bm25_raw_top1=0.0,
            semantic_enabled=retriever.semantic_enabled,
            generation_id=loaded.generation_id,
            model=model,
            citations=[],
            hits=[],
        )

    retrieval_res = retriever.search(query, top_k=top_k)
    if retrieval_res.abstention_recommended or not retrieval_res.hits:
        return GroundedAnswer(
            query=query,
            answer="NOT_IN_CORPUS",
            abstained=True,
            bm25_raw_top1=retrieval_res.bm25_raw_top1,
            semantic_enabled=retriever.semantic_enabled,
            generation_id=loaded.generation_id,
            model=model,
            citations=[],
            hits=retrieval_res.hits,
        )

    if chat_client is None or not model:
        raise ValueError("chat_client and model are required when synthesis is not abstained.")

    messages = build_grounded_messages(query, retrieval_res.hits)
    response = await chat_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
    )
    choices = getattr(response, "choices", None)
    if not choices:
        raise MalformedLLMResponseError("LLM returned no completion choices.")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise MalformedLLMResponseError("LLM completion message content is missing or non-text.")

    answer, citations, abstained = parse_grounded_llm_response(content, retrieval_res.hits)
    return GroundedAnswer(
        query=query,
        answer=answer,
        abstained=abstained,
        bm25_raw_top1=retrieval_res.bm25_raw_top1,
        semantic_enabled=retriever.semantic_enabled,
        generation_id=loaded.generation_id,
        model=model,
        citations=citations,
        hits=retrieval_res.hits,
    )


def _default_encoder_factory() -> OnnxBgeEncoder:
    return OnnxBgeEncoder()


def run_index_search(
    query: str,
    index_dir: Path,
    top_k: int = 8,
    semantic: bool = False,
    encoder_factory: Callable[[], OnnxBgeEncoder] | None = None,
) -> SearchOutput:
    """Load `index_dir`, run `CodeRetriever.search`, and return `SearchOutput`."""
    store = IndexStore(index_dir)
    loaded = store.load()
    if not loaded.chunks:
        return SearchOutput(
            query=query,
            index_dir=str(index_dir),
            generation_id=loaded.generation_id,
            semantic_enabled=semantic,
            bm25_raw_top1=0.0,
            abstention_recommended=True,
            hits=[],
        )

    encoder = (encoder_factory or _default_encoder_factory)() if semantic else None
    try:
        retriever = CodeRetriever.from_loaded_index(
            loaded,
            semantic_encoder=encoder,
            store=store if semantic else None,
        )
        res = retriever.search(query, top_k=top_k)
    finally:
        if encoder is not None:
            encoder.unload()

    return SearchOutput(
        query=res.query,
        index_dir=str(index_dir),
        generation_id=loaded.generation_id,
        semantic_enabled=semantic,
        bm25_raw_top1=res.bm25_raw_top1,
        abstention_recommended=res.abstention_recommended,
        hits=res.hits,
    )


async def run_index_ask(
    query: str,
    index_dir: Path,
    chat_client: AsyncChatClient | None = None,
    model: str | None = None,
    top_k: int = 8,
    semantic: bool = False,
    max_tokens: int = 512,
    client_factory: Callable[[], tuple[AsyncChatClient, str]] | None = None,
    encoder_factory: Callable[[], OnnxBgeEncoder] | None = None,
) -> GroundedAnswer:
    """Run retrieval, raw-BM25 abstention check, and single-pass grounded synthesis."""
    store = IndexStore(index_dir)
    loaded = store.load()
    if not loaded.chunks:
        return GroundedAnswer(
            query=query,
            answer="NOT_IN_CORPUS",
            abstained=True,
            bm25_raw_top1=0.0,
            semantic_enabled=semantic,
            generation_id=loaded.generation_id,
            model=model,
            citations=[],
            hits=[],
        )

    encoder = (encoder_factory or _default_encoder_factory)() if semantic else None
    try:
        retriever = CodeRetriever.from_loaded_index(
            loaded,
            semantic_encoder=encoder,
            store=store if semantic else None,
        )
        retrieval_res: RetrievalResult = retriever.search(query, top_k=top_k)
    finally:
        if encoder is not None:
            encoder.unload()

    if retrieval_res.abstention_recommended or not retrieval_res.hits:
        return GroundedAnswer(
            query=query,
            answer="NOT_IN_CORPUS",
            abstained=True,
            bm25_raw_top1=retrieval_res.bm25_raw_top1,
            semantic_enabled=semantic,
            generation_id=loaded.generation_id,
            model=model,
            citations=[],
            hits=retrieval_res.hits,
        )

    resolved_client = chat_client
    resolved_model = model
    if resolved_client is None or not resolved_model:
        if client_factory is None:
            raise ValueError("chat_client and model (or client_factory) are required for synthesis.")
        resolved_client, resolved_model = client_factory()

    messages = build_grounded_messages(query, retrieval_res.hits)
    response = await resolved_client.chat.completions.create(
        model=resolved_model,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
    )
    choices = getattr(response, "choices", None)
    if not choices:
        raise MalformedLLMResponseError("LLM returned no completion choices.")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise MalformedLLMResponseError("LLM completion message content is missing or non-text.")

    answer, citations, abstained = parse_grounded_llm_response(content, retrieval_res.hits)
    return GroundedAnswer(
        query=query,
        answer=answer,
        abstained=abstained,
        bm25_raw_top1=retrieval_res.bm25_raw_top1,
        semantic_enabled=semantic,
        generation_id=loaded.generation_id,
        model=resolved_model,
        citations=citations,
        hits=retrieval_res.hits,
    )
