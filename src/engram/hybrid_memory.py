"""Zero-LoRA Grounded Iterative Hybrid Memory prototype."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from engram.evals.framework import (
    BM25Retriever,
    HybridRetriever,
    IndexedChunk,
    VectorRAGRetriever,
    build_chunks_from_corpus,
)

ITERATIVE_SYSTEM_PROMPT = (
    "You are a strict evidence-grounded question-answering assistant.\n"
    "Answer ONLY from the provided context snippets. Pay strict attention to entity names, "
    "versions, and scope—never attribute attributes of a legacy, deprecated, or distinct system "
    "(such as Polaris v2) to the target system (such as Borealis v4.2).\n\n"
    "Respond in EXACTLY ONE of these three formats:\n"
    "1. If the snippets contain enough evidence to answer:\n"
    "   ANSWER: <concise direct answer> [cite: <doc_id#chunk_id>, ...]\n"
    "2. If a snippet points to a related entity/component/document needed to finish answering, "
    "and that document is missing from the snippets:\n"
    "   NEED_HOP: <short targeted search query for the missing entity or document>\n"
    "3. If the corpus snippets do not support answering the question:\n"
    "   NOT_IN_CORPUS"
)

FINAL_HOP_SYSTEM_PROMPT = (
    "You are a strict evidence-grounded question-answering assistant.\n"
    "Answer ONLY from the provided context snippets. Pay strict attention to entity names, "
    "versions, and scope—never attribute attributes of a legacy, deprecated, or distinct system "
    "to the target system.\n\n"
    "Respond in EXACTLY ONE of these two formats:\n"
    "1. ANSWER: <concise direct answer> [cite: <doc_id#chunk_id>, ...]\n"
    "2. NOT_IN_CORPUS"
)

_NEED_HOP_RE = re.compile(r"^\s*NEED_HOP\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"^\s*ANSWER\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_CITE_RE = re.compile(r"\[cite\s*:\s*([^\]]+)\]", re.IGNORECASE)
_NOT_IN_CORPUS_RE = re.compile(r"\bNOT_IN_CORPUS\b", re.IGNORECASE)


class IterativeAnswer(BaseModel):
    """Structured output and provenance trace for a grounded iterative query."""

    answer: str
    abstained: bool = False
    citations: list[str] = Field(default_factory=list)
    hops_used: int = 1
    follow_up_query: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    citation_verified: bool = False
    latency_ms: float = 0.0


def _format_context(
    chunks: list[tuple[str, IndexedChunk]],
    max_context_chars: int = 12000,
) -> str:
    return "\n\n".join(
        f"[{cid}] ({ch.title} / doc:{ch.doc_id})\n{ch.text}"
        for cid, ch in chunks
    )[:max_context_chars]


def _extract_citations(
    raw_text: str,
    valid_chunks: list[tuple[str, IndexedChunk]],
) -> list[str]:
    valid_chunk_ids = {cid for cid, _ in valid_chunks}
    valid_doc_ids = {ch.doc_id for _, ch in valid_chunks}
    found: list[str] = []
    for match in _CITE_RE.finditer(raw_text):
        for part in re.split(r"[,;\s]+", match.group(1).strip()):
            token = part.strip("[]() ")
            if not token:
                continue
            if token in valid_chunk_ids or token in valid_doc_ids:
                if token not in found:
                    found.append(token)
    return found


def _parse_final_response(
    raw_text: str,
    valid_chunks: list[tuple[str, IndexedChunk]],
) -> tuple[str, bool, list[str], bool]:
    text = raw_text.strip()
    if not text or _NOT_IN_CORPUS_RE.search(text):
        return "NOT_IN_CORPUS", True, [], False

    ans_match = _ANSWER_RE.match(text)
    body = ans_match.group(1).strip() if ans_match else text
    citations = _extract_citations(body, valid_chunks)
    clean_answer = _CITE_RE.sub("", body).strip()
    if not clean_answer or _NOT_IN_CORPUS_RE.search(clean_answer):
        return "NOT_IN_CORPUS", True, [], False

    # Require at least one verified citation to a retrieved chunk/doc_id;
    # if the model omitted citations or cited nonexistent IDs, treat as unverified abstention.
    if not citations:
        return "NOT_IN_CORPUS", True, [], False

    return clean_answer, False, citations, True


class GroundedIterativeMemory:
    """Zero-LoRA grounded iterative hybrid retriever + citation-verified reader."""

    def __init__(
        self,
        corpus_dir: Path,
        client: Any,
        model: str,
        top_k: int = 5,
        max_hops: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 256,
        max_context_chars: int = 12000,
        timeout_s: float = 45.0,
    ) -> None:
        self.chunks = build_chunks_from_corpus(corpus_dir)
        self.chunk_ids = [f"{ch.doc_id}#{i}" for i, ch in enumerate(self.chunks)]
        self.retriever = HybridRetriever(
            BM25Retriever(self.chunks),
            VectorRAGRetriever(self.chunks),
        )
        self.client = client
        self.model = model
        self.top_k = top_k
        self.max_hops = max(1, max_hops)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_context_chars = max_context_chars
        self.timeout_s = timeout_s

    async def _call_reader(self, system_prompt: str, user_prompt: str) -> str:
        resp = await asyncio.wait_for(
            self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            ),
            timeout=self.timeout_s,
        )
        return (resp.choices[0].message.content or "").strip()

    async def query(self, question: str) -> IterativeAnswer:
        t0 = time.perf_counter()
        hits1 = self.retriever.retrieve(question, top_k=self.top_k)
        chunks1: list[tuple[str, IndexedChunk]] = [
            (self.chunk_ids[idx], self.chunks[idx]) for idx, _ in hits1
        ]
        if not chunks1:
            return IterativeAnswer(
                answer="NOT_IN_CORPUS",
                abstained=True,
                hops_used=1,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        ctx1 = _format_context(chunks1, max_context_chars=self.max_context_chars)
        try:
            raw1 = await self._call_reader(
                ITERATIVE_SYSTEM_PROMPT,
                f"Context:\n{ctx1}\n\nQuestion: {question}",
            )
        except Exception as exc:  # noqa: BLE001
            return IterativeAnswer(
                answer=f"[ERROR] {type(exc).__name__}: {exc}",
                abstained=False,
                hops_used=1,
                retrieved_chunk_ids=[cid for cid, _ in chunks1],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        hop_match = _NEED_HOP_RE.match(raw1)
        if hop_match and self.max_hops >= 2:
            follow_up = hop_match.group(1).strip().splitlines()[0].strip()
            hits2 = self.retriever.retrieve(follow_up, top_k=self.top_k)
            seen_ids = {cid for cid, _ in chunks1}
            merged: list[tuple[str, IndexedChunk]] = []
            for idx, _ in hits2:
                cid = self.chunk_ids[idx]
                if cid not in seen_ids:
                    merged.append((cid, self.chunks[idx]))
                    seen_ids.add(cid)
            # Place newly retrieved hop chunks first so they are not truncated, followed by initial chunks
            merged_chunks = merged + chunks1
            ctx2 = _format_context(merged_chunks, max_context_chars=self.max_context_chars)
            try:
                raw2 = await self._call_reader(
                    FINAL_HOP_SYSTEM_PROMPT,
                    f"Context:\n{ctx2}\n\nQuestion: {question}",
                )
            except Exception as exc:  # noqa: BLE001
                return IterativeAnswer(
                    answer=f"[ERROR] {type(exc).__name__}: {exc}",
                    abstained=False,
                    hops_used=2,
                    follow_up_query=follow_up,
                    retrieved_chunk_ids=[cid for cid, _ in merged_chunks],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            answer, abstained, citations, verified = _parse_final_response(raw2, merged_chunks)
            return IterativeAnswer(
                answer=answer,
                abstained=abstained,
                citations=citations,
                hops_used=2,
                follow_up_query=follow_up,
                retrieved_chunk_ids=[cid for cid, _ in merged_chunks],
                citation_verified=verified,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        answer, abstained, citations, verified = _parse_final_response(raw1, chunks1)
        return IterativeAnswer(
            answer=answer,
            abstained=abstained,
            citations=citations,
            hops_used=1,
            retrieved_chunk_ids=[cid for cid, _ in chunks1],
            citation_verified=verified,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
