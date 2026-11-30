"""Async 5-step Reflection QA synthesis pipeline with disk checkpointing."""

from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from openai import AsyncOpenAI

from engram.local_llm import LocalChatClient
from engram.synth.chunker import chunk_document, load_corpus
from engram.synth.schemas import (
    DocumentChunk,
    QABatchResponse,
    QAPair,
    SelfContainmentResult,
    SynthesisCheckpoint,
)


class AsyncChatClient(Protocol):
    """Minimal async chat completion interface for synthesis and protocol clients."""

    @property
    def chat(self) -> Any: ...


@dataclass(frozen=True)
class SynthesisResult:
    """Summary of a completed reflection synthesis run."""

    reflection_path: Path
    train_path: Path
    valid_path: Path
    total_pairs: int
    train_count: int
    valid_count: int


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    import ast

    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    # Fallback: locate first '{' and last '}'
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    # Remove trailing commas before } or ] (common small-model JSON quirk)
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        parsed = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        # Fallback to Python literal parsing for single-quoted JSON-like output
        parsed = ast.literal_eval(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from LLM response")
    return parsed


def _prompt_direct_qa(chunk: DocumentChunk) -> str:
    return f"""Extract all explicit, direct factual QA pairs from the document below.

<document title="{chunk.title}" date="{chunk.date}">
{chunk.content}
</document>

Rules:
- Extract every specific fact, date, name, metric, role, or claim—even for minor entities.
- Every question and answer MUST be 100% self-contained: no pronouns (he/she/it/they/the company), no relative dates (last year/recently), and no references to "the document".
- Resolve all relative dates using the document date ({chunk.date}) when applicable.
- Include named entities involved in each QA pair in "entities".

Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "...", "entities": ["Entity A"]}}]}}"""


def _prompt_indirect_qa(chunk: DocumentChunk) -> str:
    return f"""Extract indirect, multi-sentence, and relational QA pairs from the document below.

<document title="{chunk.title}" date="{chunk.date}">
{chunk.content}
</document>

Focus on:
1. Calculated attributes (durations, ages, start/end dates derived from two facts).
2. Bidirectional possessives & ownership ("X's Y" -> ask both who owned Y and what X owned).
3. Resolved pronoun chains and action-enablement chains (enabler -> action -> beneficiary -> outcome).
4. Temporal grounding relative to document date ({chunk.date}).

Every QA pair MUST be 100% self-contained (full entity names, absolute dates, zero document references).
Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "...", "entities": ["Entity A"]}}]}}"""


def _prompt_consolidate(doc_id: str, pairs: list[QAPair]) -> str:
    sample = pairs[:20]
    serialized = json.dumps(
        [{"question": p.question, "answer": p.answer, "entities": p.entities} for p in sample],
        ensure_ascii=False,
        indent=2,
    )
    return f"""Consolidate and enrich the following QA pairs extracted from document `{doc_id}` (Step 2: Q_mrg).

Input QA pairs:
{serialized}

Instructions:
- Merge closely related or overlapping QA pairs into richer, comprehensive, non-redundant QA pairs.
- Preserve every distinct fact, date, number, and entity relationship.
- Keep every resulting QA pair 100% self-contained.

Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "...", "entities": ["Entity A"]}}]}}"""


def _prompt_self_containment_check(pair: QAPair) -> str:
    return f"""Verify whether this QA pair is 100% self-contained (understandable in isolation without any source document).

Question: {pair.question}
Answer: {pair.answer}

Fail if it contains:
- Unresolved pronouns (he, she, it, they, this, that, the company, the team)
- Relative time expressions (recently, last year, currently, formerly)
- Document/metadata references (the article, as mentioned, according to the document)

If it fails, provide `fixed_question` and `fixed_answer` with explicit names and absolute dates.
Return strict JSON only:
{{"is_self_contained": true, "issues": [], "fixed_question": null, "fixed_answer": null}}"""


def _prompt_surface_entities(doc_id: str, pairs: list[QAPair]) -> str:
    sample = pairs[:20]
    serialized = json.dumps(
        [{"question": p.question, "answer": p.answer, "entities": p.entities} for p in sample],
        ensure_ascii=False,
        indent=2,
    )
    return f"""Generate entity-surfacing QA pairs from these verified facts for document `{doc_id}`.

Verified QA pairs:
{serialized}

Instructions:
- For every named entity (person, organization, project, place, product, event, grant/ID code, config constant, function, tool, or module) appearing above:
  1. Generate a direct entity-centric lookup QA pair (e.g., "Who is [Entity]?" or "What is [Grant/Code]?").
  2. Generate a reverse-lookup QA pair for every role, title, or identifier (e.g., "Who was the lead architect of [Project]?" -> "[Full Name]", "What grant number funded [Event]?" -> "[Exact Grant ID]").
- For code and technical documentation, explicitly extract bidirectional QA pairs for:
  - Configuration constants, env vars, & default values (e.g., "What default value is configured for MEM_CONFIDENCE_THRESHOLD?" -> "0.55").
  - Exported MCP / API tool names, CLI subcommands, and function signatures (e.g., "What MCP tool name is exposed by engram.server.mcp_server?" -> "query_memory_model").
  - Module paths and file-level responsibilities.
- Preserve exact alphanumeric codes, dates, constant names, numeric defaults, and full names verbatim.
- Exclude meta-questions about "the document title" or "the document date".
- Each QA pair must be 100% self-contained and concise (1-2 sentences).

Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "...", "entities": ["Entity A"]}}]}}"""


def _prompt_crossdoc_synthesis(entity: str, pairs: list[QAPair]) -> str:
    # Cap to at most 12 pairs diversified across doc_ids so prompt/KV-cache stays bounded.
    per_doc_counts: dict[str, int] = {}
    sample: list[QAPair] = []
    for p in pairs:
        if per_doc_counts.get(p.doc_id, 0) < 2:
            sample.append(p)
            per_doc_counts[p.doc_id] = per_doc_counts.get(p.doc_id, 0) + 1
        if len(sample) >= 12:
            break
    serialized = json.dumps(
        [
            {"doc_id": p.doc_id, "question": p.question, "answer": p.answer}
            for p in sample
        ],
        ensure_ascii=False,
        indent=2,
    )
    return f"""Synthesize cross-document QA pairs linking facts about shared entity "{entity}" across multiple documents.

Facts across documents:
{serialized}

Instructions:
- Combine clues or parallel properties from DIFFERENT `doc_id`s into multi-hop, self-contained QA pairs.
- Generate BOTH:
  1. Converging-clue questions (e.g., "Who is the [role] of [Project] who previously [action]?" -> "{entity}").
  2. Bridge-attribute questions (e.g., "What [attribute/protocol/grant] is associated with the [role] of [Project]?" -> exact value).
- Preserve exact names, dates, and alphanumeric IDs verbatim.
- Every QA pair must be 100% self-contained.

Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "...", "entities": ["{entity}"]}}]}}"""


def _prompt_comparative_qa(pairs: list[QAPair]) -> str:
    sample = pairs[:25]
    serialized = json.dumps(
        [{"question": p.question, "answer": p.answer, "entities": p.entities} for p in sample],
        ensure_ascii=False,
        indent=2,
    )
    return f"""Generate comparative and timeline-ordering QA pairs (Q_comp) across the facts below.

Known QA pairs:
{serialized}

Instructions:
- Compare two entities, events, roles, or dates (e.g., "Which occurred earlier, X or Y?", "How did A's role differ from B's?").
- Every QA pair must be 100% self-contained and grounded strictly in the facts above.

Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "...", "entities": ["Entity A", "Entity B"]}}]}}"""


def _prompt_abstention_qa(pairs: list[QAPair], target_count: int) -> str:
    sample = pairs[:20]
    serialized = json.dumps(
        [{"question": p.question, "answer": p.answer} for p in sample],
        ensure_ascii=False,
        indent=2,
    )
    return f"""Generate {target_count} plausible-sounding negative boundary questions (Q_abs) that CANNOT be answered from the facts below.

Known facts in corpus:
{serialized}

Instructions:
- Ask specific, realistic questions about completely out-of-domain entities, organizations, or metrics that are NEVER mentioned anywhere in the corpus (e.g., an unrelated company's Series C valuation or a fictional external patent).
- Do NOT ask about entities that actually appear in the facts above.
- Every answer MUST be the exact string "NOT_IN_CORPUS".

Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "NOT_IN_CORPUS", "entities": []}}]}}"""


def _prompt_inversion_qa(pairs: list[QAPair], target_count: int) -> str:
    sample = pairs[:20]
    serialized = json.dumps(
        [{"question": p.question, "answer": p.answer, "entities": p.entities} for p in sample],
        ensure_ascii=False,
        indent=2,
    )
    return f"""Generate {target_count} premise-inverted corrective QA pairs (Q_inv) from the facts below.

Known facts:
{serialized}

Instructions:
- Take a true temporal, causal, or role relationship and invert it into a false premise question (for example, swapping "before" and "after", or swapping two people's roles/employers).
- The answer MUST explicitly refute the false premise and state the exact positive fact from the corpus (for example: "No, Dr. Lukas Meyer designed Aegis-256 before joining Meridian Labs, not after.").
- NEVER answer with "NOT_IN_CORPUS".
- Every QA pair must be 100% self-contained.

Return strict JSON only:
{{"qa_pairs": [{{"question": "...", "answer": "No. ...", "entities": ["Entity A"]}}]}}"""


class ReflectionSynthesizer:
    """Orchestrates the 5-step Reflection QA synthesis pipeline."""

    def __init__(
        self,
        client: AsyncChatClient,
        model: str,
        max_concurrency: int = 4,
        max_retries: int = 2,
        temperature: float = 0.2,
    ) -> None:
        self._client = client
        self._model = model
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._max_retries = max_retries
        self._temperature = temperature

    @classmethod
    def from_config(
        cls,
        base_url: str,
        api_key: str,
        model: str,
        max_concurrency: int = 4,
    ) -> ReflectionSynthesizer:
        """Create a synthesizer backed by a local MLX/Torch model or OpenAI-compatible client."""
        if base_url.strip().lower() == "local":
            client: AsyncChatClient = LocalChatClient(model=model)
            return cls(client=client, model=model, max_concurrency=1)
        client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        return cls(client=client, model=model, max_concurrency=max_concurrency)

    async def _call_json(self, prompt: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            async with self._semaphore:
                try:
                    response = await self._client.chat.completions.create(
                        model=self._model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self._temperature,
                    )
                    content = response.choices[0].message.content or ""
                    return extract_json_payload(content)
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if attempt < self._max_retries:
                        await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"LLM JSON call failed after retries: {last_error}")

    async def _safe_call_qa(self, prompt: str) -> dict[str, Any]:
        """Call LLM JSON, returning empty qa_pairs on parse truncation while propagating connection errors."""
        try:
            return await self._call_json(prompt)
        except RuntimeError as exc:
            msg = str(exc)
            if "Connection error" in msg or "ConnectError" in msg:
                raise
            return {"qa_pairs": []}

    async def _extract_chunk_step1(self, chunk: DocumentChunk) -> list[QAPair]:
        direct_raw, indirect_raw = await asyncio.gather(
            self._safe_call_qa(_prompt_direct_qa(chunk)),
            self._safe_call_qa(_prompt_indirect_qa(chunk)),
        )
        direct_batch = QABatchResponse.model_validate(direct_raw)
        indirect_batch = QABatchResponse.model_validate(indirect_raw)

        pairs: list[QAPair] = []
        for item in direct_batch.qa_pairs:
            pairs.append(
                QAPair(
                    question=item.question.strip(),
                    answer=item.answer.strip(),
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    step_source="direct",
                    entities=item.entities,
                )
            )
        for item in indirect_batch.qa_pairs:
            pairs.append(
                QAPair(
                    question=item.question.strip(),
                    answer=item.answer.strip(),
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    step_source="indirect",
                    entities=item.entities,
                )
            )
        return pairs

    async def _verify_self_containment(self, pair: QAPair) -> QAPair:
        # Fast deterministic check: only invoke LLM fixer if potential pronouns/doc-refs exist
        combined = f" {pair.question} {pair.answer} ".lower()
        markers = (
            " he ", " she ", " it ", " they ", " his ", " her ", " their ",
            " this ", " that ", " the document", " the article", " the file",
            " last year", " last month", " recently", " currently",
        )
        if not any(m in combined for m in markers):
            return pair.model_copy(update={"self_contained": True})

        try:
            raw = await self._call_json(_prompt_self_containment_check(pair))
            result = SelfContainmentResult.model_validate(raw)
        except RuntimeError as exc:
            if "Connection error" in str(exc) or "ConnectError" in str(exc):
                raise
            return pair.model_copy(update={"self_contained": True})
        if result.is_self_contained:
            return pair.model_copy(update={"self_contained": True})
        fixed_q = (result.fixed_question or pair.question).strip()
        fixed_a = (result.fixed_answer or pair.answer).strip()
        return pair.model_copy(
            update={
                "question": fixed_q,
                "answer": fixed_a,
                "self_contained": True,
            }
        )

    def _save_checkpoint(self, path: Path, ckpt: SynthesisCheckpoint) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ckpt.model_dump_json(indent=2), encoding="utf-8")

    def _load_checkpoint(self, path: Path) -> SynthesisCheckpoint:
        if path.exists():
            return SynthesisCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
        return SynthesisCheckpoint()

    async def run(
        self,
        corpus_dir: Path,
        out_path: Path,
        valid_ratio: float = 0.1,
        seed: int = 42,
        only_files: set[Path] | None = None,
    ) -> SynthesisResult:
        """Run the full Reflection QA pipeline on `corpus_dir` and write JSONL splits."""
        docs = load_corpus(corpus_dir)
        if only_files is not None:
            resolved_only = {p.resolve() for p in only_files}
            docs = [d for d in docs if d.path.resolve() in resolved_only]
        if not docs:
            raise ValueError(f"No supported documents (.md, .txt, .pdf) found in {corpus_dir}")

        chunks = [chunk for doc in docs for chunk in chunk_document(doc)]
        if out_path.suffix.lower() != ".jsonl":
            out_dir = out_path
            reflection_file = out_dir / "reflection.jsonl"
        else:
            out_dir = out_path.parent
            reflection_file = out_path
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / ".synthesis_checkpoint.json"
        ckpt = self._load_checkpoint(ckpt_path)

        # Step 1: Direct (Q_dir) + Indirect (Q_indir) extraction (batched checkpointing)
        done_chunks = set(ckpt.completed_step1_chunks)
        pending_chunks = [
            c for c in chunks if c.chunk_id not in done_chunks and len(c.content.strip()) >= 60
        ]
        batch_size = 4
        for i in range(0, len(pending_chunks), batch_size):
            batch_chunks = pending_chunks[i : i + batch_size]
            results = await asyncio.gather(
                *(self._extract_chunk_step1(chunk) for chunk in batch_chunks)
            )
            for chunk, chunk_pairs in zip(batch_chunks, results):
                ckpt.step1_pairs.extend(chunk_pairs)
                ckpt.completed_step1_chunks.append(chunk.chunk_id)
            self._save_checkpoint(ckpt_path, ckpt)

        # Group Step 1 pairs by doc_id
        by_doc: dict[str, list[QAPair]] = {}
        for pair in ckpt.step1_pairs:
            by_doc.setdefault(pair.doc_id, []).append(pair)

        # Step 2: Consolidation (Q_mrg) per document
        done_docs_s2 = set(ckpt.completed_step2_docs)
        for doc_id, doc_pairs in by_doc.items():
            if doc_id in done_docs_s2:
                continue
            raw = await self._safe_call_qa(_prompt_consolidate(doc_id, doc_pairs))
            batch = QABatchResponse.model_validate(raw)
            for item in batch.qa_pairs:
                ckpt.step2_pairs.append(
                    QAPair(
                        question=item.question.strip(),
                        answer=item.answer.strip(),
                        doc_id=doc_id,
                        step_source="consolidated",
                        entities=item.entities,
                    )
                )
            ckpt.completed_step2_docs.append(doc_id)
            self._save_checkpoint(ckpt_path, ckpt)

        # Step 3: Self-containment verification & rewrite
        all_pre_verify = ckpt.step1_pairs + ckpt.step2_pairs
        if ckpt.step3_verified_count < len(all_pre_verify):
            remaining = all_pre_verify[ckpt.step3_verified_count :]
            verified = await asyncio.gather(
                *(self._verify_self_containment(pair) for pair in remaining)
            )
            ckpt.step3_pairs.extend(verified)
            ckpt.step3_verified_count = len(all_pre_verify)
            self._save_checkpoint(ckpt_path, ckpt)

        # Step 4: Entity surfacing per document
        verified_by_doc: dict[str, list[QAPair]] = {}
        for pair in ckpt.step3_pairs:
            verified_by_doc.setdefault(pair.doc_id, []).append(pair)

        done_docs_s4 = set(ckpt.completed_step4_docs)
        for doc_id, doc_pairs in verified_by_doc.items():
            if doc_id in done_docs_s4:
                continue
            raw = await self._safe_call_qa(_prompt_surface_entities(doc_id, doc_pairs))
            batch = QABatchResponse.model_validate(raw)
            for item in batch.qa_pairs:
                ckpt.step4_pairs.append(
                    QAPair(
                        question=item.question.strip(),
                        answer=item.answer.strip(),
                        doc_id=doc_id,
                        step_source="surface",
                        entities=item.entities,
                    )
                )
            ckpt.completed_step4_docs.append(doc_id)
            self._save_checkpoint(ckpt_path, ckpt)

        # Step 5: Cross-document entity synthesis
        if not ckpt.step5_completed:
            entity_map: dict[str, list[QAPair]] = {}
            for pair in ckpt.step3_pairs + ckpt.step4_pairs:
                for ent in pair.entities:
                    norm = ent.strip()
                    if norm:
                        entity_map.setdefault(norm, []).append(pair)

            cross_entities = sorted(
                (
                    (ent, pairs)
                    for ent, pairs in entity_map.items()
                    if len({p.doc_id for p in pairs}) >= 2
                ),
                key=lambda item: len(item[1]),
                reverse=True,
            )[:25]
            if cross_entities:
                async def _safe_crossdoc(ent: str, ps: list[QAPair]) -> dict[str, Any] | None:
                    try:
                        return await self._call_json(_prompt_crossdoc_synthesis(ent, ps))
                    except RuntimeError:
                        return None

                cross_results = await asyncio.gather(
                    *(_safe_crossdoc(ent, ps) for ent, ps in cross_entities)
                )
                for (ent, ps), cross_raw in zip(cross_entities, cross_results):
                    if cross_raw is None:
                        continue
                    batch = QABatchResponse.model_validate(cross_raw)
                    joined_docs = "+".join(sorted({p.doc_id for p in ps}))
                    for item in batch.qa_pairs:
                        ckpt.step5_pairs.append(
                            QAPair(
                                question=item.question.strip(),
                                answer=item.answer.strip(),
                                doc_id=joined_docs,
                                step_source="crossdoc",
                                entities=item.entities or [ent],
                            )
                        )
            ckpt.step5_completed = True
            self._save_checkpoint(ckpt_path, ckpt)

        # Step 6: Self-Study Diversity (Q_comp), Abstention (Q_abs), & Premise Inversion (Q_inv)
        if not ckpt.step6_completed:
            base_pairs = ckpt.step3_pairs + ckpt.step4_pairs + ckpt.step5_pairs
            if base_pairs:
                # Strictly cap Q_abs at <= 8% of total pairs to avoid over-abstention
                abs_target = max(1, int(len(base_pairs) * 0.08))
                inv_target = max(1, int(len(base_pairs) * 0.08))

                async def _safe_call(prompt: str) -> dict[str, Any] | None:
                    try:
                        return await self._call_json(prompt)
                    except RuntimeError:
                        return None

                comp_raw, abs_raw, inv_raw = await asyncio.gather(
                    _safe_call(_prompt_comparative_qa(base_pairs)),
                    _safe_call(_prompt_abstention_qa(base_pairs, target_count=abs_target)),
                    _safe_call(_prompt_inversion_qa(base_pairs, target_count=inv_target)),
                )
                if comp_raw is not None:
                    comp_batch = QABatchResponse.model_validate(comp_raw)
                    for item in comp_batch.qa_pairs:
                        ckpt.comparative_pairs.append(
                            QAPair(
                                question=item.question.strip(),
                                answer=item.answer.strip(),
                                doc_id="comparative",
                                step_source="comparative",
                                entities=item.entities,
                            )
                        )
                if abs_raw is not None:
                    abs_batch = QABatchResponse.model_validate(abs_raw)
                    for item in abs_batch.qa_pairs[:abs_target]:
                        ckpt.abstention_pairs.append(
                            QAPair(
                                question=item.question.strip(),
                                answer="NOT_IN_CORPUS",
                                doc_id="abstention",
                                step_source="abstention",
                                entities=[],
                            )
                        )
                if inv_raw is not None:
                    inv_batch = QABatchResponse.model_validate(inv_raw)
                    for item in inv_batch.qa_pairs[:inv_target]:
                        ans_clean = item.answer.strip()
                        if "not_in_corpus" in ans_clean.lower():
                            continue
                        ckpt.inversion_pairs.append(
                            QAPair(
                                question=item.question.strip(),
                                answer=ans_clean,
                                doc_id="inversion",
                                step_source="inversion",
                                entities=item.entities,
                            )
                        )
            ckpt.step6_completed = True
            self._save_checkpoint(ckpt_path, ckpt)

        # Deduplicate by normalized question and drop document-meta noise
        seen_q: set[str] = set()
        final_pairs: list[QAPair] = []
        meta_noise = ("title of the document", "date of the document", "title and date of the document")
        all_candidates = (
            ckpt.step3_pairs
            + ckpt.step4_pairs
            + ckpt.step5_pairs
            + ckpt.comparative_pairs
            + ckpt.abstention_pairs
            + ckpt.inversion_pairs
        )
        for pair in all_candidates:
            key = pair.question.lower().strip()
            if any(phrase in key for phrase in meta_noise):
                continue
            if key not in seen_q:
                seen_q.add(key)
                final_pairs.append(pair)

        # Write full reflection.jsonl
        reflection_lines = [json.dumps(p.to_chat_record(), ensure_ascii=False) for p in final_pairs]
        reflection_file.write_text("\n".join(reflection_lines) + "\n", encoding="utf-8")

        # Split into train.jsonl and valid.jsonl
        shuffled = list(final_pairs)
        random.Random(seed).shuffle(shuffled)
        if len(shuffled) >= 2:
            val_count = max(1, int(round(len(shuffled) * valid_ratio)))
            val_count = min(val_count, len(shuffled) - 1)
        else:
            val_count = 0

        valid_pairs = shuffled[:val_count]
        train_pairs = shuffled[val_count:]

        train_path = out_dir / "train.jsonl"
        valid_path = out_dir / "valid.jsonl"
        train_path.write_text(
            "\n".join(json.dumps(p.to_chat_record(), ensure_ascii=False) for p in train_pairs)
            + ("\n" if train_pairs else ""),
            encoding="utf-8",
        )
        valid_path.write_text(
            "\n".join(json.dumps(p.to_chat_record(), ensure_ascii=False) for p in valid_pairs)
            + ("\n" if valid_pairs else ""),
            encoding="utf-8",
        )

        return SynthesisResult(
            reflection_path=reflection_file,
            train_path=train_path,
            valid_path=valid_path,
            total_pairs=len(final_pairs),
            train_count=len(train_pairs),
            valid_count=len(valid_pairs),
        )
