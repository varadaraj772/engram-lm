"""3-stage MeMo interrogation engine with polygraph telemetry & adversarial mode."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from engram.local_llm import LocalChatClient
from engram.protocol.calibration import calibrate_confidence
from engram.protocol.memory_client import MemoryModelClient, ProbeResult
from engram.protocol.prompts import (
    adversarial_judge_prompt,
    adversarial_tiebreaker_judge_prompt,
    adversarial_tiebreaker_prompt,
    adversarial_trap_prompt,
    answer_synthesis_prompt,
    answer_verification_prompt,
    entity_identification_prompt,
    grounding_prompt,
)
from engram.shared_mlx import SharedMLXHandle
from engram.synth.pipeline import AsyncChatClient, extract_json_payload


class QAProbe(BaseModel):
    """Single stateless (question, answer) probe sent to MEM."""

    stage: Literal["stage1_grounding", "stage2_entity", "stage3_verify", "stage2_adversarial"]
    question: str
    answer: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    calibrated_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    low_confidence: bool = False
    adapter_name: str | None = None
    cached: bool = False


class Stage1Trace(BaseModel):
    """Stage 1 (Grounding / Cast Wide) execution trace."""

    sub_questions: list[str]
    probes: list[QAProbe]


class EntityTurnDecision(BaseModel):
    """Structured JSON decision emitted by EM in each Stage 2 turn."""

    status: Literal["continue", "NEED_MORE_INFO", "converged", "exhaust"]
    next_question: str | None = None
    identified_entities: list[str] = Field(default_factory=list)
    known_facts: list[str] = Field(default_factory=list)
    reasoning: str = ""


class EntityTurn(BaseModel):
    """Single turn in the Stage 2 Entity Identification loop."""

    turn: int
    decision: EntityTurnDecision
    probe: QAProbe | None = None


class AdversarialCheck(BaseModel):
    """Result of an adversarial corroboration trap probe."""

    claim: str
    trap_question: str
    trap_answer: str
    trap_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    corroborated: bool
    reason: str = ""
    tiebreaker_question: str | None = None
    tiebreaker_answer: str | None = None


class Stage2Trace(BaseModel):
    """Stage 2 (Entity Identification / Converge) execution trace."""

    turns: list[EntityTurn] = Field(default_factory=list)
    final_status: Literal["converged", "exhaust", "max_turns"]
    identified_entities: list[str] = Field(default_factory=list)
    known_facts: list[str] = Field(default_factory=list)
    adversarial_checks: list[AdversarialCheck] = Field(default_factory=list)


class Stage3Trace(BaseModel):
    """Stage 3 (Answer Seeking / Verify & Synthesize) execution trace."""

    verification_probe: QAProbe | None = None
    final_answer: str
    justification: str


class InterrogationTrace(BaseModel):
    """Complete structured trace across all 3 stages."""

    query: str
    adversarial: bool = False
    stage1: Stage1Trace
    stage2: Stage2Trace
    stage3: Stage3Trace


class InterrogationResult(BaseModel):
    """Final output returned by `InterrogationEngine.interrogate`."""

    answer: str
    justification: str
    trace: InterrogationTrace


class _GroundingResponse(BaseModel):
    sub_questions: list[str] = Field(default_factory=list)


class _VerificationResponse(BaseModel):
    needs_verification: bool = False
    verification_question: str | None = None


class _SynthesisResponse(BaseModel):
    final_answer: str
    justification: str = ""


class _TrapItem(BaseModel):
    claim: str
    trap_question: str


class _TrapBatch(BaseModel):
    traps: list[_TrapItem] = Field(default_factory=list)


class _JudgeResponse(BaseModel):
    corroborated: bool = False
    reason: str = ""


class _TiebreakerPromptResponse(BaseModel):
    tiebreaker_question: str = ""


class _TiebreakerJudgeResponse(BaseModel):
    resolved: bool = False
    reason: str = ""


def _is_idk(answer: str) -> bool:
    lower = answer.lower()
    return "i don't know" in lower or "not_in_corpus" in lower


def _format_probes(probes: list[QAProbe]) -> str:
    if not probes:
        return "(none)"
    lines: list[str] = []
    for p in probes:
        conf_tag = f"[{p.confidence:.1%} confidence"
        if p.low_confidence:
            conf_tag += " - LOW CONFIDENCE"
        if p.adapter_name:
            conf_tag += f", cartridge={p.adapter_name}"
        conf_tag += "]"
        lines.append(f"[{p.stage}] {conf_tag}\nQ: {p.question}\nA: {p.answer}")
    return "\n\n".join(lines)


class InterrogationEngine:
    """Orchestrates the frozen Executive Model (EM) querying MEM over 3 stages."""

    def __init__(
        self,
        em_client: AsyncChatClient,
        em_model: str,
        mem_client: MemoryModelClient,
        max_grounding_questions: int = 6,
        max_entity_turns: int = 3,
        dead_end_threshold: int = 2,
        confidence_threshold: float = 0.55,
    ) -> None:
        self._em_client = em_client
        self._em_model = em_model
        self._mem_client = mem_client
        self._max_grounding_questions = max_grounding_questions
        self._max_entity_turns = max_entity_turns
        self._dead_end_threshold = dead_end_threshold
        self._confidence_threshold = confidence_threshold

    @classmethod
    def from_config(
        cls,
        em_base_url: str,
        em_api_key: str,
        em_model: str,
        mem_client: MemoryModelClient,
        max_grounding_questions: int = 6,
        max_entity_turns: int = 3,
        dead_end_threshold: int = 2,
        confidence_threshold: float = 0.55,
        shared_handle: SharedMLXHandle | None = None,
    ) -> InterrogationEngine:
        """Construct an InterrogationEngine using a local MLX/Torch model or OpenAI client."""
        if em_base_url.strip().lower() == "local":
            em_client: AsyncChatClient = LocalChatClient(
                model=em_model, shared_handle=shared_handle
            )
        else:
            em_client = AsyncOpenAI(base_url=em_base_url, api_key=em_api_key)
        return cls(
            em_client=em_client,
            em_model=em_model,
            mem_client=mem_client,
            max_grounding_questions=max_grounding_questions,
            max_entity_turns=max_entity_turns,
            dead_end_threshold=dead_end_threshold,
            confidence_threshold=confidence_threshold,
        )

    async def _probe_mem(
        self,
        stage: Literal["stage1_grounding", "stage2_entity", "stage3_verify", "stage2_adversarial"],
        question: str,
        probe_cache: dict[str, QAProbe] | None = None,
    ) -> QAProbe:
        cache_key = question.strip().lower()
        if probe_cache is not None and cache_key in probe_cache:
            cached = probe_cache[cache_key]
            return cached.model_copy(update={"stage": stage, "cached": True})

        if hasattr(self._mem_client, "query_with_confidence"):
            res: ProbeResult = await self._mem_client.query_with_confidence(
                question, temperature=0.0
            )
            answer = res.answer
            confidence = res.confidence
            adapter_name = res.adapter_name
        else:
            answer = await self._mem_client.query(question, temperature=0.0)
            confidence = 1.0
            adapter_name = None

        cal_conf = calibrate_confidence(confidence)
        probe = QAProbe(
            stage=stage,
            question=question,
            answer=answer,
            confidence=confidence,
            calibrated_confidence=cal_conf,
            low_confidence=(confidence < self._confidence_threshold),
            adapter_name=adapter_name,
            cached=False,
        )
        if probe_cache is not None:
            probe_cache[cache_key] = probe
        return probe

    async def _call_em_json(self, prompt: str, temperature: float = 0.0) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(3):
            temp = temperature if attempt == 0 else max(temperature, 0.2)
            response = await self._em_client.chat.completions.create(
                model=self._em_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
            )
            content = response.choices[0].message.content or ""
            try:
                return extract_json_payload(content)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        raise RuntimeError(f"EM JSON call failed after retries: {last_error}")

    async def _run_adversarial_pass(
        self,
        query: str,
        identified_entities: list[str],
        all_probes: list[QAProbe],
    ) -> list[AdversarialCheck]:
        """Generate corroboration trap probes and filter claims to corroborated facts."""
        trap_raw = await self._call_em_json(
            adversarial_trap_prompt(
                query=query,
                identified_entities=identified_entities,
                probes_summary=_format_probes(all_probes),
            ),
            temperature=0.0,
        )
        trap_batch = _TrapBatch.model_validate(trap_raw)
        if not trap_batch.traps:
            return []

        trap_probes = await asyncio.gather(
            *(self._probe_mem("stage2_adversarial", item.trap_question) for item in trap_batch.traps)
        )
        all_probes.extend(trap_probes)

        checks: list[AdversarialCheck] = []
        for item, t_probe in zip(trap_batch.traps, trap_probes):
            if _is_idk(t_probe.answer):
                # Trap phrasing wasn't memorized; run one neutral confirmation probe before rejecting
                confirm_q = f"Confirm whether {item.claim}"
                confirm_probe = await self._probe_mem("stage2_adversarial", confirm_q)
                all_probes.append(confirm_probe)
                if _is_idk(confirm_probe.answer) or confirm_probe.low_confidence:
                    checks.append(
                        AdversarialCheck(
                            claim=item.claim,
                            trap_question=item.trap_question,
                            trap_answer=t_probe.answer,
                            trap_confidence=t_probe.confidence,
                            corroborated=False,
                            reason="Trap probe and neutral confirmation probe both abstained or were low-confidence.",
                            tiebreaker_question=confirm_q,
                            tiebreaker_answer=confirm_probe.answer,
                        )
                    )
                    continue
                tb_judge_raw = await self._call_em_json(
                    adversarial_tiebreaker_judge_prompt(
                        claim=item.claim,
                        tiebreaker_question=confirm_q,
                        tiebreaker_answer=confirm_probe.answer,
                        tiebreaker_confidence=confirm_probe.confidence,
                    ),
                    temperature=0.0,
                )
                tb_judge = _TiebreakerJudgeResponse.model_validate(tb_judge_raw)
                checks.append(
                    AdversarialCheck(
                        claim=item.claim,
                        trap_question=item.trap_question,
                        trap_answer=t_probe.answer,
                        trap_confidence=t_probe.confidence,
                        corroborated=tb_judge.resolved,
                        reason=tb_judge.reason,
                        tiebreaker_question=confirm_q,
                        tiebreaker_answer=confirm_probe.answer,
                    )
                )
                continue

            if t_probe.low_confidence:
                checks.append(
                    AdversarialCheck(
                        claim=item.claim,
                        trap_question=item.trap_question,
                        trap_answer=t_probe.answer,
                        trap_confidence=t_probe.confidence,
                        corroborated=False,
                        reason="Trap probe fell below confidence threshold.",
                    )
                )
                continue

            judge_raw = await self._call_em_json(
                adversarial_judge_prompt(
                    claim=item.claim,
                    trap_question=item.trap_question,
                    trap_answer=t_probe.answer,
                    trap_confidence=t_probe.confidence,
                ),
                temperature=0.0,
            )
            judge = _JudgeResponse.model_validate(judge_raw)
            if judge.corroborated:
                checks.append(
                    AdversarialCheck(
                        claim=item.claim,
                        trap_question=item.trap_question,
                        trap_answer=t_probe.answer,
                        trap_confidence=t_probe.confidence,
                        corroborated=True,
                        reason=judge.reason,
                    )
                )
                continue

            # Run one neutral forced-choice tie-breaker probe before rejecting
            tb_prompt_raw = await self._call_em_json(
                adversarial_tiebreaker_prompt(
                    claim=item.claim,
                    trap_question=item.trap_question,
                    trap_answer=t_probe.answer,
                ),
                temperature=0.0,
            )
            tb_q = _TiebreakerPromptResponse.model_validate(tb_prompt_raw).tiebreaker_question.strip()
            if not tb_q:
                checks.append(
                    AdversarialCheck(
                        claim=item.claim,
                        trap_question=item.trap_question,
                        trap_answer=t_probe.answer,
                        trap_confidence=t_probe.confidence,
                        corroborated=False,
                        reason=judge.reason,
                    )
                )
                continue

            tb_probe = await self._probe_mem("stage2_adversarial", tb_q)
            all_probes.append(tb_probe)
            if _is_idk(tb_probe.answer) or tb_probe.low_confidence:
                checks.append(
                    AdversarialCheck(
                        claim=item.claim,
                        trap_question=item.trap_question,
                        trap_answer=t_probe.answer,
                        trap_confidence=t_probe.confidence,
                        corroborated=False,
                        reason=f"{judge.reason} Tie-breaker abstained or was low-confidence.",
                        tiebreaker_question=tb_q,
                        tiebreaker_answer=tb_probe.answer,
                    )
                )
                continue

            tb_judge_raw = await self._call_em_json(
                adversarial_tiebreaker_judge_prompt(
                    claim=item.claim,
                    tiebreaker_question=tb_q,
                    tiebreaker_answer=tb_probe.answer,
                    tiebreaker_confidence=tb_probe.confidence,
                ),
                temperature=0.0,
            )
            tb_judge = _TiebreakerJudgeResponse.model_validate(tb_judge_raw)
            checks.append(
                AdversarialCheck(
                    claim=item.claim,
                    trap_question=item.trap_question,
                    trap_answer=t_probe.answer,
                    trap_confidence=t_probe.confidence,
                    corroborated=tb_judge.resolved,
                    reason=tb_judge.reason or judge.reason,
                    tiebreaker_question=tb_q,
                    tiebreaker_answer=tb_probe.answer,
                )
            )
        return checks

    async def interrogate(
        self,
        query: str,
        adversarial: bool = False,
        depth: Literal["fast", "standard", "deep"] = "standard",
    ) -> InterrogationResult:
        """Execute Stage 1 (Grounding), Stage 2 (Converge), and Stage 3 (Synthesize)."""
        probe_cache: dict[str, QAProbe] = {}

        # ------------------------------------------------------------------
        # Stage 1: Grounding (Cast Wide) — stateless parallel probes at T=0.0
        # ------------------------------------------------------------------
        g_raw = await self._call_em_json(
            grounding_prompt(query, max_questions=self._max_grounding_questions),
            temperature=0.0,
        )
        g_parsed = _GroundingResponse.model_validate(g_raw)
        sub_questions = [
            q.strip() for q in g_parsed.sub_questions if q.strip()
        ][: self._max_grounding_questions]
        if not sub_questions:
            sub_questions = [query]

        all_probes: list[QAProbe] = []
        for q in sub_questions:
            all_probes.append(await self._probe_mem("stage1_grounding", q, probe_cache=probe_cache))
        stage1_trace = Stage1Trace(sub_questions=sub_questions, probes=list(all_probes))

        idk_counts: dict[str, int] = {}
        for p in all_probes:
            if _is_idk(p.answer) or p.low_confidence:
                idk_counts[p.question] = idk_counts.get(p.question, 0) + 1

        # ------------------------------------------------------------------
        # Stage 2: Entity Identification (Converge) — bounded multi-turn loop
        # ------------------------------------------------------------------
        s2_turns: list[EntityTurn] = []
        identified_entities: list[str] = []
        known_facts: list[str] = []
        final_s2_status: Literal["converged", "exhaust", "max_turns"] = "max_turns"

        has_confident_s1 = any(
            not _is_idk(p.answer) and not p.low_confidence for p in all_probes
        )
        if depth == "fast" and has_confident_s1 and not adversarial:
            final_s2_status = "converged"
            known_facts = [
                p.answer for p in all_probes if not _is_idk(p.answer) and not p.low_confidence
            ]
        else:
            for turn_idx in range(1, self._max_entity_turns + 1):
                turns_remaining = self._max_entity_turns - turn_idx
                dead_ends = [q for q, cnt in idk_counts.items() if cnt >= self._dead_end_threshold]

                decision_raw = await self._call_em_json(
                    entity_identification_prompt(
                        query=query,
                        probes_summary=_format_probes(all_probes),
                        turns_remaining=turns_remaining,
                        dead_ends=dead_ends,
                        prior_entities=identified_entities,
                    ),
                    temperature=0.0,
                )
                decision = EntityTurnDecision.model_validate(decision_raw)
                if decision.identified_entities:
                    identified_entities = decision.identified_entities
                if decision.known_facts:
                    known_facts = decision.known_facts

                if decision.status in ("converged", "exhaust"):
                    final_s2_status = decision.status
                    s2_turns.append(EntityTurn(turn=turn_idx, decision=decision, probe=None))
                    break

                next_q = (decision.next_question or "").strip()
                if not next_q or next_q in dead_ends:
                    final_s2_status = "exhaust"
                    s2_turns.append(EntityTurn(turn=turn_idx, decision=decision, probe=None))
                    break

                probe = await self._probe_mem("stage2_entity", next_q, probe_cache=probe_cache)
                all_probes.append(probe)
                if _is_idk(probe.answer) or probe.low_confidence:
                    idk_counts[next_q] = idk_counts.get(next_q, 0) + 1
                s2_turns.append(EntityTurn(turn=turn_idx, decision=decision, probe=probe))

        adversarial_checks: list[AdversarialCheck] = []
        if adversarial:
            adversarial_checks = await self._run_adversarial_pass(
                query=query,
                identified_entities=identified_entities,
                all_probes=all_probes,
            )
            corroborated_claims = [c.claim for c in adversarial_checks if c.corroborated]
            if adversarial_checks:
                known_facts = corroborated_claims

        stage2_trace = Stage2Trace(
            turns=s2_turns,
            final_status=final_s2_status,
            identified_entities=identified_entities,
            known_facts=known_facts,
            adversarial_checks=adversarial_checks,
        )

        # ------------------------------------------------------------------
        # Stage 3: Answer Seeking (Verify & Synthesize)
        # ------------------------------------------------------------------
        verification_probe: QAProbe | None = None
        skip_verify = depth == "fast"
        if not skip_verify:
            verify_raw = await self._call_em_json(
                answer_verification_prompt(
                    query=query,
                    identified_entities=identified_entities,
                    known_facts=known_facts,
                    probes_summary=_format_probes(all_probes),
                ),
                temperature=0.0,
            )
            verify = _VerificationResponse.model_validate(verify_raw)
            if verify.needs_verification and verify.verification_question:
                vq = verify.verification_question.strip()
                verification_probe = await self._probe_mem(
                    "stage3_verify", vq, probe_cache=probe_cache
                )
                all_probes.append(verification_probe)

        conflicting_probes = bool(adversarial and adversarial_checks and not known_facts)
        synth_raw = await self._call_em_json(
            answer_synthesis_prompt(
                query=query,
                identified_entities=identified_entities,
                known_facts=known_facts,
                probes_summary=_format_probes(all_probes),
                conflicting_probes=conflicting_probes,
            ),
            temperature=0.0,
        )
        synth = _SynthesisResponse.model_validate(synth_raw)
        final_answer = synth.final_answer
        if conflicting_probes and not final_answer.startswith("[CONFLICTING PROBES]"):
            final_answer = f"[CONFLICTING PROBES] {final_answer}"

        stage3_trace = Stage3Trace(
            verification_probe=verification_probe,
            final_answer=final_answer,
            justification=synth.justification,
        )
        trace = InterrogationTrace(
            query=query,
            adversarial=adversarial,
            stage1=stage1_trace,
            stage2=stage2_trace,
            stage3=stage3_trace,
        )
        return InterrogationResult(
            answer=final_answer,
            justification=synth.justification,
            trace=trace,
        )
