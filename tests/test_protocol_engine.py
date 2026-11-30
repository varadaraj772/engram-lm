"""Tests for the 3-stage InterrogationEngine state machine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest

from engram.protocol.engine import InterrogationEngine


@dataclass
class _MockMessage:
    content: str


@dataclass
class _MockChoice:
    message: _MockMessage


@dataclass
class _MockResponse:
    choices: list[_MockChoice]


class _MockEMCompletions:
    def __init__(self, max_stage2_turns: int = 2) -> None:
        self.stage2_calls = 0
        self.max_stage2_turns = max_stage2_turns

    async def create(self, **kwargs: Any) -> _MockResponse:
        prompt = kwargs["messages"][0]["content"]

        if "Stage 1 — Grounding" in prompt:
            payload: dict[str, Any] = {
                "sub_questions": [
                    "Who is the lead architect of Project Helios?",
                    "What cryptography protocol was adopted by Project Helios?",
                ]
            }
            return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])

        if "Stage 2 (Entity Identification / Converge)" in prompt:
            self.stage2_calls += 1
            if self.stage2_calls < self.max_stage2_turns:
                payload = {
                    "status": "continue",
                    "next_question": "Which cryptography protocol did Dr. Lukas Meyer design before joining Meridian Labs?",
                    "identified_entities": ["Dr. Lukas Meyer", "Project Helios"],
                    "known_facts": ["Dr. Lukas Meyer is the lead architect of Project Helios."],
                    "reasoning": "Need Dr. Lukas Meyer's prior cryptography protocol.",
                }
            else:
                payload = {
                    "status": "converged",
                    "next_question": None,
                    "identified_entities": ["Dr. Lukas Meyer", "Aegis-256"],
                    "known_facts": [
                        "Dr. Lukas Meyer is the lead architect of Project Helios.",
                        "Dr. Lukas Meyer designed Aegis-256 in 2022.",
                    ],
                    "reasoning": "All required entities and facts are confirmed.",
                }
            return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])

        if "Stage 3 (Answer Seeking — Verify)" in prompt:
            payload = {
                "needs_verification": True,
                "verification_question": "In what year did Dr. Lukas Meyer design Aegis-256?",
            }
            return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])

        # Stage 3 synthesis
        payload = {
            "final_answer": "Aegis-256",
            "justification": "Dr. Lukas Meyer led Project Helios and designed Aegis-256 in 2022.",
        }
        return _MockResponse([_MockChoice(_MockMessage(json.dumps(payload)))])


class _MockEMChat:
    def __init__(self, max_stage2_turns: int = 2) -> None:
        self.completions = _MockEMCompletions(max_stage2_turns=max_stage2_turns)


class _MockEMClient:
    def __init__(self, max_stage2_turns: int = 2) -> None:
        self.chat = _MockEMChat(max_stage2_turns=max_stage2_turns)


class _MockMEMClient:
    def __init__(self) -> None:
        self.queries: list[tuple[str, float]] = []

    async def query(self, question: str, temperature: float = 0.0) -> str:
        self.queries.append((question, temperature))
        q_lower = question.lower()
        if "lead architect" in q_lower:
            return "Dr. Lukas Meyer is the lead architect of Project Helios."
        if "adopted by project helios" in q_lower:
            return "I don't know."
        if "design before joining" in q_lower:
            return "Dr. Lukas Meyer designed Aegis-256 in 2022."
        if "what year" in q_lower:
            return "2022."
        return "I don't know."


@pytest.mark.asyncio
async def test_three_stage_interrogation_converges() -> None:
    em = _MockEMClient(max_stage2_turns=2)
    mem = _MockMEMClient()
    engine = InterrogationEngine(
        em_client=em,
        em_model="mock-em",
        mem_client=mem,
        max_grounding_questions=4,
        max_entity_turns=3,
    )

    result = await engine.interrogate(
        "Which cryptography protocol did the lead architect of Project Helios design before joining Meridian Labs?"
    )

    assert result.answer == "Aegis-256"
    assert len(result.trace.stage1.probes) == 2
    assert result.trace.stage2.final_status == "converged"
    assert len(result.trace.stage2.turns) == 2
    assert "Dr. Lukas Meyer" in result.trace.stage2.identified_entities
    assert result.trace.stage3.verification_probe is not None
    assert result.trace.stage3.verification_probe.answer == "2022."
    # Every MEM probe must be stateless at temperature 0.0
    assert all(temp == 0.0 for _, temp in mem.queries)


@pytest.mark.asyncio
async def test_stage2_respects_max_turns_bound() -> None:
    em = _MockEMClient(max_stage2_turns=99)  # always asks to continue
    mem = _MockMEMClient()
    engine = InterrogationEngine(
        em_client=em,
        em_model="mock-em",
        mem_client=mem,
        max_entity_turns=2,
    )

    result = await engine.interrogate("Who led Project Helios?")
    assert len(result.trace.stage2.turns) == 2
    assert result.trace.stage2.final_status == "max_turns"
