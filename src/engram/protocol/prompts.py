"""Prompt templates for the 3-stage EM -> MEM interrogation protocol."""

from __future__ import annotations


def grounding_prompt(query: str, max_questions: int = 6) -> str:
    """Stage 1 (Grounding / Cast Wide): decompose query into K atomic sub-questions."""
    return f"""You are a frozen Executive Model querying a parametric Memory Model (MEM).
You have NO access to raw documents.

User Query:
"{query}"

Stage 1 — Grounding (Cast Wide):
Decompose the query into at most {max_questions} atomic, self-contained sub-questions that probe MEM for all relevant clues, entities, dates, and relationships.

Rules:
- Each sub-question must test ONE atomic fact or clue.
- Never use pronouns (he, she, it, they) or placeholders.
- Keep each question concise and direct.

Return strict JSON only:
{{"sub_questions": ["question 1", "question 2"]}}"""


def entity_identification_prompt(
    query: str,
    probes_summary: str,
    turns_remaining: int,
    dead_ends: list[str],
    prior_entities: list[str],
) -> str:
    """Stage 2 (Entity Identification / Converge): bounded multi-turn narrowing."""
    dead_end_block = (
        "\nDead-end questions (do NOT repeat these):\n"
        + "\n".join(f"- {q}" for q in dead_ends)
        if dead_ends
        else ""
    )
    entities_block = (
        "\nCandidate entities identified so far:\n"
        + "\n".join(f"- {e}" for e in prior_entities)
        if prior_entities
        else ""
    )
    return f"""You are running Stage 2 (Entity Identification / Converge) of the MeMo protocol.
You have {turns_remaining} turn(s) remaining.

Original Query:
"{query}"
{entities_block}{dead_end_block}

Retrieved (question, answer) pairs so far:
{probes_summary}

Instructions:
- Review the retrieved facts and identify exact named entities, dates, or causal links.
- Responses of "NOT_IN_CORPUS" or "I don't know" indicate a knowledge boundary: do NOT infer or fabricate facts from them.
- GENERIC-DESCRIPTION GUARDRAIL: If the retrieved facts only contain a generic noun phrase or category description (such as "the foundational security layer", "a photonic chip", "the lead architect", or "a European grant") instead of the concrete proper name, codename, protocol name, or alphanumeric ID requested by the query, you MUST NOT converge yet. Set `status` to `"NEED_MORE_INFO"` and issue a targeted `next_question` asking MEM for the exact proper name, codename, or identifier (for example: "What is the exact proper name or codename of the foundational security layer created for Project Helios?").
- Set `status` to `"converged"` ONLY if you have the concrete proper names, codenames, or exact identifiers needed to answer the query.
- Set `status` to `"exhaust"` if no productive follow-up remains, all probes returned "NOT_IN_CORPUS", or `turns_remaining` is 0.
- Otherwise set `status` to `"continue"` or `"NEED_MORE_INFO"` and provide ONE self-contained `next_question` embedding known entity names.

Return strict JSON only:
{{
  "status": "continue | NEED_MORE_INFO | converged | exhaust",
  "next_question": "self-contained follow-up question or null",
  "identified_entities": ["Entity A", "Entity B"],
  "known_facts": ["concise established fact 1"],
  "reasoning": "brief explanation"
}}"""


def answer_verification_prompt(
    query: str,
    identified_entities: list[str],
    known_facts: list[str],
    probes_summary: str,
) -> str:
    """Stage 3a (Answer Seeking — Verify): decide if one final verification probe is needed."""
    return f"""You are in Stage 3 (Answer Seeking — Verify) of the MeMo protocol.

Original Query:
"{query}"

Identified Entities: {identified_entities}
Known Facts: {known_facts}

All Retrieved Probes:
{probes_summary}

If a single final verification question to MEM is needed to confirm the exact answer, OR if the retrieved facts only mention a generic description (like "the foundational security layer") instead of a concrete proper name/codename/ID, set `needs_verification` to true and provide `verification_question` (100% self-contained, asking for the exact proper name/codename/ID and embedding confirmed entity names). Otherwise set `needs_verification` to false.

Return strict JSON only:
{{"needs_verification": false, "verification_question": null}}"""


def answer_synthesis_prompt(
    query: str,
    identified_entities: list[str],
    known_facts: list[str],
    probes_summary: str,
    conflicting_probes: bool = False,
) -> str:
    """Stage 3b (Answer Seeking — Synthesize): produce grounded final answer."""
    conflict_rule = (
        '\n- CRITICAL: Adversarial cross-examination rejected all candidate claims due to unresolved contradictions. Prefix `final_answer` with "[CONFLICTING PROBES] " and explain the conflict.'
        if conflicting_probes
        else ""
    )
    return f"""You are the frozen Executive Model synthesizing the final answer strictly from Memory Model (MEM) responses.

Original Query:
"{query}"

Identified Entities: {identified_entities}
Established Facts: {known_facts}

All Retrieved (question, answer) Pairs:
{probes_summary}

Instructions:
- Ground your answer strictly in the retrieved MEM facts above.
- Check constraint coverage across all clues in the original query.
- PROPER-NOUN GROUNDING: Never answer with a generic category label or description (such as "the foundational security layer" or "a European grant") when a specific proper noun, protocol name, codename, or alphanumeric ID exists in the retrieved facts - always output the exact identifier directly.
- If MEM returned "NOT_IN_CORPUS" or lacked the requested information, explicitly state that the information is not present in the memory adapter rather than guessing or fabricating facts.{conflict_rule}

Return strict JSON only:
{{
  "final_answer": "concise, accurate answer to the original query",
  "justification": "step-by-step constraint verification citing retrieved facts"
}}"""


def adversarial_trap_prompt(
    query: str,
    identified_entities: list[str],
    probes_summary: str,
) -> str:
    """Adversarial cross-examination: generate inverted trap probes for candidate claims."""
    return f"""You are performing adversarial cross-examination on facts retrieved from MEM.

Original Query:
"{query}"

Identified Entities: {identified_entities}

Retrieved Probes:
{probes_summary}

Task:
Select the 1-2 most critical factual claims needed to answer the query, and for each claim write a **corroboration trap question** that tests the exact same fact from an inverted or independent angle (for example, reversing subject and object, or asking about the surrounding event/role).

Return strict JSON only:
{{
  "traps": [
    {{
      "claim": "the candidate factual claim to verify",
      "trap_question": "100% self-contained inverted verification question"
    }}
  ]
}}"""


def adversarial_judge_prompt(
    claim: str,
    trap_question: str,
    trap_answer: str,
    trap_confidence: float,
) -> str:
    """Adversarial cross-examination: decide if the independent trap probe corroborates the claim."""
    return f"""Compare the candidate claim against an independent trap probe response from MEM.

Candidate Claim: "{claim}"
Trap Question: "{trap_question}"
Trap Answer (confidence={trap_confidence:.1%}): "{trap_answer}"

Does the trap answer corroborate the candidate claim without contradiction or abstention ("NOT_IN_CORPUS" / "I don't know")?

Return strict JSON only:
{{
  "corroborated": true,
  "reason": "brief explanation of agreement or contradiction"
}}"""


def adversarial_tiebreaker_prompt(
    claim: str,
    trap_question: str,
    trap_answer: str,
) -> str:
    """Generate a neutral forced-choice tie-breaker probe to resolve a contradiction."""
    return f"""An adversarial trap probe produced a potential contradiction with a candidate claim.

Candidate Claim: "{claim}"
Trap Question: "{trap_question}"
Trap Answer: "{trap_answer}"

Write ONE neutral, forced-choice tie-breaker question for MEM (without presupposing either side; for example: "Clarify whether X happened before or after Y, and state the exact dates.") to resolve the discrepancy.

Return strict JSON only:
{{"tiebreaker_question": "..."}}"""


def adversarial_tiebreaker_judge_prompt(
    claim: str,
    tiebreaker_question: str,
    tiebreaker_answer: str,
    tiebreaker_confidence: float,
) -> str:
    """Judge whether the neutral tie-breaker probe resolves in favor of the candidate claim."""
    return f"""Determine whether the neutral tie-breaker response from MEM resolves in favor of the candidate claim.

Candidate Claim: "{claim}"
Tie-Breaker Question: "{tiebreaker_question}"
Tie-Breaker Answer (confidence={tiebreaker_confidence:.1%}): "{tiebreaker_answer}"

Return strict JSON only:
{{
  "resolved": true,
  "reason": "brief explanation of how the tie-breaker resolved the conflict"
}}"""
