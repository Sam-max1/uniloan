"""query_understanding/intent_classifier.py

Classifies an incoming intake before any retrieval or agent runs. Per
CLAUDE.md's design guidance: this stage runs first because a
misclassification here (e.g. treating an amendment as a fresh application)
causes every downstream agent to lose continuity with the original case.

Rule-based first: explicit structural signals (a referenced case_id, an
appeal flag, an auditor token) are unambiguous and should not be left to an
LLM. The LLM fallback only resolves the case where free-text intake notes
are the only signal available.
"""
from __future__ import annotations

import json
import os

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from query_understanding.schemas import IntakeClassification, IntakeType

_AMBIGUOUS_CLASSIFICATION_SYSTEM_PROMPT = """You classify an incoming small-business \
loan intake into exactly one category based on its free-text note, when no \
structural field (case reference, appeal flag, auditor token) resolved it.

Categories: new_application, amendment, appeal, auditor_override_query.

Rules:
- If the note describes submitting financial information for the first time, it is new_application.
- If the note references changing or correcting a prior submission, it is amendment.
- If the note explicitly contests a decision already made, it is appeal.
- If the note is from internal staff reviewing a past decision, it is auditor_override_query.
- Output ONLY valid JSON: {"intake_type": str, "confidence": float, "rationale": str}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _classify_via_llm(free_text_note: str) -> dict:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        system=_AMBIGUOUS_CLASSIFICATION_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": free_text_note}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def classify_intake(raw_intake: dict) -> IntakeClassification:
    """raw_intake is the parsed intake envelope from session_manager.py,
    expected to optionally carry: case_id_reference, appeal_flag,
    auditor_token, free_text_note.
    """
    if raw_intake.get("auditor_token"):
        return IntakeClassification(
            intake_type=IntakeType.AUDITOR_OVERRIDE_QUERY,
            confidence=1.0,
            related_case_id=raw_intake.get("case_id_reference"),
            rationale="Structural signal: auditor_token present.",
        )

    if raw_intake.get("appeal_flag"):
        if not raw_intake.get("case_id_reference"):
            raise ValueError("Appeal intake missing required case_id_reference.")
        return IntakeClassification(
            intake_type=IntakeType.APPEAL,
            confidence=1.0,
            related_case_id=raw_intake["case_id_reference"],
            rationale="Structural signal: appeal_flag present with case reference.",
        )

    if raw_intake.get("case_id_reference"):
        return IntakeClassification(
            intake_type=IntakeType.AMENDMENT,
            confidence=1.0,
            related_case_id=raw_intake["case_id_reference"],
            rationale="Structural signal: case_id_reference present without appeal_flag.",
        )

    free_text_note = raw_intake.get("free_text_note", "")
    if not free_text_note:
        return IntakeClassification(
            intake_type=IntakeType.NEW_APPLICATION,
            confidence=1.0,
            related_case_id=None,
            rationale="No structural signal and no free-text note: default to new application.",
        )

    try:
        parsed = _classify_via_llm(free_text_note)
        return IntakeClassification(
            intake_type=IntakeType(parsed["intake_type"]),
            confidence=float(parsed["confidence"]),
            related_case_id=None,
            rationale=parsed["rationale"],
        )
    except Exception:
        # Persistent classification failure defaults to new_application —
        # the safer failure direction is to start a fresh case for human
        # review, not to silently misroute as an amendment to a case that
        # may not exist.
        return IntakeClassification(
            intake_type=IntakeType.NEW_APPLICATION,
            confidence=0.0,
            related_case_id=None,
            rationale="LLM classification failed; defaulted to new_application for manual triage.",
        )
