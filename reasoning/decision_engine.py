"""reasoning/decision_engine.py

Determines next action: respond, retrieve more, use tool, escalate, or ask
for clarification. Escalation thresholds are hard gates, not suggestions —
per CLAUDE.md, no auto-decision is permitted when any of them trip.
"""
from __future__ import annotations

import os

from memory.schemas import CaseState
from query_understanding.goal_state_detector import validate_terminal_output
from query_understanding.schemas import IntakeType
from reasoning.schemas import DecisionAction, DecisionEngineOutput

_CONFIDENCE_THRESHOLD = float(os.environ.get("ESCALATION_CONFIDENCE_THRESHOLD", "0.75"))


def _has_unresolved_contradiction(case_state: CaseState) -> bool:
    return any(not c.resolved for c in case_state.contradictions)


def _has_hard_policy_violation(case_state: CaseState) -> bool:
    return any(f.severity == "hard_violation" for f in case_state.compliance_flags)


def decide_next_action(
    case_state: CaseState, intake_type: IntakeType, proposed_output: dict | None = None
) -> DecisionEngineOutput:
    """Called by Review Synthesizer (and by individual agents that can
    short-circuit, e.g. Compliance Checker on a hard violation) to decide
    what happens next.
    """
    if _has_hard_policy_violation(case_state):
        return DecisionEngineOutput(
            action=DecisionAction.ESCALATE,
            rationale="Hard policy violation found by Compliance Checker.",
            escalation_reason="hard_policy_violation",
        )

    if case_state.risk_band == "High":
        return DecisionEngineOutput(
            action=DecisionAction.ESCALATE,
            rationale="Risk band assessed as High.",
            escalation_reason="high_risk_band",
        )

    if case_state.confidence is not None and case_state.confidence < _CONFIDENCE_THRESHOLD:
        return DecisionEngineOutput(
            action=DecisionAction.ESCALATE,
            rationale=f"Confidence {case_state.confidence:.2f} below threshold {_CONFIDENCE_THRESHOLD}.",
            escalation_reason="low_confidence",
        )

    if _has_unresolved_contradiction(case_state):
        return DecisionEngineOutput(
            action=DecisionAction.ESCALATE,
            rationale="Unresolved contradiction between Term Extractor and Compliance Checker.",
            escalation_reason="unresolved_contradiction",
        )

    low_confidence_terms = [t for t in case_state.extracted_terms if t.confidence < 0.6]
    if low_confidence_terms:
        field_names = ", ".join(t.field_name for t in low_confidence_terms)
        return DecisionEngineOutput(
            action=DecisionAction.RETRIEVE_MORE,
            rationale=f"Term Extractor confidence below 0.6 for: {field_names}.",
        )

    if proposed_output is not None:
        violations = validate_terminal_output(intake_type, proposed_output)
        if violations:
            return DecisionEngineOutput(
                action=DecisionAction.ASK_CLARIFICATION,
                rationale="; ".join(violations),
            )

    return DecisionEngineOutput(
        action=DecisionAction.RESPOND,
        rationale="No escalation trigger fired; terminal output is valid for intake type.",
    )
