"""agents/review_synthesizer.py

Resolves contradictions and creates the final decision packet. Per
AGENTS.md: operates on working memory only — no fresh retrieval, no tools.
Synthesizes what Term Extractor, Compliance Checker, and Credit Risk Scorer
already produced.
"""
from __future__ import annotations

from memory.schemas import CaseState, CaseStatus
from query_understanding.schemas import IntakeType
from reasoning.decision_engine import decide_next_action
from reasoning.evidence_synthesizer import synthesize
from reasoning.schemas import DecisionAction, DecisionPacket


def _decide_approve_or_deny(case_state: CaseState) -> str:
    has_hard_violation = any(f.severity == "hard_violation" for f in case_state.compliance_flags)
    if has_hard_violation:
        return "deny"
    return "approve"


def run_review_synthesizer(
    case_state: CaseState, intake_type: IntakeType = IntakeType.NEW_APPLICATION
) -> tuple[CaseState, DecisionPacket | None]:
    merged_evidence, contradictions, counterfactuals = synthesize(case_state)
    case_state = case_state.model_copy(update={"contradictions": contradictions})

    decision_output = decide_next_action(case_state, intake_type)

    if decision_output.action == DecisionAction.ESCALATE:
        final_state = case_state.model_copy(
            update={"status": CaseStatus.ESCALATED, "decision": "escalate"}
        )
        return final_state, None

    decision = _decide_approve_or_deny(case_state)
    proposed_output = {
        "decision": decision,
        "risk_band": case_state.risk_band,
        "confidence": case_state.confidence,
        "compliance_flags": [f.model_dump() for f in case_state.compliance_flags],
        "cited_evidence": [c.model_dump() for c in merged_evidence],
    }

    final_check = decide_next_action(case_state, intake_type, proposed_output=proposed_output)
    if final_check.action != DecisionAction.RESPOND:
        final_state = case_state.model_copy(
            update={"status": CaseStatus.ESCALATED, "decision": "escalate"}
        )
        return final_state, None

    final_state = case_state.model_copy(update={"status": CaseStatus.DECIDED, "decision": decision})

    packet = DecisionPacket(
        case_id=case_state.case_id,
        borrower_id=case_state.borrower_id,
        decision=decision,
        risk_band=case_state.risk_band,
        confidence=case_state.confidence,
        compliance_flags=[f.model_dump() for f in case_state.compliance_flags],
        cited_evidence=merged_evidence,
        unresolved_contradictions=[c.model_dump() for c in contradictions if not c.resolved],
        counterfactuals=counterfactuals,
    )

    return final_state, packet
