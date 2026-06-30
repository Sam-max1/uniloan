"""query_understanding/goal_state_detector.py

Defines what a correct terminal answer looks like for each intake type.
decision_engine.py (Phase 5) checks its proposed output against this before
allowing agent_runner.py to close out a case — an agent cannot emit
"approve" for an appeal intake type, for instance.
"""
from __future__ import annotations

from query_understanding.schemas import GoalState, IntakeType

_GOAL_STATES: dict[IntakeType, GoalState] = {
    IntakeType.NEW_APPLICATION: GoalState(
        intake_type=IntakeType.NEW_APPLICATION,
        terminal_state_description=(
            "A decision packet: approve, deny, or escalate, each carrying a "
            "risk band, a confidence score, and cited evidence for every "
            "compliance flag and risk factor."
        ),
        required_output_fields=[
            "decision",
            "risk_band",
            "confidence",
            "compliance_flags",
            "cited_evidence",
        ],
        allowed_decisions=["approve", "deny", "escalate"],
    ),
    IntakeType.AMENDMENT: GoalState(
        intake_type=IntakeType.AMENDMENT,
        terminal_state_description=(
            "A delta report comparing the original case's extracted terms, "
            "compliance flags, and risk band against the amended submission, "
            "plus a recommendation on whether the original decision still holds."
        ),
        required_output_fields=[
            "original_case_id",
            "changed_fields",
            "decision_still_valid",
            "updated_risk_band",
        ],
        allowed_decisions=["decision_unchanged", "re_decision_required", "escalate"],
    ),
    IntakeType.APPEAL: GoalState(
        intake_type=IntakeType.APPEAL,
        terminal_state_description=(
            "A resolved appeal outcome referencing the original decision, "
            "the borrower's stated grounds, and whether the original "
            "decision is upheld, overturned, or escalated to a senior "
            "underwriter."
        ),
        required_output_fields=[
            "original_case_id",
            "appeal_grounds",
            "outcome",
            "cited_evidence",
        ],
        allowed_decisions=["upheld", "overturned", "escalate"],
    ),
    IntakeType.AUDITOR_OVERRIDE_QUERY: GoalState(
        intake_type=IntakeType.AUDITOR_OVERRIDE_QUERY,
        terminal_state_description=(
            "A resolved log entry: the override record retrieved, with the "
            "original decision, the human correction, the reason given, and "
            "whether it has been reflected in episodic/long-term memory."
        ),
        required_output_fields=[
            "case_id",
            "override_record",
            "memory_update_status",
        ],
        allowed_decisions=["resolved", "not_found"],
    ),
}


def get_goal_state(intake_type: IntakeType) -> GoalState:
    return _GOAL_STATES[intake_type]


def validate_terminal_output(intake_type: IntakeType, output: dict) -> list[str]:
    """Returns a list of violations (empty list = valid). decision_engine.py
    calls this before allowing agent_runner.py to mark a case DECIDED.
    """
    goal_state = get_goal_state(intake_type)
    violations: list[str] = []

    missing_fields = [f for f in goal_state.required_output_fields if f not in output]
    if missing_fields:
        violations.append(f"Missing required output fields for {intake_type.value}: {missing_fields}")

    decision_value = output.get("decision") or output.get("outcome")
    if decision_value is not None and decision_value not in goal_state.allowed_decisions:
        violations.append(
            f"Decision '{decision_value}' is not valid for intake type "
            f"{intake_type.value}; allowed: {goal_state.allowed_decisions}"
        )

    return violations
