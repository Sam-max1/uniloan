"""query_understanding/case_continuity.py

UNILOAN has no applicant-facing chat thread, so "conversational state
tracking" takes the form of case-ID continuity: an amendment or appeal must
resolve against the original case's working-memory snapshot (if it's still
in-flight) or its episodic summary (if already decided), not start from
nothing. Getting this wrong means Compliance Checker re-evaluates an
amendment with no awareness of what was already flagged.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from memory import memory_manager, working_memory
from memory.schemas import CaseState, EpisodicCaseSummary
from query_understanding.schemas import IntakeClassification, IntakeType


@dataclass
class ResolvedCaseReference:
    case_id: str
    is_new_case: bool
    prior_working_state: CaseState | None
    prior_episodic_summary: EpisodicCaseSummary | None


def _new_case_id() -> str:
    return f"case_{uuid.uuid4().hex[:12]}"


def resolve_case_reference(
    classification: IntakeClassification, borrower_id: str
) -> ResolvedCaseReference:
    """Resolves the case_id an intake should attach to.

    - NEW_APPLICATION: always a fresh case_id.
    - AMENDMENT / APPEAL: must resolve to classification.related_case_id.
      Checks working memory first (case still in-flight), then episodic
      memory (case already decided). Raises if neither has a record — an
      amendment to a nonexistent case is a data integrity problem, not
      something to silently paper over by starting fresh.
    - AUDITOR_OVERRIDE_QUERY: resolves the same way as amendment/appeal,
      but a missing case is a valid "not_found" outcome (see
      goal_state_detector.py), not an error.
    """
    if classification.intake_type == IntakeType.NEW_APPLICATION:
        return ResolvedCaseReference(
            case_id=_new_case_id(),
            is_new_case=True,
            prior_working_state=None,
            prior_episodic_summary=None,
        )

    case_id = classification.related_case_id
    if not case_id:
        raise ValueError(
            f"Intake type {classification.intake_type} requires a related_case_id."
        )

    prior_working_state = working_memory.working_read(case_id)
    prior_episodic_summary = None
    if prior_working_state is None:
        prior_episodic_summary = _find_episodic_summary(case_id, borrower_id)

    if (
        prior_working_state is None
        and prior_episodic_summary is None
        and classification.intake_type != IntakeType.AUDITOR_OVERRIDE_QUERY
    ):
        raise ValueError(
            f"No working or episodic record found for case_id={case_id}; "
            f"cannot process {classification.intake_type.value}."
        )

    return ResolvedCaseReference(
        case_id=case_id,
        is_new_case=False,
        prior_working_state=prior_working_state,
        prior_episodic_summary=prior_episodic_summary,
    )


def _find_episodic_summary(case_id: str, borrower_id: str) -> EpisodicCaseSummary | None:
    """Episodic memory is keyed by case_id but routed access is scoped by
    borrower per memory_manager's access contract, so this pulls the
    borrower's history and filters to the requested case.
    """
    summaries = memory_manager.route_episodic_query("query_understanding", borrower_id)
    return next((s for s in summaries if s.case_id == case_id), None)
