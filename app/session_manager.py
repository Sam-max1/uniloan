"""app/session_manager.py

Session create, resume, and terminate. A UNILOAN "session" is a case
lifecycle, not a chat thread — created at intake, resumed for an in-flight
amendment/appeal, terminated (working memory evicted) once the case is
decided and summarized. Wraps Layer 1 (query understanding) and Layer 5
(agent_runner) into the lifecycle FastAPI's routes call.
"""
from __future__ import annotations

import logging

from memory import memory_manager, working_memory
from memory.schemas import CaseState
from query_understanding.case_continuity import resolve_case_reference
from query_understanding.intent_classifier import classify_intake
from query_understanding.schemas import IntakeClassification
from reasoning.agent_runner import run_case
from reasoning.schemas import DecisionPacket
from security.input_guard import screen_intake

logger = logging.getLogger("uniloan.session_manager")


class IntakeBlockedError(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def create_session(raw_intake: dict, borrower_id: str) -> tuple[str, IntakeClassification]:
    """Screens, classifies, and resolves case continuity for a new intake.
    Returns the resolved case_id and classification; does NOT run the
    agent pipeline — that's process_case, called separately (typically as
    a background task) so the HTTP response isn't held open for the full
    five-step loop.
    """
    guard_result = screen_intake(raw_intake)
    if guard_result.decision == "block":
        logger.warning("Intake blocked for borrower %s: %s", borrower_id, guard_result.block_reason)
        raise IntakeBlockedError(guard_result.block_reason or "Intake blocked by input_guard.")

    fields_for_processing = (
        guard_result.redacted_fields if guard_result.decision == "redact" else raw_intake
    )

    classification = classify_intake(raw_intake)
    resolved = resolve_case_reference(classification, borrower_id)

    if resolved.is_new_case:
        case_state = CaseState(
            case_id=resolved.case_id,
            borrower_id=borrower_id,
            raw_fields={k: v for k, v in fields_for_processing.items() if isinstance(v, str)},
        )
    else:
        base_state = resolved.prior_working_state or CaseState(
            case_id=resolved.case_id, borrower_id=borrower_id
        )
        merged_fields = {**base_state.raw_fields, **{k: v for k, v in fields_for_processing.items() if isinstance(v, str)}}
        case_state = base_state.model_copy(update={"raw_fields": merged_fields})

    working_memory.working_write(case_state)
    logger.info(
        "Session created: case_id=%s, intake_type=%s, is_new_case=%s",
        resolved.case_id,
        classification.intake_type.value,
        resolved.is_new_case,
    )
    return resolved.case_id, classification


def resume_session(case_id: str) -> CaseState | None:
    """Returns the in-flight working-memory state if present. Returns None
    if the case has already been evicted (decided + summarized) — callers
    should fall back to episodic_memory.episodic_read_by_case for a closed
    case's summary rather than treating this as an error.
    """
    return working_memory.working_read(case_id)


def process_case(case_id: str, intake_type) -> tuple[CaseState, DecisionPacket | None]:
    """Runs the full five-step loop for a case already created via
    create_session. Separated out so main.py can run this as a background
    task while the HTTP response returns immediately with the case_id for
    SSE subscription.
    """
    case_state = working_memory.working_read(case_id)
    if case_state is None:
        raise ValueError(f"No working memory found for case_id={case_id}; cannot process.")
    return run_case(case_state, intake_type=intake_type)


def terminate_session(case_id: str) -> bool:
    """Evicts working memory for a closed case. memory_manager.evict
    refuses to evict without a confirmed episodic summary — see
    memory/memory_manager.py.
    """
    evicted = memory_manager.evict(case_id)
    logger.info("Session terminated: case_id=%s, evicted=%s", case_id, evicted)
    return evicted
