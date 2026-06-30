"""reflection/feedback_integrator.py

Ingests explicit human feedback: the override audit log (primary channel —
an accountable underwriter or compliance officer correcting a decision) and
lightweight thumbs/rating feedback (secondary, lower-weight signal). Per
CLAUDE.md: human override outranks LLM-judge score wherever both exist for
the same case.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from memory import memory_manager
from memory.schemas import CaseState, LearningRecord, OverrideRecord
from reflection.learning_extractor import learning_from_override
from reflection.memory_updater import write_learning

_ROLE = "reflection_loop"


def ingest_override(
    case_id: str,
    overriding_role: Literal["underwriter", "compliance_officer", "auditor"],
    original_decision: str,
    corrected_decision: str,
    reason: str,
    case_state: CaseState,
) -> OverrideRecord:
    """Records a human override and immediately derives a learning from it.
    This is the highest-weight feedback signal UNILOAN has — see
    outcome_evaluator.evaluate_online, which treats an override as ground
    truth above the LLM judge's verdict for the same case.
    """
    override = OverrideRecord(
        override_id=f"override_{uuid.uuid4().hex[:10]}",
        case_id=case_id,
        overriding_role=overriding_role,
        original_decision=original_decision,
        corrected_decision=corrected_decision,
        reason=reason,
        timestamp=datetime.utcnow(),
    )
    memory_manager.write_override(_ROLE, override)

    learning = learning_from_override(override, case_state)
    write_learning(learning)

    return override


def ingest_thumbs_feedback(
    case_id: str, rating: Literal["up", "down"], comment: str | None = None
) -> LearningRecord:
    """Lightweight feedback channel. Lower confidence than an override —
    a thumbs-down with no comment is a weak signal and is recorded as such,
    not treated as equivalent to an accountable human's structured
    correction.
    """
    description = f"Thumbs {rating}" + (f": {comment}" if comment else " (no comment provided).")
    learning = LearningRecord(
        learning_id=f"learn_{uuid.uuid4().hex[:10]}",
        case_id=case_id,
        source="thumbs_feedback",
        description=description,
        target_tier="episodic",
        confidence=0.3 if rating == "down" and not comment else 0.5,
    )
    write_learning(learning)
    return learning
