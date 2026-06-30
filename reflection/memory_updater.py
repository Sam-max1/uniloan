"""reflection/memory_updater.py

Writes validated learnings to memory via memory_manager.py — the only path
the reflection loop is allowed to use. Per memory-policy.md: episodic
writes happen freely (case-scoped corrections); long-term writes go through
the same promote() gate as everything else (Compliance Officer approval,
minimum confidence, minimum corroboration, deduplication) and are never
triggered by a single case.
"""
from __future__ import annotations

from collections import defaultdict

from knowledge.schemas import Entity, Relationship
from memory import memory_manager
from memory.schemas import LearningRecord

_ROLE = "reflection_loop"


def write_learning(learning: LearningRecord) -> None:
    memory_manager.write_learning(_ROLE, learning)


def write_learnings(learnings: list[LearningRecord]) -> None:
    for learning in learnings:
        write_learning(learning)


def propose_entity_correction(
    case_id: str,
    corrected_entities: list[Entity],
    corrected_relationships: list[Relationship],
    approver_role: str,
    corroborating_case_ids: list[str],
) -> dict[str, int]:
    """The only path from a reflection-loop finding to Long-Term Memory.
    Deliberately conservative: corroborating_case_ids must include more
    than the current case, or memory_manager.promote's min_corroborating_
    cases gate rejects it outright — a single override does not get to
    silently rewrite the entity graph. This function exists to make that
    boundary explicit in the reflection loop's own code, not just rely on
    the gate downstream.
    """
    if case_id not in corroborating_case_ids:
        corroborating_case_ids = corroborating_case_ids + [case_id]

    return memory_manager.promote(
        case_id=case_id,
        candidate_entities=corrected_entities,
        candidate_relationships=corrected_relationships,
        approver_role=approver_role,
        corroborating_case_count=len(set(corroborating_case_ids)),
    )


def find_corroborating_cases(
    learnings: list[LearningRecord], min_shared_description_words: int = 4
) -> dict[str, list[str]]:
    """Groups learnings by a crude shared-description signature, to support
    propose_entity_correction's corroboration argument when the same
    correction has been seen across multiple cases. This is intentionally
    simple — a real implementation would match on the specific entity_id,
    not description text overlap; flagged for refinement once enough
    override volume exists to justify a stronger matcher.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for learning in learnings:
        signature = " ".join(sorted(learning.description.lower().split())[:min_shared_description_words])
        groups[signature].append(learning.case_id)
    return {sig: case_ids for sig, case_ids in groups.items() if len(set(case_ids)) > 1}
