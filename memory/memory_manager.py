"""memory/memory_manager.py

The control plane for all three memory tiers. Per
.claude/rules/code-style.md: no module outside this file may import more
than one of working_memory / episodic_memory / long_term_memory directly.
Per memory-policy.md: this is the only path by which anything reaches
Long-Term Memory, and the only path by which working memory is evicted.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import yaml

from knowledge.schemas import Entity, Relationship
from memory import episodic_memory, long_term_memory, working_memory
from memory.schemas import CaseState, CaseStatus, EpisodicCaseSummary

logger = logging.getLogger("uniloan.memory_manager")

_ENTITY_GRAPH_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "index_config" / "entity_graph_config.yaml"
)

# Per AGENTS.md memory tier assignment table. "working" is implicit for all
# agents (every agent reads/writes its own case's working memory).
_AGENT_MEMORY_ACCESS: dict[str, set[str]] = {
    "term_extractor": set(),
    "compliance_checker": {"episodic_read", "ltm_vector_read"},
    "credit_risk_scorer": {"episodic_read", "ltm_graph_read"},
    "review_synthesizer": set(),
    "reflection_loop": {"episodic_read", "episodic_write", "ltm_propose"},
    # Human auditor role (memory-policy.md): read-only across all tiers,
    # used when a human runs an ad hoc investigative query, not an
    # autonomous agent.
    "auditor": {"episodic_read", "ltm_vector_read", "ltm_graph_read"},
    # System role: Layer 1 query understanding resolves amendment/appeal
    # references against prior cases before any agent runs.
    "query_understanding": {"episodic_read"},
    # System role: output_filter.py validates cited clause IDs resolve to
    # a real indexed chunk before any decision packet is exported.
    "output_filter": {"ltm_chunk_check"},
    # System role, not an agent: the retrieval layer needs full corpus
    # access to build its in-memory BM25 index and to pull sibling chunks
    # for context expansion. No case-specific or borrower-specific data
    # passes through this role — it never returns PII fields.
    "retrieval_layer": {"ltm_vector_read", "ltm_corpus_scroll", "ltm_context_expand"},
}


class MemoryAccessDeniedError(PermissionError):
    pass


def _load_promotion_gate() -> dict:
    with open(_ENTITY_GRAPH_CONFIG_PATH) as f:
        return yaml.safe_load(f)["promotion_gate"]


def _load_dedup_config() -> dict:
    with open(_ENTITY_GRAPH_CONFIG_PATH) as f:
        return yaml.safe_load(f)["deduplication"]


# --- route -------------------------------------------------------------------


def route_policy_query(requesting_agent: str, query_vector: list[float], **filters) -> list[dict]:
    """Routes a policy vector query. Raises if the requesting agent has no
    ltm_vector_read access (e.g. Term Extractor, which per AGENTS.md never
    queries the policy KB).
    """
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_agent, set())
    if "ltm_vector_read" not in allowed:
        raise MemoryAccessDeniedError(
            f"{requesting_agent} is not permitted to query Long-Term policy memory."
        )
    return long_term_memory.ltm_query_policy_vectors(query_vector, **filters)


def route_graph_query(requesting_agent: str, borrower_entity_id: str) -> list[dict]:
    """Routes an entity graph traversal. Raises if the requesting agent has
    no ltm_graph_read access (e.g. Compliance Checker does not traverse the
    graph directly — it relies on Credit Risk Scorer's findings instead).
    """
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_agent, set())
    if "ltm_graph_read" not in allowed:
        raise MemoryAccessDeniedError(
            f"{requesting_agent} is not permitted to query the entity graph."
        )
    return long_term_memory.ltm_query_borrower_graph(borrower_entity_id)


def route_episodic_query(requesting_agent: str, borrower_id: str) -> list[EpisodicCaseSummary]:
    """Routes an episodic precedent lookup, e.g. Compliance Checker checking
    for prior submissions by the same borrower.
    """
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_agent, set())
    if "episodic_read" not in allowed:
        raise MemoryAccessDeniedError(
            f"{requesting_agent} is not permitted to read episodic memory."
        )
    return episodic_memory.episodic_read_by_borrower(borrower_id)


def route_chunk_exists(requesting_role: str, chunk_id: str) -> bool:
    """Routes a citation-resolution check for output_filter.py."""
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_role, set())
    if "ltm_chunk_check" not in allowed:
        raise MemoryAccessDeniedError(
            f"{requesting_role} is not permitted to validate chunk existence."
        )
    return long_term_memory.ltm_chunk_exists(chunk_id)


def route_policy_corpus_scroll(requesting_agent: str) -> list[dict]:
    """Routes a full-corpus scroll. Restricted to the 'retrieval_layer'
    system role — used once at startup (and on a refresh interval) to build
    the in-memory BM25 index for hybrid search.
    """
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_agent, set())
    if "ltm_corpus_scroll" not in allowed:
        raise MemoryAccessDeniedError(
            f"{requesting_agent} is not permitted to scroll the full policy corpus."
        )
    return long_term_memory.ltm_scroll_policy_corpus()


def route_context_expansion(requesting_agent: str, source_id: str) -> list[dict]:
    """Routes a sibling-chunk lookup for context_expander.py."""
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_agent, set())
    if "ltm_context_expand" not in allowed:
        raise MemoryAccessDeniedError(
            f"{requesting_agent} is not permitted to expand policy context."
        )
    return long_term_memory.ltm_query_policy_siblings(source_id)


def write_learning(requesting_role: str, learning) -> None:
    """Routes a reflection-loop learning to episodic memory. Only the
    reflection_loop role may write here — agents never write learnings
    about themselves mid-case.
    """
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_role, set())
    if "episodic_write" not in allowed:
        raise MemoryAccessDeniedError(f"{requesting_role} is not permitted to write learnings.")
    episodic_memory.episodic_write_learning(learning)


def write_override(requesting_role: str, override) -> None:
    """Routes a human override record to episodic memory."""
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_role, set())
    if "episodic_write" not in allowed:
        raise MemoryAccessDeniedError(f"{requesting_role} is not permitted to write overrides.")
    episodic_memory.episodic_write_override(override)


def write_eval_run(requesting_role: str, eval_run) -> None:
    """Routes an eval run record to episodic memory."""
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_role, set())
    if "episodic_write" not in allowed:
        raise MemoryAccessDeniedError(f"{requesting_role} is not permitted to write eval runs.")
    episodic_memory.episodic_write_eval_run(eval_run)


def read_recent_eval_runs(requesting_role: str, dataset_version: str, limit: int = 5):
    allowed = _AGENT_MEMORY_ACCESS.get(requesting_role, set())
    if "episodic_read" not in allowed:
        raise MemoryAccessDeniedError(f"{requesting_role} is not permitted to read eval runs.")
    return episodic_memory.episodic_read_recent_eval_runs(dataset_version, limit=limit)


# --- summarize -----------------------------------------------------------


def summarize(case_state: CaseState, judge_score: float | None = None) -> EpisodicCaseSummary:
    """Compresses working memory into an episodic record. Per Design
    Principle 3 (store only what is useful), this is only called for cases
    that reached a terminal status — an in-progress case has nothing worth
    persisting yet.
    """
    if case_state.status not in (CaseStatus.DECIDED, CaseStatus.ESCALATED, CaseStatus.RESOLVED):
        raise ValueError(
            f"Cannot summarize case {case_state.case_id}: status "
            f"{case_state.status} is not terminal."
        )
    if case_state.risk_band is None or case_state.confidence is None:
        raise ValueError(
            f"Cannot summarize case {case_state.case_id}: missing risk_band or confidence."
        )

    summary = EpisodicCaseSummary(
        case_id=case_state.case_id,
        borrower_id=case_state.borrower_id,
        decision=case_state.decision or "escalated",
        risk_band=case_state.risk_band,
        confidence=case_state.confidence,
        compliance_flag_count=len(case_state.compliance_flags),
        contradiction_count=sum(1 for c in case_state.contradictions if not c.resolved),
        judge_score=judge_score,
    )
    episodic_memory.episodic_write_case(summary)
    logger.info("Summarized case %s to episodic memory.", case_state.case_id)
    return summary


# --- evict -----------------------------------------------------------------


def evict(case_id: str) -> bool:
    """Evicts working memory for a case. Refuses to evict unless an
    episodic summary already exists — eviction without a summary is a
    silent data loss, which memory-policy.md forbids.
    """
    existing_summary = episodic_memory.episodic_read_by_case(case_id)
    if existing_summary is None:
        case_state = working_memory.working_read(case_id)
        if case_state is None:
            logger.warning("evict(%s): no working memory and no episodic summary found.", case_id)
            return False
        summarize(case_state)

    evicted = working_memory.working_evict(case_id)
    logger.info("Evicted working memory for case %s.", case_id)
    return evicted


# --- promote -----------------------------------------------------------------


def _is_duplicate(entity: Entity, dedup_config: dict) -> bool:
    """Checks the entity graph for an existing node matching on the
    deduplication config's match_on fields, to avoid promoting the same
    real-world entity twice under different entity_ids.
    """
    ein = entity.attributes.get("ein")
    if not ein:
        return False
    cypher = f"""
    MATCH (n:{entity.entity_type} {{name: $name}})
    WHERE n.attributes.ein = $ein
    RETURN n.entity_id AS entity_id LIMIT 1
    """
    matches = long_term_memory.ltm_query_graph(cypher, {"name": entity.name, "ein": ein})
    return len(matches) > 0


def promote(
    case_id: str,
    candidate_entities: list[Entity],
    candidate_relationships: list[Relationship],
    approver_role: str,
    corroborating_case_count: int = 1,
) -> dict[str, int]:
    """The only path from candidate entities/relationships (produced by
    knowledge/graph_builder.py) to the Long-Term entity graph. Enforces, in
    order: approver role, minimum confidence, minimum corroboration, and
    deduplication — per memory-policy.md and entity_graph_config.yaml.
    """
    gate = _load_promotion_gate()
    dedup_config = _load_dedup_config()

    if approver_role != gate["requires_approval_role"]:
        raise MemoryAccessDeniedError(
            f"Promotion to Long-Term Memory requires role "
            f"'{gate['requires_approval_role']}', got '{approver_role}'."
        )

    if corroborating_case_count < gate["min_corroborating_cases"]:
        logger.info(
            "Rejected promotion for case %s: only %d corroborating case(s), need %d. "
            "A single unconfirmed case is not a pattern.",
            case_id,
            corroborating_case_count,
            gate["min_corroborating_cases"],
        )
        return {"promoted_entities": 0, "promoted_relationships": 0, "rejected": len(candidate_entities)}

    eligible_entities = [e for e in candidate_entities if e.confidence >= gate["min_confidence"]]
    eligible_entities = [e for e in eligible_entities if not _is_duplicate(e, dedup_config)]

    eligible_ids = {e.entity_id for e in eligible_entities}
    eligible_relationships = [
        r
        for r in candidate_relationships
        if r.confidence >= gate["min_confidence"]
        and r.source_entity_id in eligible_ids
        and r.target_entity_id in eligible_ids
    ]

    if eligible_entities or eligible_relationships:
        long_term_memory.ltm_write_entities(eligible_entities, eligible_relationships)

    logger.info(
        "Promoted %d/%d entities and %d/%d relationships for case %s (approved by %s).",
        len(eligible_entities),
        len(candidate_entities),
        len(eligible_relationships),
        len(candidate_relationships),
        case_id,
        approver_role,
    )

    return {
        "promoted_entities": len(eligible_entities),
        "promoted_relationships": len(eligible_relationships),
        "rejected": len(candidate_entities) - len(eligible_entities),
    }
