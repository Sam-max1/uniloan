"""retrieval/context_expander.py

Pulls surrounding context that a single matched chunk doesn't carry on its
own: sibling clauses from the same policy document, and one-hop entity
graph neighbors. Used wherever the Retrieval Strategy Matrix marks Context
Expansion = Yes.
"""
from __future__ import annotations

from memory import memory_manager
from retrieval.schemas import RetrievalCandidate


def expand_with_sibling_clauses(
    matched_candidate: RetrievalCandidate, window: int = 1
) -> list[RetrievalCandidate]:
    """Returns the matched chunk's immediate neighbors within the same
    source document (parent/sibling clauses), so the reasoning engine sees
    surrounding context rather than an isolated clause fragment.
    """
    source_id = matched_candidate.metadata.get("source_id")
    if not source_id:
        return [matched_candidate]

    raw_siblings = memory_manager.route_context_expansion("retrieval_layer", source_id)

    matched_index = next(
        (i for i, s in enumerate(raw_siblings) if s.get("chunk_id") == matched_candidate.chunk_id),
        None,
    )
    if matched_index is None:
        return [matched_candidate]

    start = max(0, matched_index - window)
    end = min(len(raw_siblings), matched_index + window + 1)
    window_slice = raw_siblings[start:end]

    return [
        RetrievalCandidate(
            chunk_id=s["chunk_id"],
            text=s["text"],
            score=matched_candidate.score if s["chunk_id"] == matched_candidate.chunk_id else 0.0,
            metadata={k: v for k, v in s.items() if k not in ("chunk_id", "text")},
            retrieval_strategy="context_expansion_sibling",
        )
        for s in window_slice
    ]


def expand_with_graph_neighbors(
    requesting_agent: str, borrower_entity_id: str
) -> list[dict]:
    """One-hop entity graph expansion (guarantors, owned business entities,
    prior defaults, collateral) for Credit Risk Scorer.
    """
    return memory_manager.route_graph_query(requesting_agent, borrower_entity_id)


def expand_candidates(
    candidates: list[RetrievalCandidate], window: int = 1
) -> list[RetrievalCandidate]:
    """Batch entry point: expands every candidate with its sibling context
    and deduplicates by chunk_id, preserving the highest score seen for any
    chunk that appears both as a direct match and as someone else's sibling.
    """
    expanded_by_id: dict[str, RetrievalCandidate] = {}
    for candidate in candidates:
        for expanded in expand_with_sibling_clauses(candidate, window=window):
            existing = expanded_by_id.get(expanded.chunk_id)
            if existing is None or expanded.score > existing.score:
                expanded_by_id[expanded.chunk_id] = expanded
    return sorted(expanded_by_id.values(), key=lambda c: c.score, reverse=True)
