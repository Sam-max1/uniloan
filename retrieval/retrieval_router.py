"""retrieval/retrieval_router.py

Implements the Retrieval Strategy Matrix from UNILOAN_ARCHITECTURE_DESIGN.md.
This is the single entry point agents call — they pass a query_type and
text; this module decides which strategies, in what combination, and
whether to rerank and expand. Choosing a strategy ad hoc per agent (rather
than through this matrix) is the design error Behavioral Rule 4 calls out.
"""
from __future__ import annotations

from retrieval import context_expander, query_expander, reranker, retriever
from retrieval.schemas import QueryType, RetrievalCandidate, RetrievalResult


def route(
    query_type: QueryType,
    requesting_agent: str,
    query_text: str,
    top_k_final: int = 6,
    **filters,
) -> RetrievalResult:
    if query_type == QueryType.COMPLIANCE_POLICY_LOOKUP:
        return _route_compliance_policy_lookup(requesting_agent, query_text, top_k_final, **filters)
    if query_type == QueryType.CREDIT_RISK_PRECEDENT:
        return _route_credit_risk_precedent(requesting_agent, query_text, top_k_final, **filters)
    if query_type == QueryType.TERM_EXTRACTION_FIELD:
        return _route_term_extraction_field(requesting_agent, query_text, **filters)
    if query_type == QueryType.CONTRADICTION_SYNTHESIS:
        return _route_contradiction_synthesis(requesting_agent, query_text, top_k_final, **filters)
    if query_type == QueryType.AUDITOR_AD_HOC:
        return _route_auditor_ad_hoc(requesting_agent, query_text, top_k_final, **filters)
    raise ValueError(f"Unhandled query_type: {query_type}")


def _route_compliance_policy_lookup(
    requesting_agent: str, query_text: str, top_k_final: int, **filters
) -> RetrievalResult:
    """Primary: Hybrid. Secondary: Multi-Query. Re-rank: Yes. Expand: Yes."""
    variants = query_expander.generate_query_variants(query_text, n=3)
    candidates = retriever.retrieve_multi_query(
        requesting_agent, variants, strategy="hybrid", top_k_per_query=15, **filters
    )
    reranked = reranker.rerank(query_text, candidates, top_k=top_k_final)
    expanded = context_expander.expand_candidates(reranked, window=1)
    return RetrievalResult(
        query_type=QueryType.COMPLIANCE_POLICY_LOOKUP,
        requesting_agent=requesting_agent,
        original_query=query_text,
        expanded_queries=variants,
        candidates=expanded,
        reranked=True,
        context_expanded=True,
    )


def _route_credit_risk_precedent(
    requesting_agent: str, query_text: str, top_k_final: int, borrower_entity_id: str | None = None, **filters
) -> RetrievalResult:
    """Primary: Semantic. Secondary: Knowledge Graph traversal. Re-rank: Yes.
    Expand: Yes (one-hop entities).
    """
    candidates = retriever.retrieve_semantic(requesting_agent, query_text, top_k=25, **filters)
    reranked = reranker.rerank(query_text, candidates, top_k=top_k_final)

    if borrower_entity_id:
        graph_neighbors = context_expander.expand_with_graph_neighbors(
            requesting_agent, borrower_entity_id
        )
        for neighbor in graph_neighbors:
            reranked.append(
                RetrievalCandidate(
                    chunk_id=f"graph_{neighbor.get('entity_id', 'unknown')}",
                    text=f"{neighbor.get('relationship_type')}: {neighbor.get('name')}",
                    score=1.0,
                    metadata=neighbor,
                    retrieval_strategy="graph",
                )
            )

    return RetrievalResult(
        query_type=QueryType.CREDIT_RISK_PRECEDENT,
        requesting_agent=requesting_agent,
        original_query=query_text,
        candidates=reranked,
        reranked=True,
        context_expanded=bool(borrower_entity_id),
    )


def _route_term_extraction_field(
    requesting_agent: str, query_text: str, **filters
) -> RetrievalResult:
    """Question-Focused exact field lookup. No re-rank — a single named
    field has no relevance ambiguity to rank. No context expansion — the
    field value is either present or it isn't.
    """
    candidates = retriever.retrieve_semantic(requesting_agent, query_text, top_k=1, **filters)
    return RetrievalResult(
        query_type=QueryType.TERM_EXTRACTION_FIELD,
        requesting_agent=requesting_agent,
        original_query=query_text,
        candidates=candidates,
        reranked=False,
        context_expanded=False,
    )


def _route_contradiction_synthesis(
    requesting_agent: str, query_text: str, top_k_final: int, **filters
) -> RetrievalResult:
    """Context Expansion + Multi-Query. Re-rank: Yes. Operates over the
    full cross-agent working-memory context, not a fresh corpus query —
    Review Synthesizer calls this with the disputed field as query_text to
    pull any policy basis that resolves the contradiction.
    """
    variants = query_expander.generate_query_variants(query_text, n=2)
    candidates = retriever.retrieve_multi_query(
        requesting_agent, variants, strategy="hybrid", top_k_per_query=10, **filters
    )
    reranked = reranker.rerank(query_text, candidates, top_k=top_k_final)
    expanded = context_expander.expand_candidates(reranked, window=1)
    return RetrievalResult(
        query_type=QueryType.CONTRADICTION_SYNTHESIS,
        requesting_agent=requesting_agent,
        original_query=query_text,
        expanded_queries=variants,
        candidates=expanded,
        reranked=True,
        context_expanded=True,
    )


def _route_auditor_ad_hoc(
    requesting_agent: str, query_text: str, top_k_final: int, **filters
) -> RetrievalResult:
    """Primary: Hybrid. Secondary: Semantic. Re-rank: Yes. Expand: Yes
    (full case trace) — a human auditor query gets the most generous
    retrieval budget since it is explicitly investigative.
    """
    candidates = retriever.retrieve_hybrid(requesting_agent, query_text, top_k=25, **filters)
    reranked = reranker.rerank(query_text, candidates, top_k=top_k_final)
    expanded = context_expander.expand_candidates(reranked, window=2)
    return RetrievalResult(
        query_type=QueryType.AUDITOR_AD_HOC,
        requesting_agent=requesting_agent,
        original_query=query_text,
        candidates=expanded,
        reranked=True,
        context_expanded=True,
    )
