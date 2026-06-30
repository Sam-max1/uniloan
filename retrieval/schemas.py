"""retrieval/schemas.py

Typed contracts for the retrieval layer. Per .claude/rules/code-style.md:
no raw dicts crossing a module boundary.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class QueryType(str, Enum):
    COMPLIANCE_POLICY_LOOKUP = "compliance_policy_lookup"
    CREDIT_RISK_PRECEDENT = "credit_risk_precedent"
    TERM_EXTRACTION_FIELD = "term_extraction_field"
    CONTRADICTION_SYNTHESIS = "contradiction_synthesis"
    AUDITOR_AD_HOC = "auditor_ad_hoc"


class RetrievalCandidate(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: dict = Field(default_factory=dict)
    retrieval_strategy: str = Field(
        ..., description="Which strategy produced this candidate: semantic, bm25, hybrid_rrf, graph."
    )


class RetrievalResult(BaseModel):
    query_type: QueryType
    requesting_agent: str
    original_query: str
    expanded_queries: list[str] = Field(default_factory=list)
    candidates: list[RetrievalCandidate]
    reranked: bool
    context_expanded: bool
