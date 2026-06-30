"""agents/credit_risk_scorer.py

Assigns risk band, confidence, and escalation flag. Per AGENTS.md: semantic
precedent search + one-hop graph traversal, reranked. Calls the MCP
evidence server's credit bureau lookup.

NOTE / assumption: the entity graph keys borrower nodes by a generated
entity_id (knowledge/graph_builder.py), not by UNILOAN's case-level
borrower_id. This scaffold treats borrower_id as also serving as the graph
entity_id for a borrower's primary node, to keep the reference path
concrete. A production build should resolve borrower_id -> entity_id via an
explicit identity-mapping table rather than assuming equality — flagged in
UNILOAN_ARCHITECTURE_DESIGN.md Open Questions territory.
"""
from __future__ import annotations

import json
import os

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from memory import memory_manager
from memory.schemas import CaseState
from reasoning.reasoning_chain import run_reasoning_chain
from reasoning.tool_caller import lookup_credit_bureau
from retrieval.retrieval_router import route as route_retrieval
from retrieval.schemas import QueryType

_AGENT_NAME = "credit_risk_scorer"

_AGENT_INSTRUCTIONS = (
    "Assess credit risk using retrieved precedent, the borrower's entity "
    "graph (guarantors, owned entities, prior defaults, collateral), "
    "episodic outcome history, and the credit bureau result. Identify "
    "specific risk factors, each grounded in a cited source."
)

_RISK_SCORING_SYSTEM_PROMPT = """Given the risk factor claims and credit bureau data \
for a small-business loan applicant, assign an overall risk band and confidence.

Output ONLY valid JSON: {"risk_band": "Low"|"Medium"|"High", "confidence": float, "rationale": str}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _score_risk(risk_factor_summaries: list[str], bureau_data: dict) -> dict:
    client = _client()
    user_content = (
        f"Risk factors:\n{chr(10).join(risk_factor_summaries) or '(none identified)'}\n\n"
        f"Credit bureau data: {bureau_data or '(unavailable)'}"
    )
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=_RISK_SCORING_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def run_credit_risk_scorer(case_state: CaseState) -> CaseState:
    term_by_field = {t.field_name: t.value for t in case_state.extracted_terms}
    query_text = (
        f"Credit risk precedent for a {term_by_field.get('loan_purpose_category', 'unknown purpose')} "
        f"loan request of {term_by_field.get('requested_amount', 'unknown amount')}."
    )

    retrieval_result = route_retrieval(
        QueryType.CREDIT_RISK_PRECEDENT,
        _AGENT_NAME,
        query_text,
        borrower_entity_id=case_state.borrower_id,
    )

    reasoning_output = run_reasoning_chain(
        _AGENT_NAME,
        _AGENT_INSTRUCTIONS,
        task_description=f"Application fields: {term_by_field}",
        evidence=retrieval_result.candidates,
    )

    episodic_history = memory_manager.route_episodic_query(_AGENT_NAME, case_state.borrower_id)
    bureau_result = lookup_credit_bureau(case_state.borrower_id)

    risk_factor_summaries = [claim.text for claim in reasoning_output.claims]
    if episodic_history:
        prior_decisions = [s.decision for s in episodic_history]
        risk_factor_summaries.append(f"Prior case outcomes on record: {prior_decisions}")

    try:
        scored = _score_risk(risk_factor_summaries, bureau_result.outputs if bureau_result.success else {})
        risk_band = scored["risk_band"]
        confidence = float(scored["confidence"])
    except Exception:
        # A failed scoring call must not silently default to a low-risk
        # approval path — fail toward the safer outcome.
        risk_band = "High"
        confidence = 0.0

    return case_state.model_copy(update={"risk_band": risk_band, "confidence": confidence})
