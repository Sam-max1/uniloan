"""agents/compliance_checker.py

Flags missing docs, prior defaults, and policy issues. Per AGENTS.md:
hybrid policy search (primary) + multi-query (ambiguous phrasing), reranked,
with parent-clause context expansion. Reads episodic memory for prior
submissions by the same borrower. Calls the MCP evidence server for
business registry and prior-default checks.
"""
from __future__ import annotations

from memory import memory_manager
from memory.schemas import CaseState, ComplianceFlag
from reasoning.reasoning_chain import run_reasoning_chain
from reasoning.tool_caller import lookup_business_registry, lookup_prior_defaults
from retrieval.retrieval_router import route as route_retrieval
from retrieval.schemas import QueryType

_AGENT_NAME = "compliance_checker"

_AGENT_INSTRUCTIONS = (
    "Identify missing required documents, prior defaults, and policy "
    "violations relevant to this application's product type and "
    "jurisdiction. For each issue, state its severity: 'hard_violation' "
    "(disqualifying), 'warning' (needs review), or 'info'."
)

_HARD_VIOLATION_KEYWORDS = ("disqualif", "prohibited", "must not", "ineligible")


def _infer_severity(claim_text: str) -> str:
    lowered = claim_text.lower()
    if any(keyword in lowered for keyword in _HARD_VIOLATION_KEYWORDS):
        return "hard_violation"
    return "warning"


def run_compliance_checker(case_state: CaseState) -> CaseState:
    term_by_field = {t.field_name: t.value for t in case_state.extracted_terms}
    jurisdiction = term_by_field.get("business_state")
    legal_name = term_by_field.get("business_legal_name")

    query_text = (
        f"Compliance requirements, required documents, and disqualifying "
        f"conditions for a small-business loan application in "
        f"jurisdiction={jurisdiction or 'unknown'}."
    )

    retrieval_result = route_retrieval(
        QueryType.COMPLIANCE_POLICY_LOOKUP,
        _AGENT_NAME,
        query_text,
        jurisdiction=jurisdiction,
    )

    reasoning_output = run_reasoning_chain(
        _AGENT_NAME,
        _AGENT_INSTRUCTIONS,
        task_description=f"Application fields: {term_by_field}",
        evidence=retrieval_result.candidates,
    )

    flags: list[ComplianceFlag] = [
        ComplianceFlag(
            flag_type="policy_violation",
            description=claim.text,
            clause_id=claim.source_ref,
            severity=_infer_severity(claim.text),
        )
        for claim in reasoning_output.claims
    ]

    if legal_name and jurisdiction:
        registry_result = lookup_business_registry(legal_name, jurisdiction)
        if not registry_result.success or not registry_result.outputs.get("registered", False):
            flags.append(
                ComplianceFlag(
                    flag_type="missing_doc",
                    description=(
                        f"Business registry check failed or returned unregistered "
                        f"for '{legal_name}' in {jurisdiction}."
                    ),
                    clause_id="mcp_evidence:business_registry_lookup",
                    severity="warning",
                )
            )

    borrower_id = case_state.borrower_id
    default_result = lookup_prior_defaults(borrower_id)
    if default_result.success and default_result.outputs.get("defaults"):
        flags.append(
            ComplianceFlag(
                flag_type="prior_default",
                description=f"Prior default record found: {default_result.outputs['defaults']}",
                clause_id="mcp_evidence:prior_default_lookup",
                severity="hard_violation",
            )
        )

    prior_submissions = memory_manager.route_episodic_query(_AGENT_NAME, borrower_id)
    if prior_submissions:
        flags.append(
            ComplianceFlag(
                flag_type="missing_doc",
                description=(
                    f"Borrower has {len(prior_submissions)} prior submission(s) on record; "
                    "verify consistency with current application."
                ),
                clause_id="episodic_memory:prior_submission_check",
                severity="info",
            )
        )

    return case_state.model_copy(update={"compliance_flags": flags})
