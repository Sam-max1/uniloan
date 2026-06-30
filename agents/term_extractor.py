"""agents/term_extractor.py

Pulls structured loan terms from the application. Per AGENTS.md: no policy
KB access — query_understanding/query_rewriter.py and constraint_extractor.py
have already canonicalized and parsed the raw fields by the time this node
runs. Term Extractor's job is to carry those into working memory as scored
TermExtraction records and flag anything too uncertain to trust downstream.

Naming follows .claude/rules/code-style.md: run_<agent_name>.
"""
from __future__ import annotations

from memory.schemas import CaseState, TermExtraction
from query_understanding.constraint_extractor import extract_constraints
from query_understanding.query_rewriter import normalize_application_fields

_REQUIRED_FIELDS = (
    "requested_amount",
    "term_length_months",
    "business_state",
    "business_legal_name",
)


def run_term_extractor(case_state: CaseState) -> CaseState:
    canonical = normalize_application_fields(case_state.raw_fields)
    constraints = extract_constraints(canonical)

    extracted: list[TermExtraction] = []
    for field_name in _REQUIRED_FIELDS:
        value = getattr(canonical, field_name)
        present = value is not None and value != ""
        extracted.append(
            TermExtraction(
                field_name=field_name,
                value=value or "",
                confidence=0.95 if present else 0.0,
                source_ref=f"application_form:{field_name}" if present else None,
            )
        )

    if canonical.loan_purpose_category:
        extracted.append(
            TermExtraction(
                field_name="loan_purpose_category",
                value=canonical.loan_purpose_category,
                confidence=0.85,
                source_ref="application_form:loan_purpose",
            )
        )

    if constraints.extraction_warnings:
        # Warnings reduce confidence on the affected numeric fields rather
        # than being silently dropped — Compliance Checker and Credit Risk
        # Scorer both read confidence to decide how much weight to give a
        # term.
        for warning in constraints.extraction_warnings:
            for term in extracted:
                if term.field_name in warning:
                    term.confidence = min(term.confidence, 0.4)

    updated = case_state.model_copy(
        update={
            "extracted_terms": extracted,
            "raw_fields": {**case_state.raw_fields, **canonical.unmapped_fields},
        }
    )
    return updated
