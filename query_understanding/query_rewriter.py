"""query_understanding/query_rewriter.py

Normalizes inconsistently-named application fields and free-text loan
purpose statements into UNILOAN's canonical schema, before Term Extractor or
any retrieval runs. A field synonym table handles structural variation
(deterministic, auditable); an LLM call handles only the genuinely
free-text loan purpose categorization, where no fixed mapping table could
cover the input space.
"""
from __future__ import annotations

import json
import os

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from query_understanding.schemas import CanonicalFields

# Deterministic synonym mapping — extend this table as new source systems
# are onboarded, rather than asking the LLM to guess field correspondence.
_FIELD_SYNONYMS: dict[str, str] = {
    "loan_amount": "requested_amount",
    "amount_requested": "requested_amount",
    "requested_loan_amt": "requested_amount",
    "principal_requested": "requested_amount",
    "term_months": "term_length_months",
    "loan_term": "term_length_months",
    "repayment_period_months": "term_length_months",
    "collateral": "collateral_description",
    "collateral_offered": "collateral_description",
    "secured_by": "collateral_description",
    "state": "business_state",
    "business_address_state": "business_state",
    "company_state": "business_state",
    "legal_business_name": "business_legal_name",
    "company_name": "business_legal_name",
    "borrower_business_name": "business_legal_name",
}

_PURPOSE_CATEGORIZATION_SYSTEM_PROMPT = """Categorize a small-business loan purpose \
statement into exactly one of: working_capital, equipment_purchase, expansion, \
refinance, real_estate, other.

Rules:
- Choose the category that best matches the PRIMARY stated purpose.
- If multiple purposes are stated, choose the one given the most emphasis or the largest share of funds.
- Output ONLY valid JSON: {"category": str}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _categorize_purpose(free_text_purpose: str) -> str:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=64,
        system=_PURPOSE_CATEGORIZATION_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": free_text_purpose}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)["category"]


def normalize_application_fields(raw_fields: dict[str, str]) -> CanonicalFields:
    canonical: dict[str, str] = {}
    unmapped: dict[str, str] = {}

    for raw_key, value in raw_fields.items():
        normalized_key = raw_key.strip().lower().replace(" ", "_")
        canonical_key = _FIELD_SYNONYMS.get(normalized_key, normalized_key)
        if canonical_key in CanonicalFields.model_fields:
            canonical[canonical_key] = value
        else:
            unmapped[raw_key] = value

    loan_purpose_category = None
    free_text_purpose = (
        raw_fields.get("loan_purpose")
        or raw_fields.get("purpose")
        or raw_fields.get("use_of_funds")
    )
    if free_text_purpose:
        try:
            loan_purpose_category = _categorize_purpose(free_text_purpose)
        except Exception:
            # Categorization failure does not block intake — Compliance
            # Checker can still flag missing/ambiguous purpose downstream.
            unmapped["loan_purpose_raw"] = free_text_purpose

    return CanonicalFields(
        **canonical,
        loan_purpose_category=loan_purpose_category,
        unmapped_fields=unmapped,
    )
