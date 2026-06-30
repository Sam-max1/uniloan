"""query_understanding/constraint_extractor.py

Extracts hard constraints from canonical fields. These flow directly into
Phase 3's retrieval filters (jurisdiction, product_type) — a wrong
jurisdiction here means Compliance Checker retrieves the wrong state's
policy text for the entire case.
"""
from __future__ import annotations

import re

from query_understanding.schemas import CanonicalFields, HardConstraints

_AMOUNT_CLEAN_RE = re.compile(r"[^\d.]")

# Coarse product-type inference from amount + term, used only when the
# source system didn't supply an explicit product field. Thresholds are an
# assumption — see UNILOAN_ARCHITECTURE_DESIGN.md Open Questions.
_EXPRESS_LOAN_MAX_USD = 500_000
_MICROLOAN_MAX_USD = 50_000


def _parse_amount(raw: str | None) -> tuple[float | None, str | None]:
    if not raw:
        return None, None
    cleaned = _AMOUNT_CLEAN_RE.sub("", raw)
    if not cleaned:
        return None, f"Could not parse requested_amount from '{raw}'."
    try:
        return float(cleaned), None
    except ValueError:
        return None, f"Could not parse requested_amount from '{raw}'."


def _parse_term_months(raw: str | None) -> tuple[int | None, str | None]:
    if not raw:
        return None, None
    digits = re.sub(r"[^\d]", "", raw)
    if not digits:
        return None, f"Could not parse term_length_months from '{raw}'."
    return int(digits), None


def _infer_product_type(amount_usd: float | None, has_collateral: bool) -> str | None:
    if amount_usd is None:
        return None
    if amount_usd <= _MICROLOAN_MAX_USD:
        return "microloan"
    if amount_usd <= _EXPRESS_LOAN_MAX_USD:
        return "express_loan"
    return "7a_term_loan" if has_collateral else "line_of_credit"


def extract_constraints(canonical_fields: CanonicalFields) -> HardConstraints:
    warnings: list[str] = []

    amount_usd, amount_warning = _parse_amount(canonical_fields.requested_amount)
    if amount_warning:
        warnings.append(amount_warning)

    term_months, term_warning = _parse_term_months(canonical_fields.term_length_months)
    if term_warning:
        warnings.append(term_warning)

    jurisdiction = canonical_fields.business_state.strip().upper() if canonical_fields.business_state else None
    if jurisdiction and len(jurisdiction) != 2:
        warnings.append(f"business_state '{jurisdiction}' is not a 2-letter code; jurisdiction filter skipped.")
        jurisdiction = None

    has_collateral = bool(canonical_fields.collateral_description)
    product_type = _infer_product_type(amount_usd, has_collateral)
    if product_type is None and amount_usd is not None:
        warnings.append("Could not infer product_type from amount; downstream retrieval will be unfiltered by product.")

    return HardConstraints(
        requested_amount_usd=amount_usd,
        term_length_months=term_months,
        collateral_type=canonical_fields.collateral_description,
        jurisdiction=jurisdiction,
        product_type=product_type,
        extraction_warnings=warnings,
    )
