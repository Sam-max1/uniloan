"""query_understanding/schemas.py

Typed contracts for Layer 1 (Query Understanding). UNILOAN has no
applicant-facing chat — the "query" here is application intake, and intent
classification distinguishes new submissions from amendments, appeals, and
human-auditor investigative queries.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class IntakeType(str, Enum):
    NEW_APPLICATION = "new_application"
    AMENDMENT = "amendment"
    APPEAL = "appeal"
    AUDITOR_OVERRIDE_QUERY = "auditor_override_query"


class IntakeClassification(BaseModel):
    intake_type: IntakeType
    confidence: float = Field(..., ge=0.0, le=1.0)
    related_case_id: Optional[str] = Field(
        None, description="Set for amendment/appeal — the case this intake modifies."
    )
    rationale: str


class CanonicalFields(BaseModel):
    """Output of query_rewriter.py — raw, inconsistently-named form fields
    normalized into UNILOAN's canonical schema.
    """

    requested_amount: Optional[str] = None
    term_length_months: Optional[str] = None
    collateral_description: Optional[str] = None
    loan_purpose_category: Optional[
        Literal[
            "working_capital",
            "equipment_purchase",
            "expansion",
            "refinance",
            "real_estate",
            "other",
        ]
    ] = None
    business_state: Optional[str] = None
    business_legal_name: Optional[str] = None
    unmapped_fields: dict[str, str] = Field(
        default_factory=dict, description="Fields that did not match any canonical key."
    )


class HardConstraints(BaseModel):
    """Output of constraint_extractor.py — used to scope Phase 3 retrieval
    filters (jurisdiction, product_type) before any agent runs.
    """

    requested_amount_usd: Optional[float] = None
    term_length_months: Optional[int] = None
    collateral_type: Optional[str] = None
    jurisdiction: Optional[str] = Field(None, description="State code or 'federal'.")
    product_type: Optional[str] = Field(
        None, description="e.g. '7a_term_loan', 'line_of_credit', 'express_loan', 'microloan'."
    )
    extraction_warnings: list[str] = Field(default_factory=list)


class GoalState(BaseModel):
    """Defines what a correct terminal answer looks like for this intake
    type. decision_engine.py (Phase 5) checks against this before emitting
    a final response.
    """

    intake_type: IntakeType
    terminal_state_description: str
    required_output_fields: list[str]
    allowed_decisions: list[str]
