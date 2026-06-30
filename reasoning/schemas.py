"""reasoning/schemas.py

Typed contracts for Layer 5 (Reasoning Engine). Per .claude/rules/code-
style.md: every reasoning_chain output field that states a fact must carry
a source_ref. A Claim without one fails validation here, before it can
reach a decision packet.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class DecisionAction(str, Enum):
    RESPOND = "respond"
    RETRIEVE_MORE = "retrieve_more"
    USE_TOOL = "use_tool"
    ESCALATE = "escalate"
    ASK_CLARIFICATION = "ask_clarification"


class Claim(BaseModel):
    text: str
    source_ref: str = Field(
        ..., min_length=1, description="Clause ID, graph edge ID, or document span."
    )
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("source_ref")
    @classmethod
    def source_ref_not_placeholder(cls, v: str) -> str:
        if v.strip().lower() in ("", "none", "n/a", "unknown"):
            raise ValueError("source_ref must reference a real clause, edge, or span.")
        return v


class ReasoningStepOutput(BaseModel):
    agent: str
    claims: list[Claim]
    rejected_claim_count: int = Field(
        0, description="Claims dropped for lacking a valid source_ref."
    )
    raw_summary: str


class ToolCallRequest(BaseModel):
    tool_name: Literal["business_registry_lookup", "prior_default_lookup", "credit_bureau_lookup"]
    inputs: dict[str, str]


class ToolCallResult(BaseModel):
    tool_name: str
    success: bool
    outputs: dict = Field(default_factory=dict)
    error: Optional[str] = None
    called_at: datetime = Field(default_factory=datetime.utcnow)


class DecisionEngineOutput(BaseModel):
    action: DecisionAction
    rationale: str
    escalation_reason: Optional[str] = None


class CounterfactualExplanation(BaseModel):
    perturbed_field: str
    original_value: str
    hypothetical_value: str
    hypothetical_outcome: str
    grounded_in_source_ref: str


class DecisionPacket(BaseModel):
    case_id: str
    borrower_id: str
    decision: str
    risk_band: Literal["Low", "Medium", "High"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    compliance_flags: list[dict]
    cited_evidence: list[Claim]
    unresolved_contradictions: list[dict]
    counterfactuals: list[CounterfactualExplanation]
    generated_at: datetime = Field(default_factory=datetime.utcnow)
