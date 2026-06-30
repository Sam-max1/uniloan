"""memory/schemas.py

Typed contracts for all three memory tiers. Per .claude/rules/code-style.md:
no raw dicts crossing a tier boundary, and no module outside
memory_manager.py imports more than one of working/episodic/long_term
directly.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

RiskBand = Literal["Low", "Medium", "High"]


class CaseStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    DECIDED = "decided"
    ESCALATED = "escalated"
    RESOLVED = "resolved"


class TermExtraction(BaseModel):
    field_name: str
    value: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_ref: Optional[str] = Field(None, description="Document span or chunk_id.")


class ComplianceFlag(BaseModel):
    flag_type: Literal["missing_doc", "prior_default", "policy_violation"]
    description: str
    clause_id: str = Field(..., description="Cited policy clause backing this flag.")
    severity: Literal["info", "warning", "hard_violation"]


class ContradictionRecord(BaseModel):
    field_in_question: str
    term_extractor_value: str
    compliance_checker_finding: str
    resolved: bool = False
    resolution: Optional[str] = None


class SSEEvent(BaseModel):
    event_type: str
    agent: str
    payload: dict
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class CaseState(BaseModel):
    """Working memory. One instance per case_id, held as LangGraph state."""

    case_id: str
    borrower_id: str
    status: CaseStatus = CaseStatus.IN_PROGRESS
    raw_fields: dict[str, str] = Field(default_factory=dict)
    extracted_terms: list[TermExtraction] = Field(default_factory=list)
    compliance_flags: list[ComplianceFlag] = Field(default_factory=list)
    risk_band: Optional[RiskBand] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    contradictions: list[ContradictionRecord] = Field(default_factory=list)
    decision: Optional[Literal["approve", "deny", "escalate"]] = None
    sse_events: list[SSEEvent] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    decided_at: Optional[datetime] = None


class EpisodicCaseSummary(BaseModel):
    """Episodic memory record. Written once, at end of case lifecycle."""

    case_id: str
    borrower_id: str
    decision: str
    risk_band: RiskBand
    confidence: float = Field(..., ge=0.0, le=1.0)
    compliance_flag_count: int
    contradiction_count: int
    judge_score: Optional[float] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class OverrideRecord(BaseModel):
    override_id: str
    case_id: str
    overriding_role: Literal["underwriter", "compliance_officer", "auditor"]
    original_decision: str
    corrected_decision: str
    reason: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LearningRecord(BaseModel):
    """A reflection-loop output: one reusable correction or pattern
    extracted from a completed case, written to episodic memory by
    memory_updater.py via memory_manager.write_learning.
    """

    learning_id: str
    case_id: str
    source: Literal["golden_eval", "human_override", "thumbs_feedback"]
    description: str
    target_tier: Literal["episodic", "long_term_proposed"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class EvalRunRecord(BaseModel):
    run_id: str
    dataset_version: str
    accuracy: float = Field(..., ge=0.0, le=1.0)
    judge_agreement: float = Field(..., ge=0.0, le=1.0)
    drift_score: float
    failure_count: int
    regression_count: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)
