"""reflection/schemas.py

Typed contracts for Layer 6 (Reflection Loop). Per UNILOAN_ARCHITECTURE_
DESIGN.md: the judge model/prompt here is deliberately framed as an
independent auditor, isolated from the reasoning agents' context, to avoid
self-grading bias in the judge-agreement metric.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class GoldenCaseCategory(str, Enum):
    CLEAN = "clean"
    AMBIGUOUS = "ambiguous"
    EDGE = "edge"
    KNOWN_FAILURE_PROBE = "known_failure_probe"
    ADVERSARIAL = "adversarial"


class GoldenCase(BaseModel):
    case_id: str
    category: GoldenCaseCategory
    raw_fields: dict[str, str]
    borrower_id: str
    expected_decision: str
    expected_risk_band: Literal["Low", "Medium", "High"]
    expected_cited_clause_ids: list[str] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    correct_decision: bool
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    rationale: str


class EvalCaseResult(BaseModel):
    case_id: str
    category: GoldenCaseCategory
    passed: bool
    actual_decision: str
    actual_risk_band: Optional[str] = None
    actual_cited_refs: list[str] = Field(default_factory=list)
    judge_verdict: Optional[JudgeVerdict] = None
    failure_reason: Optional[str] = None


class FailurePattern(BaseModel):
    pattern_id: str
    description: str
    affected_agent: str
    example_case_ids: list[str]
    root_cause_hypothesis: str


class ImprovementLogEntry(BaseModel):
    run_id: str
    dataset_version: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    accuracy: float
    previous_accuracy: Optional[float] = None
    accuracy_delta: Optional[float] = None
    failure_count: int
    previous_failure_count: Optional[int] = None
    regression_count: int
    fix_description: Optional[str] = None
