"""security/schemas.py

Typed contracts for Layer 8 (Security & Safety).
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Role(str, Enum):
    UNDERWRITER = "underwriter"
    COMPLIANCE_OFFICER = "compliance_officer"
    AUDITOR = "auditor"


class InjectionDetectionResult(BaseModel):
    is_suspicious: bool
    matched_patterns: list[str] = Field(default_factory=list)
    field_name: str | None = None


class PIIDetectionResult(BaseModel):
    has_pii: bool
    pii_fields: list[str] = Field(default_factory=list)


class IntakeGuardResult(BaseModel):
    decision: Literal["allow", "block", "redact"]
    injection_findings: list[InjectionDetectionResult] = Field(default_factory=list)
    pii_result: PIIDetectionResult
    redacted_fields: dict[str, str] = Field(default_factory=dict)
    block_reason: str | None = None


class ContentFilterResult(BaseModel):
    has_uncited_claims: bool
    uncited_descriptions: list[str] = Field(default_factory=list)
    toxicity_flagged: bool
    toxicity_fields: list[str] = Field(default_factory=list)


class OutputValidationResult(BaseModel):
    valid: bool
    unresolved_source_refs: list[str] = Field(default_factory=list)
    pii_leaks_scrubbed: int = 0
    violations: list[str] = Field(default_factory=list)
