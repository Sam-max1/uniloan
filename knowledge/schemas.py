"""knowledge/schemas.py

Typed contracts shared by chunker, metadata_enricher, graph_builder, and
hierarchy_mapper. Per .claude/rules/code-style.md: no raw dicts crossing a
module boundary.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    POLICY_MANUAL = "policy_manual"
    APPLICATION_FORM = "application_form"
    FINANCIAL_STATEMENT = "financial_statement"
    REGULATORY_TEXT = "regulatory_text"


class HierarchyLevel(str, Enum):
    FEDERAL = "federal"
    STATE = "state"
    INTERNAL = "internal"
    PRODUCT_SPECIFIC = "product_specific"


class AccessTier(str, Enum):
    PUBLIC = "public"  # general policy text
    RESTRICTED = "restricted"  # internal underwriting policy
    PII = "pii"  # applicant/borrower identifying data


class ChunkMetadata(BaseModel):
    source_id: str = Field(..., description="Stable ID of the source document.")
    source_type: SourceType
    clause_id: Optional[str] = Field(
        None, description="Statutory/policy clause ID, e.g. 'SBA-7a-3.2'."
    )
    jurisdiction: Optional[str] = Field(
        None, description="e.g. 'federal', 'CA', 'internal'."
    )
    product_type: Optional[str] = Field(
        None, description="e.g. '7a_term_loan', 'line_of_credit'."
    )
    hierarchy_level: Optional[HierarchyLevel] = None
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    pii_flag: bool = False
    access_tier: AccessTier = AccessTier.PUBLIC
    ingested_at: datetime = Field(default_factory=datetime.utcnow)
    field_name: Optional[str] = Field(
        None, description="Set only for fixed, form-field-aligned chunks."
    )


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class Entity(BaseModel):
    entity_id: str
    entity_type: Literal[
        "Borrower", "Guarantor", "BusinessEntity", "Collateral", "PriorDefault"
    ]
    name: str
    attributes: dict[str, str] = Field(default_factory=dict)
    source_chunk_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class Relationship(BaseModel):
    relationship_id: str
    relationship_type: Literal["guarantees", "owns", "defaulted_on", "secured_by"]
    source_entity_id: str
    target_entity_id: str
    source_chunk_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)
