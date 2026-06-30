"""knowledge/metadata_enricher.py

Attaches jurisdiction, product type, confidence, PII flag, and access tier
to every chunk before it reaches an index. Per Design Principle 4 (prefer
structured knowledge): nothing reaches Qdrant/Neo4j without this pass.
"""
from __future__ import annotations

import re

from knowledge.schemas import AccessTier, Chunk, SourceType

# Conservative patterns — false positives (over-flagging) are the safe
# failure direction for PII; false negatives are not.
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")
_ACCOUNT_NUMBER_RE = re.compile(r"\b\d{8,17}\b")

_STATE_CODE_RE = re.compile(
    r"\b(AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|"
    r"MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|"
    r"WA|WV|WI|WY)\b"
)

_FEDERAL_MARKERS = ("SBA", "Reg B", "Regulation B", "Truth in Lending", "ECOA")
_INTERNAL_MARKERS = ("Internal Policy", "Underwriting Guideline", "Credit Policy")

_PII_FIELD_NAMES = {
    "ssn",
    "social_security_number",
    "ein",
    "tax_id",
    "account_number",
    "routing_number",
}


def _detect_pii(text: str, field_name: str | None) -> bool:
    if field_name and field_name.lower() in _PII_FIELD_NAMES:
        return True
    return bool(_SSN_RE.search(text) or _EIN_RE.search(text) or _ACCOUNT_NUMBER_RE.search(text))


def _detect_jurisdiction(text: str) -> str | None:
    if any(marker in text for marker in _FEDERAL_MARKERS):
        return "federal"
    state_match = _STATE_CODE_RE.search(text)
    if state_match:
        return state_match.group()
    if any(marker in text for marker in _INTERNAL_MARKERS):
        return "internal"
    return None


def _detect_access_tier(pii_flag: bool, source_type: SourceType) -> AccessTier:
    if pii_flag:
        return AccessTier.PII
    if source_type == SourceType.POLICY_MANUAL:
        return AccessTier.PUBLIC
    return AccessTier.RESTRICTED


def enrich_chunk(chunk: Chunk, product_type: str | None = None) -> Chunk:
    """Returns a new Chunk with metadata fields populated in place.

    Confidence is left at the chunker's default (1.0 for human-curated
    policy text) unless the source is OCR-derived, in which case the caller
    is expected to have set per-field confidence upstream during intake
    parsing (Layer 1), not here.
    """
    pii_flag = _detect_pii(chunk.text, chunk.metadata.field_name)
    jurisdiction = chunk.metadata.jurisdiction or _detect_jurisdiction(chunk.text)
    access_tier = _detect_access_tier(pii_flag, chunk.metadata.source_type)

    enriched_metadata = chunk.metadata.model_copy(
        update={
            "pii_flag": pii_flag,
            "jurisdiction": jurisdiction,
            "product_type": product_type or chunk.metadata.product_type,
            "access_tier": access_tier,
        }
    )
    return chunk.model_copy(update={"metadata": enriched_metadata})


def enrich_chunks(chunks: list[Chunk], product_type: str | None = None) -> list[Chunk]:
    return [enrich_chunk(c, product_type=product_type) for c in chunks]
