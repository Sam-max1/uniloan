"""knowledge/hierarchy_mapper.py

Assigns each chunk to a node in the Federal -> State -> Internal ->
Product-specific taxonomy, enabling scoped retrieval (e.g., Compliance
Checker filtering to federal + the application's specific state before
running hybrid search).
"""
from __future__ import annotations

from knowledge.schemas import Chunk, HierarchyLevel

_PRODUCT_KEYWORDS = {
    "7a_term_loan": ("7(a)", "7a loan", "term loan"),
    "line_of_credit": ("line of credit", "revolving credit"),
    "express_loan": ("SBA Express", "express loan"),
    "microloan": ("microloan",),
}


def _infer_hierarchy_level(jurisdiction: str | None) -> HierarchyLevel:
    if jurisdiction == "federal":
        return HierarchyLevel.FEDERAL
    if jurisdiction == "internal":
        return HierarchyLevel.INTERNAL
    if jurisdiction is not None:
        # A two-letter code that isn't "federal" or "internal" is a state code.
        return HierarchyLevel.STATE
    return HierarchyLevel.PRODUCT_SPECIFIC


def _infer_product_type(text: str) -> str | None:
    lowered = text.lower()
    for product, keywords in _PRODUCT_KEYWORDS.items():
        if any(keyword.lower() in lowered for keyword in keywords):
            return product
    return None


def map_chunk_to_hierarchy(chunk: Chunk) -> Chunk:
    hierarchy_level = _infer_hierarchy_level(chunk.metadata.jurisdiction)
    product_type = chunk.metadata.product_type or _infer_product_type(chunk.text)

    updated_metadata = chunk.metadata.model_copy(
        update={"hierarchy_level": hierarchy_level, "product_type": product_type}
    )
    return chunk.model_copy(update={"metadata": updated_metadata})


def map_chunks_to_hierarchy(chunks: list[Chunk]) -> list[Chunk]:
    return [map_chunk_to_hierarchy(c) for c in chunks]


def filter_by_hierarchy(
    chunks: list[Chunk],
    hierarchy_levels: list[HierarchyLevel] | None = None,
    state: str | None = None,
    product_type: str | None = None,
) -> list[Chunk]:
    """Used by retrieval_router.py (Phase 3) to scope a query to the
    applicable taxonomy slice before hybrid search runs — e.g., federal
    policy + the application's specific state, excluding other states.
    """
    result = chunks
    if hierarchy_levels:
        result = [c for c in result if c.metadata.hierarchy_level in hierarchy_levels]
    if state:
        result = [
            c
            for c in result
            if c.metadata.hierarchy_level != HierarchyLevel.STATE
            or c.metadata.jurisdiction == state
        ]
    if product_type:
        result = [
            c
            for c in result
            if c.metadata.product_type is None or c.metadata.product_type == product_type
        ]
    return result
