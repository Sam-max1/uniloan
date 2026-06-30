"""knowledge/graph_builder.py

Extracts Borrower / Guarantor / BusinessEntity / Collateral / PriorDefault
entities and guarantees / owns / defaulted_on / secured_by relationships
from chunks, for population into the Neo4j entity graph (Long-Term Memory).

Per .claude/rules/memory-policy.md: this module only PRODUCES candidate
entities/relationships. It never writes to Neo4j directly — ingest.py
routes output through memory/memory_manager.py, which gates any Long-Term
write behind deduplication + Compliance Officer approval.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from knowledge.schemas import Chunk, Entity, Relationship

_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")

_EXTRACTION_SYSTEM_PROMPT = """You extract structured entities and relationships \
from small-business loan policy and application text for a credit graph.

Entity types: Borrower, Guarantor, BusinessEntity, Collateral, PriorDefault.
Relationship types: guarantees, owns, defaulted_on, secured_by.

Rules:
- Extract only what is explicitly stated in the text. Do not infer facts not present.
- If no entities are present, return empty lists.
- Every entity needs a confidence score in [0,1] reflecting how explicitly it is named.
- Output ONLY valid JSON matching this schema, no preamble, no markdown fences:
{
  "entities": [
    {"name": str, "entity_type": str, "attributes": {str: str}, "confidence": float}
  ],
  "relationships": [
    {"relationship_type": str, "source_name": str, "target_name": str, "confidence": float}
  ]
}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def _regex_assisted_attributes(text: str) -> dict[str, str]:
    """Deterministic extraction for high-stakes identifiers.

    EIN format is regular and auditable — pulling it via regex rather than
    relying solely on LLM transcription reduces the chance of a
    hallucinated or transposed identifier in a downstream graph edge.
    """
    attrs: dict[str, str] = {}
    ein_match = _EIN_RE.search(text)
    if ein_match:
        attrs["ein"] = ein_match.group()
    return attrs


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_extraction_model(chunk_text: str) -> dict[str, Any]:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=_EXTRACTION_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": chunk_text}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def extract_entities_and_relationships(
    chunk: Chunk,
) -> tuple[list[Entity], list[Relationship]]:
    """Extracts candidate entities/relationships from a single chunk.

    Returns empty lists (never raises past the retry budget) on persistent
    extraction failure — a missing graph edge is recoverable via re-run; a
    crashed ingestion pipeline is not.
    """
    try:
        parsed = _call_extraction_model(chunk.text)
    except Exception:
        return [], []

    regex_attrs = _regex_assisted_attributes(chunk.text)

    name_to_id: dict[str, str] = {}
    entities: list[Entity] = []
    for raw_entity in parsed.get("entities", []):
        entity_id = f"ent_{uuid.uuid4().hex[:12]}"
        name = raw_entity["name"]
        name_to_id[name] = entity_id
        attributes = {**raw_entity.get("attributes", {}), **regex_attrs}
        entities.append(
            Entity(
                entity_id=entity_id,
                entity_type=raw_entity["entity_type"],
                name=name,
                attributes=attributes,
                source_chunk_id=chunk.chunk_id,
                confidence=float(raw_entity.get("confidence", 0.5)),
            )
        )

    relationships: list[Relationship] = []
    for raw_rel in parsed.get("relationships", []):
        source_id = name_to_id.get(raw_rel["source_name"])
        target_id = name_to_id.get(raw_rel["target_name"])
        if source_id is None or target_id is None:
            # Relationship references an entity not extracted in this pass —
            # skip rather than create a dangling edge.
            continue
        relationships.append(
            Relationship(
                relationship_id=f"rel_{uuid.uuid4().hex[:12]}",
                relationship_type=raw_rel["relationship_type"],
                source_entity_id=source_id,
                target_entity_id=target_id,
                source_chunk_id=chunk.chunk_id,
                confidence=float(raw_rel.get("confidence", 0.5)),
            )
        )

    return entities, relationships


def build_graph_from_chunks(
    chunks: list[Chunk],
) -> tuple[list[Entity], list[Relationship]]:
    """Batch entry point used by ingest.py. Only operates on chunks whose
    source_type and content are likely to contain entity mentions —
    callers should pre-filter to application/financial-statement chunks
    rather than running this over the full policy corpus.
    """
    all_entities: list[Entity] = []
    all_relationships: list[Relationship] = []
    for chunk in chunks:
        entities, relationships = extract_entities_and_relationships(chunk)
        all_entities.extend(entities)
        all_relationships.extend(relationships)
    return all_entities, all_relationships
