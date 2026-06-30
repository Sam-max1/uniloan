"""memory/long_term_memory.py

Read/write interface for both Long-Term Memory stores: Qdrant (policy
vector index) and Neo4j (entity graph). Per memory-policy.md, the write
functions in this module are NOT for agent use — they exist so
memory_manager.promote() has something to call after the approval gate
passes. retrieval_router.py (Phase 3) calls only the read functions.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from knowledge.schemas import Entity, Relationship

_POLICY_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "index_config" / "policy_index.yaml"
)


def _load_policy_config() -> dict:
    with open(_POLICY_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _qdrant_client() -> QdrantClient:
    return QdrantClient(url=os.environ["QDRANT_URL"])


def _neo4j_driver():
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


# --- Qdrant: policy vector index --------------------------------------------


def ltm_query_policy_vectors(
    query_vector: list[float],
    top_k: int = 25,
    jurisdiction: str | None = None,
    product_type: str | None = None,
) -> list[dict]:
    """Raw vector search against the policy index. Hybrid fusion with BM25
    and re-ranking happen in retrieval/retriever.py and retrieval/reranker.py
    (Phase 3) — this function returns unranked semantic candidates only.
    """
    config = _load_policy_config()
    client = _qdrant_client()

    conditions = []
    if jurisdiction:
        conditions.append(FieldCondition(key="jurisdiction", match=MatchValue(value=jurisdiction)))
    if product_type:
        conditions.append(FieldCondition(key="product_type", match=MatchValue(value=product_type)))
    query_filter = Filter(must=conditions) if conditions else None

    hits = client.query_points(
        collection_name=config["collection_name"],
        query=query_vector,
        limit=top_k,
        query_filter=query_filter,
        with_payload=True,
    )
    return [{"score": h.score, **h.payload} for h in hits.points]


def ltm_scroll_policy_corpus(batch_size: int = 256) -> list[dict]:
    """Scrolls the full policy collection. Used only to build the in-memory
    BM25 corpus index for hybrid search (retrieval/retriever.py) — the
    policy corpus is internal and bounded in size, so a full in-memory
    sparse index is the pragmatic choice over standing up a separate search
    engine. Not used for any agent-facing query; agents go through
    ltm_query_policy_vectors.
    """
    config = _load_policy_config()
    client = _qdrant_client()
    all_points: list[dict] = []
    next_offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=config["collection_name"],
            limit=batch_size,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        all_points.extend({"id": str(p.id), **p.payload} for p in points)
        if next_offset is None:
            break
    return all_points


def ltm_query_policy_siblings(source_id: str) -> list[dict]:
    """Returns all chunks from the same source document, ordered by
    chunk_id, for parent/sibling context expansion (Layer 2,
    context_expander.py).
    """
    config = _load_policy_config()
    client = _qdrant_client()
    points, _ = client.scroll(
        collection_name=config["collection_name"],
        scroll_filter=Filter(
            must=[FieldCondition(key="source_id", match=MatchValue(value=source_id))]
        ),
        limit=200,
        with_payload=True,
        with_vectors=False,
    )
    results = [{"id": str(p.id), **p.payload} for p in points]
    return sorted(results, key=lambda r: r.get("chunk_id", ""))


def ltm_chunk_exists(chunk_id: str) -> bool:
    """Used by security/output_filter.py to confirm a cited chunk_id
    actually resolves to a real, currently-indexed policy chunk before a
    decision packet is exported. Reconstructs the deterministic point ID
    the same way knowledge/ingest.py assigned it at write time.
    """
    import uuid as _uuid

    config = _load_policy_config()
    client = _qdrant_client()
    point_id = str(_uuid.uuid5(_uuid.NAMESPACE_URL, chunk_id))
    points = client.retrieve(collection_name=config["collection_name"], ids=[point_id])
    return len(points) > 0


def ltm_write_policy_chunks(points: list[dict]) -> None:
    """Used only by knowledge/ingest.py's explicit ingestion pipeline, not
    by any agent at runtime. See Design Principle 1 (retrieve before
    guessing) and the LTM update policy: explicit ingestion only.
    """
    raise NotImplementedError(
        "Policy chunk writes go through knowledge/ingest.py, which owns "
        "embedding + batching. This stub exists to document the boundary: "
        "no other module should write policy vectors directly."
    )


# --- Neo4j: entity graph -----------------------------------------------------


def ltm_query_graph(cypher: str, params: dict | None = None) -> list[dict]:
    """Read-only graph traversal. Used by Credit Risk Scorer via
    retrieval_router.py for one-hop borrower/guarantor/collateral lookups.
    """
    driver = _neo4j_driver()
    try:
        with driver.session() as session:
            result = session.run(cypher, params or {})
            return [record.data() for record in result]
    finally:
        driver.close()


def ltm_query_borrower_graph(borrower_entity_id: str) -> list[dict]:
    """Convenience wrapper: one-hop neighbors of a borrower (guarantors,
    owned business entities, prior defaults, collateral).
    """
    cypher = """
    MATCH (b {entity_id: $borrower_entity_id})-[r]-(n)
    RETURN type(r) AS relationship_type, labels(n) AS entity_labels,
           n.entity_id AS entity_id, n.name AS name, n.attributes AS attributes
    """
    return ltm_query_graph(cypher, {"borrower_entity_id": borrower_entity_id})


def ltm_write_entities(entities: list[Entity], relationships: list[Relationship]) -> None:
    """Writes APPROVED entities/relationships to Neo4j. Only called by
    memory_manager.promote() after the dedup + confidence + Compliance
    Officer approval gate has passed. Uses MERGE so re-promotion of an
    already-confirmed entity is idempotent rather than duplicating nodes.
    """
    driver = _neo4j_driver()
    try:
        with driver.session() as session:
            for entity in entities:
                session.run(
                    f"""
                    MERGE (n:{entity.entity_type} {{entity_id: $entity_id}})
                    SET n.name = $name, n.attributes = $attributes,
                        n.confidence = $confidence
                    """,
                    {
                        "entity_id": entity.entity_id,
                        "name": entity.name,
                        "attributes": entity.attributes,
                        "confidence": entity.confidence,
                    },
                )
            for rel in relationships:
                session.run(
                    f"""
                    MATCH (a {{entity_id: $source_id}}), (b {{entity_id: $target_id}})
                    MERGE (a)-[r:{rel.relationship_type.upper()}]->(b)
                    SET r.confidence = $confidence
                    """,
                    {
                        "source_id": rel.source_entity_id,
                        "target_id": rel.target_entity_id,
                        "confidence": rel.confidence,
                    },
                )
    finally:
        driver.close()
