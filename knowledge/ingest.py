"""knowledge/ingest.py

Phase 1 entry point: source -> chunk -> enrich -> embed -> index.

Two pipelines:
  1. `ingest-policy`: walks a directory of policy/regulatory text files,
     chunks (semantic clause-boundary), enriches metadata, maps hierarchy,
     embeds via Voyage AI, upserts into the Qdrant policy index.
  2. `extract-graph-candidates`: runs graph_builder over a single
     application's parsed fields and writes CANDIDATE entities/relationships
     to a JSON file for human/Compliance-Officer review. This script does
     NOT write to Neo4j directly — Phase 2's memory_manager.py owns the
     promotion gate. Direct writes here would violate
     .claude/rules/memory-policy.md.

Usage:
    python -m knowledge.ingest ingest-policy --source-dir ./data/policy
    python -m knowledge.ingest extract-graph-candidates --case-id C123 \
        --fields-json ./data/cases/C123_fields.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import uuid
from pathlib import Path

import voyageai
import yaml
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tenacity import retry, stop_after_attempt, wait_exponential

from knowledge.chunker import chunk_policy_document
from knowledge.graph_builder import build_graph_from_chunks
from knowledge.hierarchy_mapper import map_chunks_to_hierarchy
from knowledge.metadata_enricher import enrich_chunks
from knowledge.schemas import Chunk, SourceType

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("uniloan.ingest")

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "index_config" / "policy_index.yaml"


def _load_index_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _embed_texts(texts: list[str], model: str) -> list[list[float]]:
    client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
    result = client.embed(texts, model=model, input_type="document")
    return result.embeddings


def _ensure_collection(client: QdrantClient, config: dict) -> None:
    collection_name = config["collection_name"]
    if client.collection_exists(collection_name):
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=config["embedding_dim"],
            distance=Distance.COSINE
            if config["distance_metric"] == "cosine"
            else Distance.DOT,
        ),
    )
    logger.info("Created Qdrant collection: %s", collection_name)


def _chunk_to_point(chunk: Chunk, vector: list[float]) -> PointStruct:
    payload = chunk.metadata.model_dump(mode="json")
    payload["text"] = chunk.text
    payload["chunk_id"] = chunk.chunk_id
    return PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)), vector=vector, payload=payload)


def ingest_policy_directory(source_dir: Path, product_type: str | None = None) -> int:
    config = _load_index_config()
    qdrant = QdrantClient(url=os.environ["QDRANT_URL"])
    _ensure_collection(qdrant, config)

    all_chunks: list[Chunk] = []
    for file_path in sorted(source_dir.glob("**/*.txt")):
        source_id = file_path.stem
        full_text = file_path.read_text(encoding="utf-8")
        chunks = chunk_policy_document(
            source_id,
            full_text,
            max_chunk_chars=config["chunking"]["max_chunk_chars"],
            overlap_chars=config["chunking"]["overlap_chars"],
        )
        logger.info("Chunked %s into %d chunks", file_path.name, len(chunks))
        all_chunks.extend(chunks)

    if not all_chunks:
        logger.warning("No .txt policy files found under %s", source_dir)
        return 0

    enriched = enrich_chunks(all_chunks, product_type=product_type)
    hierarchical = map_chunks_to_hierarchy(enriched)

    batch_size = 64
    total_upserted = 0
    for i in range(0, len(hierarchical), batch_size):
        batch = hierarchical[i : i + batch_size]
        vectors = _embed_texts([c.text for c in batch], model=config["embedding_model"])
        points = [_chunk_to_point(c, v) for c, v in zip(batch, vectors)]
        qdrant.upsert(collection_name=config["collection_name"], points=points)
        total_upserted += len(points)
        logger.info("Upserted batch %d-%d", i, i + len(batch))

    logger.info("Ingestion complete: %d chunks indexed into %s", total_upserted, config["collection_name"])
    return total_upserted


def extract_graph_candidates(case_id: str, fields: dict[str, str], output_path: Path) -> Path:
    """Runs entity/relationship extraction over a single case's fields and
    writes candidates to disk for Compliance Officer review. Does not write
    to Neo4j — see module docstring.
    """
    from knowledge.chunker import chunk_application_form

    chunks = chunk_application_form(case_id, fields)
    entities, relationships = build_graph_from_chunks(chunks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": case_id,
        "entities": [e.model_dump() for e in entities],
        "relationships": [r.model_dump() for r in relationships],
        "status": "pending_compliance_officer_approval",
    }
    output_path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info(
        "Wrote %d candidate entities, %d candidate relationships to %s",
        len(entities),
        len(relationships),
        output_path,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="UNILOAN Phase 1 ingestion pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    policy_parser = subparsers.add_parser("ingest-policy")
    policy_parser.add_argument("--source-dir", type=Path, required=True)
    policy_parser.add_argument("--product-type", type=str, default=None)

    graph_parser = subparsers.add_parser("extract-graph-candidates")
    graph_parser.add_argument("--case-id", type=str, required=True)
    graph_parser.add_argument("--fields-json", type=Path, required=True)
    graph_parser.add_argument(
        "--output", type=Path, default=Path("./data/graph_candidates")
    )

    args = parser.parse_args()

    if args.command == "ingest-policy":
        ingest_policy_directory(args.source_dir, product_type=args.product_type)
    elif args.command == "extract-graph-candidates":
        fields = json.loads(args.fields_json.read_text())
        output_file = args.output / f"{args.case_id}_candidates.json"
        extract_graph_candidates(args.case_id, fields, output_file)


if __name__ == "__main__":
    main()
