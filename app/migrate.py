"""app/migrate.py

Schema and index evolution: Postgres tables, Neo4j constraints, and the
Qdrant policy collection. Safe to re-run — every operation here is
idempotent (CREATE TABLE IF NOT EXISTS semantics via SQLAlchemy's
create_all, Neo4j CREATE CONSTRAINT IF NOT EXISTS, Qdrant's
collection_exists check before create).

This bootstraps structure only — app/seed.py loads the actual example data
on top of it. Once the Postgres schema needs versioned, reversible
migrations beyond initial bootstrap, this should hand off to Alembic
(already in pyproject.toml's dependencies) rather than growing more
ad hoc DDL here.

Usage:
    python -m app.migrate
"""
from __future__ import annotations

import logging
from pathlib import Path

import yaml
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

import os

from memory.episodic_memory import episodic_init_schema

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("uniloan.migrate")

_ENTITY_GRAPH_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "index_config" / "entity_graph_config.yaml"
)
_POLICY_INDEX_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "index_config" / "policy_index.yaml"
)


def migrate_postgres() -> None:
    logger.info("Applying Postgres schema...")
    episodic_init_schema()
    logger.info("Postgres schema applied (cases, overrides, eval_runs, learnings).")


def migrate_neo4j_constraints() -> None:
    with open(_ENTITY_GRAPH_CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    )
    try:
        with driver.session() as session:
            for constraint in config["constraints"]:
                label = constraint["label"]
                prop = constraint["property"]
                constraint_name = f"{label.lower()}_{prop}_unique"
                session.run(
                    f"CREATE CONSTRAINT {constraint_name} IF NOT EXISTS "
                    f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
                )
                logger.info("Applied Neo4j constraint: %s", constraint_name)
    finally:
        driver.close()


def migrate_qdrant_collection() -> None:
    with open(_POLICY_INDEX_CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    client = QdrantClient(url=os.environ["QDRANT_URL"])
    collection_name = config["collection_name"]
    if client.collection_exists(collection_name):
        logger.info("Qdrant collection '%s' already exists.", collection_name)
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=config["embedding_dim"],
            distance=Distance.COSINE if config["distance_metric"] == "cosine" else Distance.DOT,
        ),
    )
    logger.info("Created Qdrant collection: %s", collection_name)


def main() -> None:
    migrate_postgres()
    migrate_neo4j_constraints()
    migrate_qdrant_collection()
    logger.info("Migration complete.")


if __name__ == "__main__":
    main()
