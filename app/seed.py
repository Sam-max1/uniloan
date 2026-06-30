"""app/seed.py

Initial knowledge base population: Postgres schema, the example policy
corpus into Qdrant, and the Neo4j constraints needed before any entity
promotion can occur. Run once against a fresh environment (and again
whenever the example/seed policy corpus changes) — re-running is safe,
since chunk IDs are stable hashes (knowledge/chunker.py) and Postgres
schema creation is idempotent.

Usage:
    python -m app.seed
"""
from __future__ import annotations

import logging
from pathlib import Path

from knowledge.ingest import ingest_policy_directory
from memory.episodic_memory import episodic_init_schema

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("uniloan.seed")

_DEFAULT_POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policy"


def seed_postgres_schema() -> None:
    logger.info("Creating Postgres schema (idempotent)...")
    episodic_init_schema()
    logger.info("Postgres schema ready.")


def seed_policy_corpus(policy_dir: Path = _DEFAULT_POLICY_DIR) -> None:
    if not policy_dir.exists() or not any(policy_dir.glob("*.txt")):
        logger.warning(
            "No policy .txt files found under %s — skipping corpus ingestion. "
            "Add policy manuals there and re-run, or point --policy-dir elsewhere.",
            policy_dir,
        )
        return
    logger.info("Ingesting policy corpus from %s...", policy_dir)
    count = ingest_policy_directory(policy_dir)
    logger.info("Ingested %d policy chunks.", count)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="UNILOAN initial knowledge base seed")
    parser.add_argument("--policy-dir", type=Path, default=_DEFAULT_POLICY_DIR)
    parser.add_argument("--skip-postgres", action="store_true")
    parser.add_argument("--skip-policy", action="store_true")
    args = parser.parse_args()

    if not args.skip_postgres:
        seed_postgres_schema()
    if not args.skip_policy:
        seed_policy_corpus(args.policy_dir)

    logger.info("Seed complete.")


if __name__ == "__main__":
    main()
