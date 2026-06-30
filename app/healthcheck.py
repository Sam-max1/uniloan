"""app/healthcheck.py

Dependency and model availability probe. Used by the Docker healthcheck
directive and the /healthz endpoint. Each check is independent and
timeboxed — one slow dependency should not make the whole probe hang.
"""
from __future__ import annotations

import os
import sys

import httpx
from neo4j import GraphDatabase
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text

_TIMEOUT_SECONDS = 5.0


def check_qdrant() -> tuple[bool, str]:
    try:
        client = QdrantClient(url=os.environ["QDRANT_URL"], timeout=_TIMEOUT_SECONDS)
        client.get_collections()
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def check_neo4j() -> tuple[bool, str]:
    try:
        driver = GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )
        driver.verify_connectivity()
        driver.close()
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def check_postgres() -> tuple[bool, str]:
    try:
        engine = create_engine(os.environ["POSTGRES_DSN"], pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def check_redis() -> tuple[bool, str]:
    try:
        import redis

        client = redis.Redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=_TIMEOUT_SECONDS)
        client.ping()
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def check_anthropic_api() -> tuple[bool, str]:
    """Checks reachability, not quota — a lightweight models-list call
    rather than a full completion, to keep the healthcheck cheap.
    """
    try:
        response = httpx.get(
            "https://api.anthropic.com/v1/models",
            headers={
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
            },
            timeout=_TIMEOUT_SECONDS,
        )
        if response.status_code == 200:
            return True, "ok"
        return False, f"status {response.status_code}"
    except Exception as exc:
        return False, str(exc)


def run_healthcheck() -> dict:
    checks = {
        "qdrant": check_qdrant(),
        "neo4j": check_neo4j(),
        "postgres": check_postgres(),
        "redis": check_redis(),
        "anthropic_api": check_anthropic_api(),
    }
    overall_healthy = all(ok for ok, _ in checks.values())
    return {
        "healthy": overall_healthy,
        "checks": {name: {"ok": ok, "detail": detail} for name, (ok, detail) in checks.items()},
    }


if __name__ == "__main__":
    result = run_healthcheck()
    print(result)
    sys.exit(0 if result["healthy"] else 1)
