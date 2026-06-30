"""tests/conftest.py

Shared fixtures. Per .claude/rules/testing.md, unit tests in this suite
never hit live Qdrant/Neo4j/Postgres/Redis/Anthropic — external boundaries
are mocked at the function that makes the call, while the surrounding
orchestration logic (decision_engine, evidence_synthesizer, agent_runner's
LangGraph wiring) runs for real. test_integration.py documents which
boundaries it patches and why.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

_REQUIRED_ENV_VARS = {
    "ANTHROPIC_API_KEY": "test-key",
    "VOYAGE_API_KEY": "test-key",
    "QDRANT_URL": "http://qdrant:6333",
    "NEO4J_URI": "bolt://neo4j:7687",
    "NEO4J_USER": "neo4j",
    "NEO4J_PASSWORD": "test-password",
    "POSTGRES_DSN": "postgresql://uniloan:uniloan@postgres:5432/uniloan",
    "REDIS_URL": "redis://redis:6379/0",
    "LANGSMITH_API_KEY": "",
    "LANGSMITH_PROJECT": "uniloan-test",
    "RATE_LIMIT_RPM": "60",
    "ESCALATION_CONFIDENCE_THRESHOLD": "0.75",
    "MCP_EVIDENCE_SERVER_URL": "http://mcp-evidence:9000",
    "MCP_EVIDENCE_SERVER_TOKEN": "test-token",
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """Every test gets a complete, fake-but-valid environment so importing
    any module never crashes on a missing os.environ key, and no test
    accidentally reaches a real external endpoint.
    """
    for key, value in _REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    yield


class FakeRedis:
    """In-memory stand-in for redis.Redis, covering the subset of the API
    memory/working_memory.py uses. Avoids requiring a live Redis for
    working-memory unit tests.
    """

    def __init__(self):
        self._store: dict[str, str] = {}
        self._published: list[tuple[str, str]] = []
        self._ttls: dict[str, int] = {}

    def set(self, key, value):
        self._store[key] = value
        return True

    def get(self, key):
        return self._store.get(key)

    def delete(self, key):
        existed = key in self._store
        self._store.pop(key, None)
        self._ttls.pop(key, None)
        return 1 if existed else 0

    def expireat(self, key, timestamp):
        self._ttls[key] = timestamp
        return True

    def publish(self, channel, message):
        self._published.append((channel, message))
        return 1

    def pubsub(self):
        raise NotImplementedError("FakeRedis.pubsub() not needed by current unit tests.")


@pytest.fixture
def fake_redis(monkeypatch):
    fake = FakeRedis()
    import memory.working_memory as working_memory_module

    monkeypatch.setattr(working_memory_module, "_redis_client", lambda: fake)
    return fake


@pytest.fixture(scope="session")
def golden_dataset() -> list[dict]:
    path = Path(__file__).resolve().parent.parent / "observability" / "golden_dataset.json"
    return json.loads(path.read_text())


@pytest.fixture
def sample_case_state():
    from memory.schemas import CaseState

    return CaseState(
        case_id="case_test_0001",
        borrower_id="borrower_test_0001",
        raw_fields={
            "loan_amount": "75000",
            "term_months": "36",
            "state": "CA",
            "legal_business_name": "Test Business LLC",
            "loan_purpose": "Equipment purchase for kitchen expansion",
        },
    )
