"""app/config.py

Environment-driven configuration. Most modules in this codebase read
os.environ directly at the point of use (consistent with .env.example) —
this module exists as the single validated, typed view used by main.py,
session_manager.py, and healthcheck.py, and as documentation of every
required variable in one place.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    anthropic_api_key: str = ""
    voyage_api_key: str = ""

    # Vector DB
    qdrant_url: str = "http://qdrant:6333"

    # Graph DB
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    # Relational DB
    postgres_dsn: str = "postgresql://uniloan:uniloan@postgres:5432/uniloan"

    # Cache / SSE transport
    redis_url: str = "redis://redis:6379/0"

    # Observability
    langsmith_api_key: str = ""
    langsmith_project: str = "uniloan"

    # Rate limiting
    rate_limit_rpm: int = 60

    # Escalation thresholds
    escalation_confidence_threshold: float = 0.75

    # MCP evidence server
    mcp_evidence_server_url: str = ""
    mcp_evidence_server_token: str = ""

    # App
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
