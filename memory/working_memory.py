"""memory/working_memory.py

Working memory is the LangGraph state object for a single case, mirrored to
Redis so FastAPI's SSE endpoint can stream agent progress without coupling
to the LangGraph process. Redis is transport, not memory of record — the
authoritative state lives in the LangGraph checkpoint during execution and
is summarized to episodic memory before this module evicts it.

Naming follows .claude/rules/code-style.md: <tier>_<verb>.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import redis

from memory.schemas import CaseState, SSEEvent

_WORKING_MEMORY_TTL_SECONDS = 3600  # 1 hour post-decision, per memory-policy.md
_KEY_PREFIX = "uniloan:working:"
_SSE_CHANNEL_PREFIX = "uniloan:sse:"


def _redis_client() -> redis.Redis:
    return redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)


def _key(case_id: str) -> str:
    return f"{_KEY_PREFIX}{case_id}"


def working_write(case_state: CaseState) -> None:
    """Writes the full case state. Called by each LangGraph node after it
    updates its designated fields (see AGENTS.md memory tier assignment).
    Does not set a TTL on write — TTL is set explicitly at decision time by
    working_mark_decided, so an in-progress case is never evicted mid-flight.
    """
    client = _redis_client()
    case_state.updated_at = datetime.utcnow()
    client.set(_key(case_state.case_id), case_state.model_dump_json())


def working_read(case_id: str) -> CaseState | None:
    client = _redis_client()
    raw = client.get(_key(case_id))
    if raw is None:
        return None
    return CaseState.model_validate_json(raw)


def working_mark_decided(case_id: str) -> None:
    """Starts the eviction clock. Called once a decision packet is emitted
    or an escalation is resolved. Eviction itself is performed by
    memory_manager.evict, which first confirms the case was summarized to
    episodic memory.
    """
    client = _redis_client()
    case_state = working_read(case_id)
    if case_state is None:
        raise ValueError(f"No working memory found for case_id={case_id}")
    case_state.decided_at = datetime.utcnow()
    client.set(_key(case_id), case_state.model_dump_json())
    client.expireat(
        _key(case_id),
        int((datetime.utcnow() + timedelta(seconds=_WORKING_MEMORY_TTL_SECONDS)).timestamp()),
    )


def working_evict(case_id: str) -> bool:
    """Hard delete, bypassing the TTL. Only called by memory_manager.evict
    after confirming an episodic summary exists — never called directly by
    an agent.
    """
    client = _redis_client()
    deleted = client.delete(_key(case_id))
    return bool(deleted)


def working_publish_event(case_id: str, event: SSEEvent) -> None:
    """Publishes one agent-progress event to the case's SSE channel. The
    FastAPI SSE endpoint subscribes to uniloan:sse:{case_id} and streams
    these to the live agent timeline.
    """
    client = _redis_client()
    client.publish(f"{_SSE_CHANNEL_PREFIX}{case_id}", event.model_dump_json())


def working_subscribe(case_id: str) -> redis.client.PubSub:
    """Returns a PubSub handle for the FastAPI SSE endpoint to iterate over.
    Caller is responsible for closing it when the client disconnects.
    """
    client = _redis_client()
    pubsub = client.pubsub()
    pubsub.subscribe(f"{_SSE_CHANNEL_PREFIX}{case_id}")
    return pubsub
