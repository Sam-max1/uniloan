"""observability/tracer.py

Per-stage latency and input/output capture, logged to LangSmith and
mirrored to the case's SSE channel. This is what a LangSmith trace points
to when a golden-dataset case fails — the debugging loop (case fails ->
trace shows the agent step -> fix one target -> re-run the frozen dataset)
depends on every node being wrapped in this, not just having it available
as an unused utility. agent_runner.py wraps each LangGraph node with
traced_stage.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Iterator

from langsmith import Client as LangSmithClient

from memory import working_memory
from memory.schemas import SSEEvent

logger = logging.getLogger("uniloan.tracer")

_PROJECT = os.environ.get("LANGSMITH_PROJECT", "uniloan")


def _client() -> LangSmithClient | None:
    if not os.environ.get("LANGSMITH_API_KEY"):
        return None
    try:
        return LangSmithClient(api_key=os.environ["LANGSMITH_API_KEY"])
    except Exception:
        logger.debug("LangSmith client construction failed; tracing degrades to local logs only.", exc_info=True)
        return None


def _truncate(value: Any, max_chars: int = 2000) -> str:
    text = str(value)
    return text if len(text) <= max_chars else text[:max_chars] + "...[truncated]"


@contextmanager
def traced_stage(stage_name: str, case_id: str, **input_metadata: Any) -> Iterator[dict]:
    """Wraps one pipeline stage (a LangGraph node, a retrieval call, a tool
    call). Yields a mutable dict the caller populates with `output` before
    the context exits, so the trace captures what actually happened. A
    raised exception inside the block is recorded on the trace and
    re-raised — tracing never swallows a real failure.
    """
    client = _client()
    start = time.monotonic()
    run_id = None
    capture: dict[str, Any] = {"output": None}

    if client is not None:
        try:
            run = client.create_run(
                name=stage_name,
                run_type="chain",
                inputs={k: _truncate(v) for k, v in input_metadata.items()},
                project_name=_PROJECT,
                extra={"case_id": case_id},
            )
            run_id = getattr(run, "id", None)
        except Exception:
            logger.debug("LangSmith run creation failed for stage %s.", stage_name, exc_info=True)

    error_text: str | None = None
    try:
        yield capture
    except Exception as exc:
        error_text = str(exc)
        raise
    finally:
        latency_ms = (time.monotonic() - start) * 1000
        status = "error" if error_text else "ok"

        if client is not None and run_id is not None:
            try:
                client.update_run(
                    run_id,
                    outputs={"result": _truncate(capture["output"])} if capture["output"] is not None else None,
                    error=error_text,
                )
            except Exception:
                logger.debug("LangSmith run update failed for stage %s.", stage_name, exc_info=True)

        try:
            working_memory.working_publish_event(
                case_id,
                SSEEvent(
                    event_type="stage_traced",
                    agent=stage_name,
                    payload={"latency_ms": round(latency_ms, 1), "status": status},
                ),
            )
        except Exception:
            logger.debug("SSE publish failed for stage %s trace event.", stage_name, exc_info=True)

        logger.info("Stage %s for case %s: %s in %.1fms", stage_name, case_id, status, latency_ms)
