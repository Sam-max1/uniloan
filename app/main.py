"""app/main.py

FastAPI application entry point. Routes: case intake, the live SSE agent
timeline, decision packet retrieval, human override submission, and the
offline eval trigger. Rate-limited via slowapi to protect hosted LLM
credits per the project requirement.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sse_starlette.sse import EventSourceResponse

from app.config import get_settings
from app.healthcheck import run_healthcheck
from app.session_manager import IntakeBlockedError, create_session, process_case, terminate_session
from memory import episodic_memory, working_memory
from memory.schemas import CaseStatus
from query_understanding.schemas import IntakeType
from reasoning.response_formatter import render_json, render_pdf
from reflection.feedback_integrator import ingest_override
from reflection.improvement_log import get_history
from security.access_controller import AccessDeniedError, Role, require_role_for_override
from security.output_filter import run_output_filter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("uniloan.main")

settings = get_settings()
limiter = Limiter(key_func=get_remote_address, default_limits=[f"{settings.rate_limit_rpm}/minute"])

app = FastAPI(title="UNILOAN", description="Underwriting Network Intelligence for Loan Origination, Analysis & Navigation")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

_PACKETS_DIR = Path(__file__).resolve().parent.parent / "data" / "packets"


class CaseIntakeRequest(BaseModel):
    borrower_id: str
    raw_fields: dict[str, str]
    case_id_reference: str | None = None
    appeal_flag: bool = False
    auditor_token: str | None = None
    free_text_note: str | None = None


class OverrideRequest(BaseModel):
    overriding_role: str
    original_decision: str
    corrected_decision: str
    reason: str


@app.get("/healthz")
def healthz() -> JSONResponse:
    result = run_healthcheck()
    return JSONResponse(content=result, status_code=200 if result["healthy"] else 503)


def _process_and_close(case_id: str, intake_type: IntakeType) -> None:
    """Background task: runs the full five-step loop, exports the packet,
    and terminates the session if the case reached a terminal status.
    """
    try:
        final_state, packet = process_case(case_id, intake_type)
    except Exception:
        logger.error("Background processing failed for case %s.", case_id, exc_info=True)
        return

    if packet is not None:
        scrubbed_packet, validation = run_output_filter(packet)
        if not validation.valid:
            logger.warning("Case %s packet failed output validation: %s", case_id, validation.violations)
        _PACKETS_DIR.mkdir(parents=True, exist_ok=True)
        (_PACKETS_DIR / f"{case_id}.json").write_text(json.dumps(render_json(scrubbed_packet), default=str, indent=2))
        try:
            render_pdf(scrubbed_packet, _PACKETS_DIR / f"{case_id}.pdf")
        except Exception:
            logger.warning("PDF export failed for case %s.", case_id, exc_info=True)

    if final_state.status in (CaseStatus.DECIDED, CaseStatus.ESCALATED, CaseStatus.RESOLVED):
        terminate_session(case_id)


@app.post("/cases")
@limiter.limit(f"{settings.rate_limit_rpm}/minute")
def submit_case(request: Request, payload: CaseIntakeRequest, background_tasks: BackgroundTasks) -> dict:
    raw_intake = dict(payload.raw_fields)
    if payload.case_id_reference:
        raw_intake["case_id_reference"] = payload.case_id_reference
    if payload.appeal_flag:
        raw_intake["appeal_flag"] = payload.appeal_flag
    if payload.auditor_token:
        raw_intake["auditor_token"] = payload.auditor_token
    if payload.free_text_note:
        raw_intake["free_text_note"] = payload.free_text_note

    try:
        case_id, classification = create_session(raw_intake, payload.borrower_id)
    except IntakeBlockedError as exc:
        raise HTTPException(status_code=400, detail=f"Intake blocked: {exc.reason}") from exc

    background_tasks.add_task(_process_and_close, case_id, classification.intake_type)

    return {
        "case_id": case_id,
        "intake_type": classification.intake_type.value,
        "events_url": f"/cases/{case_id}/events",
        "status_url": f"/cases/{case_id}",
    }


@app.get("/cases/{case_id}")
def get_case(case_id: str) -> dict:
    case_state = working_memory.working_read(case_id)
    if case_state is not None:
        return {"status": case_state.status.value, "decision": case_state.decision, "in_progress": True}

    summary = episodic_memory.episodic_read_by_case(case_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found.")
    return {
        "status": "closed",
        "decision": summary.decision,
        "risk_band": summary.risk_band,
        "confidence": summary.confidence,
        "in_progress": False,
    }


@app.get("/cases/{case_id}/events")
async def case_events(case_id: str, request: Request) -> EventSourceResponse:
    pubsub = await run_in_threadpool(working_memory.working_subscribe, case_id)

    async def event_generator():
        try:
            while True:
                if await request.is_disconnected():
                    break
                message = await run_in_threadpool(pubsub.get_message, timeout=1.0)
                if message and message.get("type") == "message":
                    yield {"event": "agent_update", "data": message["data"]}
                else:
                    await asyncio.sleep(0.5)
        finally:
            await run_in_threadpool(pubsub.close)

    return EventSourceResponse(event_generator())


@app.get("/cases/{case_id}/packet")
def get_packet(case_id: str, format: str = "json") -> FileResponse:
    suffix = "pdf" if format == "pdf" else "json"
    path = _PACKETS_DIR / f"{case_id}.{suffix}"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No {suffix} packet found for case {case_id}.")
    return FileResponse(path)


@app.post("/cases/{case_id}/override")
def submit_override(case_id: str, payload: OverrideRequest, x_uniloan_role: str = Header(...)) -> dict:
    try:
        role = Role(x_uniloan_role)
        require_role_for_override(role)
    except (ValueError, AccessDeniedError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    case_state = working_memory.working_read(case_id)
    if case_state is None:
        raise HTTPException(
            status_code=404, detail=f"Case {case_id} has no working memory; cannot attach override context."
        )

    override = ingest_override(
        case_id=case_id,
        overriding_role=payload.overriding_role,
        original_decision=payload.original_decision,
        corrected_decision=payload.corrected_decision,
        reason=payload.reason,
        case_state=case_state,
    )
    return {"override_id": override.override_id, "recorded_at": override.timestamp.isoformat()}


@app.post("/eval/run")
def trigger_eval(background_tasks: BackgroundTasks, x_uniloan_role: str = Header(...), fix_description: str | None = None) -> dict:
    try:
        role = Role(x_uniloan_role)
        if role not in (Role.COMPLIANCE_OFFICER, Role.AUDITOR):
            raise AccessDeniedError("Only Compliance Officer or Auditor may trigger an eval run.")
    except (ValueError, AccessDeniedError) as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    from observability.eval_pipeline import run as run_eval_pipeline

    background_tasks.add_task(run_eval_pipeline, fix_description)
    return {"status": "eval_run_started"}


@app.get("/eval/history")
def eval_history(dataset_version: str = "v1", limit: int = 10) -> list[dict]:
    runs = get_history(dataset_version, limit=limit)
    return [r.model_dump(mode="json") for r in runs]
