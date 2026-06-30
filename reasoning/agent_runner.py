"""reasoning/agent_runner.py

Wires the four UNILOAN agents into a LangGraph graph with conditional
branching, retry/backoff per node, working-memory sync after every step
(for the SSE timeline), and forced escalation on persistent node failure.
This is the only module that knows about LangGraph wiring — agent modules
under agents/ stay pure (CaseState) -> CaseState and are unit-testable
without a graph.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable

from langgraph.graph import END, StateGraph
from tenacity import Retrying, stop_after_attempt, wait_exponential

from agents.compliance_checker import run_compliance_checker
from agents.credit_risk_scorer import run_credit_risk_scorer
from agents.review_synthesizer import run_review_synthesizer
from agents.term_extractor import run_term_extractor
from memory import working_memory
from memory.schemas import CaseState, SSEEvent
from observability.tracer import traced_stage
from query_understanding.schemas import IntakeType
from reasoning.schemas import DecisionPacket

logger = logging.getLogger("uniloan.agent_runner")

_MAX_NODE_ATTEMPTS = 3


def _run_node_with_retry(
    node_fn: Callable[[CaseState], CaseState], case_state: CaseState, node_name: str
) -> CaseState:
    """Retries a node up to _MAX_NODE_ATTEMPTS times with exponential
    backoff. On exhaustion, forces the case into a state decision_engine
    will escalate on — never falls back to an ungrounded guess.
    """
    try:
        for attempt in Retrying(
            stop=stop_after_attempt(_MAX_NODE_ATTEMPTS),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            reraise=True,
        ):
            with attempt:
                with traced_stage(node_name, case_state.case_id, status=case_state.status.value) as trace:
                    result = node_fn(case_state)
                    trace["output"] = result.decision or result.status.value
                working_memory.working_publish_event(
                    case_state.case_id,
                    SSEEvent(event_type="node_completed", agent=node_name, payload={"status": "ok"}),
                )
                working_memory.working_write(result)
                return result
    except Exception:
        logger.error("Node %s exhausted retries for case %s.", node_name, case_state.case_id, exc_info=True)
        working_memory.working_publish_event(
            case_state.case_id,
            SSEEvent(
                event_type="node_failed",
                agent=node_name,
                payload={"reason": "retries_exhausted"},
            ),
        )
        forced = case_state.model_copy(update={"risk_band": "High", "confidence": 0.0})
        working_memory.working_write(forced)
        return forced

    # Unreachable: the Retrying loop either returns inside `with attempt`
    # or raises after exhausting attempts, caught above.
    raise AssertionError("unreachable")


def _node_term_extractor(state: dict) -> dict:
    case_state = CaseState.model_validate(state)
    updated = _run_node_with_retry(run_term_extractor, case_state, "term_extractor")
    return updated.model_dump()


def _node_compliance_checker(state: dict) -> dict:
    case_state = CaseState.model_validate(state)
    updated = _run_node_with_retry(run_compliance_checker, case_state, "compliance_checker")
    return updated.model_dump()


def _node_credit_risk_scorer(state: dict) -> dict:
    case_state = CaseState.model_validate(state)
    updated = _run_node_with_retry(run_credit_risk_scorer, case_state, "credit_risk_scorer")
    return updated.model_dump()


def _route_after_compliance(state: dict) -> str:
    case_state = CaseState.model_validate(state)
    has_hard_violation = any(f.severity == "hard_violation" for f in case_state.compliance_flags)
    return END if has_hard_violation else "credit_risk_scorer"


def _build_graph():
    graph = StateGraph(dict)
    graph.add_node("term_extractor", _node_term_extractor)
    graph.add_node("compliance_checker", _node_compliance_checker)
    graph.add_node("credit_risk_scorer", _node_credit_risk_scorer)

    graph.set_entry_point("term_extractor")
    graph.add_edge("term_extractor", "compliance_checker")
    graph.add_conditional_edges(
        "compliance_checker",
        _route_after_compliance,
        {"credit_risk_scorer": "credit_risk_scorer", END: END},
    )
    graph.add_edge("credit_risk_scorer", END)
    return graph.compile()


_compiled_graph = _build_graph()


def run_case(
    case_state: CaseState, intake_type: IntakeType = IntakeType.NEW_APPLICATION
) -> tuple[CaseState, DecisionPacket | None]:
    """Full five-step loop entry point. Runs Term Extractor -> Compliance
    Checker -> (conditionally) Credit Risk Scorer via LangGraph, then always
    runs Review Synthesizer (Phase 5's decision/escalation logic lives
    there, regardless of which path the graph took).
    """
    working_memory.working_write(case_state)
    raw_result = _compiled_graph.invoke(case_state.model_dump())
    graph_final_state = CaseState.model_validate(raw_result)

    final_state, packet = _run_node_with_retry_review(graph_final_state, intake_type)

    working_memory.working_write(final_state)
    working_memory.working_mark_decided(final_state.case_id)
    working_memory.working_publish_event(
        final_state.case_id,
        SSEEvent(
            event_type="case_closed",
            agent="review_synthesizer",
            payload={"status": final_state.status.value, "decision": final_state.decision},
        ),
    )
    return final_state, packet


def _run_node_with_retry_review(
    case_state: CaseState, intake_type: IntakeType
) -> tuple[CaseState, DecisionPacket | None]:
    try:
        for attempt in Retrying(
            stop=stop_after_attempt(_MAX_NODE_ATTEMPTS),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            reraise=True,
        ):
            with attempt:
                return run_review_synthesizer(case_state, intake_type)
    except Exception:
        logger.error(
            "review_synthesizer exhausted retries for case %s.", case_state.case_id, exc_info=True
        )
        from memory.schemas import CaseStatus

        forced = case_state.model_copy(update={"status": CaseStatus.ESCALATED, "decision": "escalate"})
        return forced, None

    raise AssertionError("unreachable")
