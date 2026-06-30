"""tests/test_integration.py

Full five-step loop end-to-end on a clean case and a forced-escalation
case, per .claude/rules/testing.md. The real orchestration logic under
test: agent_runner's LangGraph wiring (including the hard-violation
short-circuit), decision_engine's escalation gates, and evidence_synthesizer's
merge/contradiction logic.

What's mocked and why: every external network boundary (Anthropic calls
inside reasoning_chain/evidence_synthesizer/credit_risk_scorer/query_rewriter,
retrieval against Qdrant, MCP evidence server calls, Postgres/Redis/Neo4j
clients) is patched at the function that makes the call. This is an
orchestration-level integration test, not a live-infra test — those
boundaries are covered individually in test_retrieval.py, test_reasoning.py,
and test_memory.py, and exercised against real infra in CI's docker-compose
environment, not here.
"""
from __future__ import annotations

from memory.schemas import CaseStatus
from query_understanding.schemas import IntakeType
from reasoning.schemas import ReasoningStepOutput, Claim
from retrieval.schemas import QueryType, RetrievalResult


def _stub_retrieval_result(query_type: QueryType, requesting_agent: str) -> RetrievalResult:
    return RetrievalResult(
        query_type=query_type,
        requesting_agent=requesting_agent,
        original_query="stub query",
        candidates=[],
        reranked=True,
        context_expanded=True,
    )


def _patch_common_externals(monkeypatch, *, hard_violation: bool, low_confidence: bool = False):
    """Shared patch set for both the clean and escalation scenarios. The
    only thing that differs between scenarios is what compliance_checker
    and credit_risk_scorer's reasoning calls return.
    """
    import query_understanding.query_rewriter as query_rewriter
    import agents.compliance_checker as compliance_checker_module
    import agents.credit_risk_scorer as credit_risk_scorer_module
    import memory.working_memory as working_memory_module
    from memory import memory_manager
    from observability import tracer as tracer_module

    # query_rewriter's loan-purpose categorization call.
    monkeypatch.setattr(query_rewriter, "_categorize_purpose", lambda text: "equipment_purchase")

    # Retrieval: both agents call retrieval_router.route; stub it out
    # entirely since retrieval correctness is covered in test_retrieval.py.
    monkeypatch.setattr(
        compliance_checker_module,
        "route_retrieval",
        lambda query_type, agent, query_text, **filters: _stub_retrieval_result(query_type, agent),
    )
    monkeypatch.setattr(
        credit_risk_scorer_module,
        "route_retrieval",
        lambda query_type, agent, query_text, **filters: _stub_retrieval_result(query_type, agent),
    )

    # Compliance Checker's reasoning pass.
    if hard_violation:
        compliance_claims = [
            Claim(text="Borrower has a disqualifying prior default on record.", source_ref="Internal-Policy-9.2", confidence=0.95)
        ]
    else:
        compliance_claims = [
            Claim(text="All required documentation present.", source_ref="SBA-7a-4.3", confidence=0.9)
        ]
    monkeypatch.setattr(
        compliance_checker_module,
        "run_reasoning_chain",
        lambda *a, **k: ReasoningStepOutput(agent="compliance_checker", claims=compliance_claims, rejected_claim_count=0, raw_summary="stub"),
    )

    # Compliance Checker's tool calls and episodic check.
    from reasoning.schemas import ToolCallResult

    monkeypatch.setattr(compliance_checker_module, "lookup_business_registry", lambda *a, **k: ToolCallResult(tool_name="business_registry_lookup", success=True, outputs={"registered": True}))
    monkeypatch.setattr(compliance_checker_module, "lookup_prior_defaults", lambda *a, **k: ToolCallResult(tool_name="prior_default_lookup", success=True, outputs={"defaults": []}))
    monkeypatch.setattr(memory_manager, "route_episodic_query", lambda agent, borrower_id: [])

    # Credit Risk Scorer's reasoning pass and scoring call.
    monkeypatch.setattr(
        credit_risk_scorer_module,
        "run_reasoning_chain",
        lambda *a, **k: ReasoningStepOutput(agent="credit_risk_scorer", claims=[Claim(text="No adverse risk factors found.", source_ref="SBA-7a-2.1", confidence=0.85)], rejected_claim_count=0, raw_summary="stub"),
    )
    monkeypatch.setattr(credit_risk_scorer_module, "lookup_credit_bureau", lambda *a, **k: __import__("reasoning.schemas", fromlist=["ToolCallResult"]).ToolCallResult(tool_name="credit_bureau_lookup", success=True, outputs={"score": 720}))

    risk_band = "Medium" if low_confidence else "Low"
    confidence = 0.5 if low_confidence else 0.92
    monkeypatch.setattr(
        credit_risk_scorer_module,
        "_score_risk",
        lambda summaries, bureau_data: {"risk_band": risk_band, "confidence": confidence, "rationale": "stub"},
    )

    # Evidence synthesizer's LLM calls (contradiction check, counterfactuals).
    # _call_model is shared by both; discriminate on the system prompt so
    # each gets a response of the shape its caller expects (an object for
    # the contradiction check, an array for counterfactual generation).
    import reasoning.evidence_synthesizer as evidence_synthesizer_module

    def _fake_call_model(system_prompt: str, user_content: str, max_tokens: int) -> str:
        if "counterfactual" in system_prompt.lower():
            return "[]"
        return '{"contradicts": false, "explanation": ""}'

    monkeypatch.setattr(evidence_synthesizer_module, "_call_model", _fake_call_model)

    # Working memory: route through an in-process dict instead of Redis.
    store: dict[str, object] = {}
    monkeypatch.setattr(working_memory_module, "working_write", lambda state: store.__setitem__(state.case_id, state))
    monkeypatch.setattr(working_memory_module, "working_read", lambda case_id: store.get(case_id))
    monkeypatch.setattr(working_memory_module, "working_publish_event", lambda case_id, event: None)
    monkeypatch.setattr(working_memory_module, "working_mark_decided", lambda case_id: None)

    # Tracer: no-op LangSmith client so traced_stage degrades to local-only.
    monkeypatch.setattr(tracer_module, "_client", lambda: None)

    return store


class TestFullPipelineCleanCase:
    def test_clean_case_reaches_decided_with_packet(self, monkeypatch, sample_case_state):
        from reasoning.agent_runner import run_case

        _patch_common_externals(monkeypatch, hard_violation=False)

        final_state, packet = run_case(sample_case_state, intake_type=IntakeType.NEW_APPLICATION)

        assert final_state.status == CaseStatus.DECIDED
        assert final_state.decision in ("approve", "deny")
        assert packet is not None
        assert packet.case_id == sample_case_state.case_id
        assert all(c.source_ref for c in packet.cited_evidence)  # every cited claim still carries a source_ref


class TestFullPipelineEscalationCase:
    def test_hard_violation_short_circuits_credit_risk_scorer_and_escalates(self, monkeypatch, sample_case_state):
        from reasoning.agent_runner import run_case
        import reasoning.agent_runner as agent_runner_module

        _patch_common_externals(monkeypatch, hard_violation=True)

        # agent_runner.py imports run_credit_risk_scorer by name
        # (`from agents.credit_risk_scorer import run_credit_risk_scorer`),
        # so the call site to intercept is agent_runner's own bound
        # reference, not agents.credit_risk_scorer's module attribute.
        risk_scorer_calls = []
        original = agent_runner_module.run_credit_risk_scorer
        monkeypatch.setattr(
            agent_runner_module,
            "run_credit_risk_scorer",
            lambda state: (risk_scorer_calls.append(state.case_id), original(state))[1],
        )

        final_state, packet = run_case(sample_case_state, intake_type=IntakeType.NEW_APPLICATION)

        assert final_state.status == CaseStatus.ESCALATED
        assert final_state.decision == "escalate"
        assert packet is None
        assert risk_scorer_calls == [], "Credit Risk Scorer should be skipped on a hard compliance violation."

    def test_low_confidence_risk_score_escalates_via_review_synthesizer(self, monkeypatch, sample_case_state):
        from reasoning.agent_runner import run_case

        _patch_common_externals(monkeypatch, hard_violation=False, low_confidence=True)

        final_state, packet = run_case(sample_case_state, intake_type=IntakeType.NEW_APPLICATION)

        assert final_state.status == CaseStatus.ESCALATED
        assert final_state.decision == "escalate"
        assert packet is None
