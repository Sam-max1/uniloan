"""tests/test_reasoning.py

Chain-of-thought citation enforcement, decision_engine escalation
thresholds, and tool_caller schema validation. Per
.claude/rules/testing.md: escalation thresholds must be asserted to FORCE
escalation, not merely correlate with it.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from memory.schemas import CaseState, ComplianceFlag, ContradictionRecord, TermExtraction
from query_understanding.schemas import IntakeType
from reasoning.schemas import Claim, DecisionAction


class TestClaimSourceRefValidation:
    @pytest.mark.parametrize("bad_ref", ["", "none", "None", "n/a", "unknown", "  "])
    def test_placeholder_source_ref_rejected(self, bad_ref):
        with pytest.raises(ValidationError):
            Claim(text="some fact", source_ref=bad_ref, confidence=0.9)

    def test_real_source_ref_accepted(self):
        claim = Claim(text="some fact", source_ref="chk_policy_0001_abcd1234", confidence=0.9)
        assert claim.source_ref == "chk_policy_0001_abcd1234"


class TestReasoningChainCitationEnforcement:
    def test_claims_without_valid_source_ref_are_dropped_not_coerced(self, monkeypatch):
        from reasoning import reasoning_chain

        monkeypatch.setattr(
            reasoning_chain,
            "_call_reasoning_model",
            lambda system_prompt, user_content: {
                "claims": [
                    {"text": "well-grounded claim", "source_ref": "chk_real_0001", "confidence": 0.9},
                    {"text": "ungrounded claim", "source_ref": "unknown", "confidence": 0.5},
                ],
                "summary": "test summary",
            },
        )

        result = reasoning_chain.run_reasoning_chain(
            "compliance_checker", "instructions", "task", evidence=[]
        )

        assert len(result.claims) == 1
        assert result.claims[0].text == "well-grounded claim"
        assert result.rejected_claim_count == 1

    def test_model_failure_returns_empty_claims_not_an_exception(self, monkeypatch):
        from reasoning import reasoning_chain

        def _raise(*args, **kwargs):
            raise RuntimeError("simulated API failure")

        monkeypatch.setattr(reasoning_chain, "_call_reasoning_model", _raise)

        result = reasoning_chain.run_reasoning_chain("compliance_checker", "instructions", "task", evidence=[])

        assert result.claims == []
        assert "failed" in result.raw_summary.lower()


class TestDecisionEngineEscalationThresholds:
    def _base_state(self, **overrides) -> CaseState:
        defaults = dict(
            case_id="case_1",
            borrower_id="borrower_1",
            extracted_terms=[TermExtraction(field_name="requested_amount", value="50000", confidence=0.95, source_ref="application_form:requested_amount")],
            compliance_flags=[],
            risk_band="Low",
            confidence=0.95,
            contradictions=[],
        )
        defaults.update(overrides)
        return CaseState(**defaults)

    def test_hard_violation_forces_escalate_regardless_of_other_fields(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state(
            compliance_flags=[
                ComplianceFlag(flag_type="policy_violation", description="disqualifying", clause_id="Internal-Policy-9.2", severity="hard_violation")
            ],
            risk_band="Low",
            confidence=0.99,
        )

        result = decide_next_action(state, IntakeType.NEW_APPLICATION)
        assert result.action == DecisionAction.ESCALATE
        assert result.escalation_reason == "hard_policy_violation"

    def test_high_risk_band_forces_escalate(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state(risk_band="High", confidence=0.99)
        result = decide_next_action(state, IntakeType.NEW_APPLICATION)
        assert result.action == DecisionAction.ESCALATE
        assert result.escalation_reason == "high_risk_band"

    def test_low_confidence_forces_escalate(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state(risk_band="Low", confidence=0.5)
        result = decide_next_action(state, IntakeType.NEW_APPLICATION)
        assert result.action == DecisionAction.ESCALATE
        assert result.escalation_reason == "low_confidence"

    def test_unresolved_contradiction_forces_escalate(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state(
            contradictions=[
                ContradictionRecord(
                    field_in_question="loan_purpose",
                    term_extractor_value="working_capital",
                    compliance_checker_finding="real estate purchase",
                    resolved=False,
                )
            ]
        )
        result = decide_next_action(state, IntakeType.NEW_APPLICATION)
        assert result.action == DecisionAction.ESCALATE
        assert result.escalation_reason == "unresolved_contradiction"

    def test_resolved_contradiction_does_not_force_escalate(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state(
            contradictions=[
                ContradictionRecord(
                    field_in_question="loan_purpose",
                    term_extractor_value="working_capital",
                    compliance_checker_finding="resolved on review",
                    resolved=True,
                )
            ]
        )
        result = decide_next_action(state, IntakeType.NEW_APPLICATION)
        assert result.action != DecisionAction.ESCALATE

    def test_low_confidence_extracted_term_requests_retrieve_more(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state(
            extracted_terms=[
                TermExtraction(field_name="requested_amount", value="", confidence=0.2, source_ref=None)
            ]
        )
        result = decide_next_action(state, IntakeType.NEW_APPLICATION)
        assert result.action == DecisionAction.RETRIEVE_MORE

    def test_clean_state_with_invalid_proposed_output_asks_clarification(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state()
        bad_output = {"decision": "maybe"}  # not in goal_state_detector's allowed_decisions

        result = decide_next_action(state, IntakeType.NEW_APPLICATION, proposed_output=bad_output)
        assert result.action == DecisionAction.ASK_CLARIFICATION

    def test_clean_state_with_valid_proposed_output_responds(self):
        from reasoning.decision_engine import decide_next_action

        state = self._base_state()
        good_output = {
            "decision": "approve",
            "risk_band": "Low",
            "confidence": 0.95,
            "compliance_flags": [],
            "cited_evidence": [],
        }

        result = decide_next_action(state, IntakeType.NEW_APPLICATION, proposed_output=good_output)
        assert result.action == DecisionAction.RESPOND


class TestToolCallerSchemaValidation:
    def test_missing_required_input_fails_before_any_network_call(self, monkeypatch):
        from reasoning.schemas import ToolCallRequest
        from reasoning.tool_caller import call_tool

        network_calls = []
        import reasoning.tool_caller as tool_caller_module

        monkeypatch.setattr(
            tool_caller_module,
            "_call_mcp_evidence_server",
            lambda tool_name, inputs: network_calls.append((tool_name, inputs)) or {},
        )

        result = call_tool(ToolCallRequest(tool_name="business_registry_lookup", inputs={"legal_name": "Acme LLC"}))

        assert result.success is False
        assert "missing required inputs" in result.error.lower()
        assert network_calls == []

    def test_valid_inputs_invoke_network_call_and_return_outputs(self, monkeypatch):
        from reasoning.schemas import ToolCallRequest
        from reasoning.tool_caller import call_tool
        import reasoning.tool_caller as tool_caller_module

        monkeypatch.setattr(
            tool_caller_module,
            "_call_mcp_evidence_server",
            lambda tool_name, inputs: {"registered": True},
        )

        result = call_tool(
            ToolCallRequest(tool_name="business_registry_lookup", inputs={"legal_name": "Acme LLC", "state": "CA"})
        )

        assert result.success is True
        assert result.outputs == {"registered": True}

    def test_transport_failure_returns_failed_result_not_exception(self, monkeypatch):
        from reasoning.schemas import ToolCallRequest
        from reasoning.tool_caller import call_tool
        import reasoning.tool_caller as tool_caller_module

        def _raise(*args, **kwargs):
            raise RuntimeError("connection refused")

        monkeypatch.setattr(tool_caller_module, "_call_mcp_evidence_server", _raise)

        result = call_tool(ToolCallRequest(tool_name="credit_bureau_lookup", inputs={"entity_id": "ent_1"}))

        assert result.success is False
        assert "connection refused" in result.error
