"""tests/test_reflection.py

Learning extraction correctness and memory_updater's enforcement that every
write routes through memory_manager — never directly to episodic_memory or
long_term_memory.
"""
from __future__ import annotations

from datetime import datetime

from memory.schemas import CaseState, OverrideRecord
from reflection.schemas import EvalCaseResult, GoldenCaseCategory


class TestLearningExtractor:
    def test_learning_from_override_captures_correction(self, sample_case_state):
        from reflection.learning_extractor import learning_from_override

        override = OverrideRecord(
            override_id="override_1",
            case_id=sample_case_state.case_id,
            overriding_role="compliance_officer",
            original_decision="approve",
            corrected_decision="deny",
            reason="Borrower had an undisclosed prior default.",
            timestamp=datetime.utcnow(),
        )

        learning = learning_from_override(override, sample_case_state)

        assert learning.source == "human_override"
        assert learning.target_tier == "episodic"
        assert learning.confidence == 1.0
        assert "undisclosed prior default" in learning.description

    def test_failure_pattern_clusters_below_min_size_are_skipped(self, monkeypatch):
        from reflection import learning_extractor

        call_count = {"n": 0}

        def _fake_call(failure_reasons):
            call_count["n"] += 1
            return {"shares_root_cause": True, "affected_agent": "compliance_checker", "root_cause_hypothesis": "x"}

        monkeypatch.setattr(learning_extractor, "_call_pattern_model", _fake_call)

        single_failure = [
            EvalCaseResult(case_id="c1", category=GoldenCaseCategory.EDGE, passed=False, actual_decision="deny", failure_reason="x")
        ]

        patterns = learning_extractor.extract_failure_patterns(single_failure, min_cluster_size=2)

        assert patterns == []
        assert call_count["n"] == 0  # never even calls the model for a too-small cluster

    def test_failure_pattern_cluster_meeting_min_size_produces_pattern(self, monkeypatch):
        from reflection import learning_extractor

        monkeypatch.setattr(
            learning_extractor,
            "_call_pattern_model",
            lambda reasons: {
                "shares_root_cause": True,
                "affected_agent": "compliance_checker",
                "root_cause_hypothesis": "jurisdiction filter applied incorrectly",
            },
        )

        failures = [
            EvalCaseResult(case_id=f"c{i}", category=GoldenCaseCategory.EDGE, passed=False, actual_decision="deny", failure_reason="jurisdiction mismatch")
            for i in range(3)
        ]

        patterns = learning_extractor.extract_failure_patterns(failures, min_cluster_size=2)

        assert len(patterns) == 1
        assert patterns[0].affected_agent == "compliance_checker"
        assert len(patterns[0].example_case_ids) == 3

    def test_model_disagreeing_on_shared_root_cause_produces_no_pattern(self, monkeypatch):
        from reflection import learning_extractor

        monkeypatch.setattr(
            learning_extractor,
            "_call_pattern_model",
            lambda reasons: {"shares_root_cause": False, "affected_agent": "unknown", "root_cause_hypothesis": ""},
        )

        failures = [
            EvalCaseResult(case_id=f"c{i}", category=GoldenCaseCategory.EDGE, passed=False, actual_decision="deny", failure_reason="unrelated reasons")
            for i in range(3)
        ]

        patterns = learning_extractor.extract_failure_patterns(failures, min_cluster_size=2)
        assert patterns == []


class TestMemoryUpdaterRoutesThroughMemoryManager:
    def test_write_learning_calls_memory_manager_not_episodic_directly(self, monkeypatch, sample_case_state):
        from memory import memory_manager
        from memory.schemas import LearningRecord
        from reflection import memory_updater

        calls = []
        monkeypatch.setattr(memory_manager, "write_learning", lambda role, learning: calls.append((role, learning)))

        learning = LearningRecord(
            learning_id="learn_1", case_id=sample_case_state.case_id, source="human_override",
            description="test", target_tier="episodic", confidence=1.0,
        )
        memory_updater.write_learning(learning)

        assert len(calls) == 1
        assert calls[0][0] == "reflection_loop"

    def test_propose_entity_correction_includes_current_case_in_corroboration(self, monkeypatch):
        from memory import memory_manager
        from reflection import memory_updater

        captured = {}

        def _fake_promote(**kwargs):
            captured.update(kwargs)
            return {"promoted_entities": 0, "promoted_relationships": 0, "rejected": 0}

        monkeypatch.setattr(memory_manager, "promote", _fake_promote)

        memory_updater.propose_entity_correction(
            case_id="case_current",
            corrected_entities=[],
            corrected_relationships=[],
            approver_role="compliance_officer",
            corroborating_case_ids=["case_other_1"],
        )

        assert captured["corroborating_case_count"] == 2  # case_current + case_other_1

    def test_find_corroborating_cases_groups_by_shared_description(self):
        from memory.schemas import LearningRecord
        from reflection.memory_updater import find_corroborating_cases

        learnings = [
            LearningRecord(learning_id="l1", case_id="c1", source="human_override", description="guarantor entity misidentified ein mismatch", target_tier="episodic", confidence=1.0),
            LearningRecord(learning_id="l2", case_id="c2", source="human_override", description="guarantor entity misidentified ein mismatch", target_tier="episodic", confidence=1.0),
            LearningRecord(learning_id="l3", case_id="c3", source="human_override", description="completely unrelated correction about term length", target_tier="episodic", confidence=1.0),
        ]

        groups = find_corroborating_cases(learnings)

        matched_case_lists = [v for v in groups.values() if set(v) == {"c1", "c2"}]
        assert len(matched_case_lists) == 1


class TestOutcomeEvaluatorOnlineMode:
    def test_no_override_returns_none(self, monkeypatch):
        from memory import episodic_memory
        from reflection.outcome_evaluator import evaluate_online

        monkeypatch.setattr(episodic_memory, "episodic_read_overrides_by_case", lambda case_id: [])

        assert evaluate_online("case_no_override") is None

    def test_override_agreeing_with_decision_marks_correct(self, monkeypatch):
        from memory import episodic_memory
        from memory.schemas import EpisodicCaseSummary
        from reflection.outcome_evaluator import evaluate_online

        override = OverrideRecord(
            override_id="o1", case_id="case_1", overriding_role="compliance_officer",
            original_decision="approve", corrected_decision="approve", reason="confirmed correct",
        )
        summary = EpisodicCaseSummary(
            case_id="case_1", borrower_id="b1", decision="approve", risk_band="Low",
            confidence=0.9, compliance_flag_count=0, contradiction_count=0,
        )

        monkeypatch.setattr(episodic_memory, "episodic_read_overrides_by_case", lambda case_id: [override])
        monkeypatch.setattr(episodic_memory, "episodic_read_by_case", lambda case_id: summary)

        verdict = evaluate_online("case_1")

        assert verdict is not None
        assert verdict.correct_decision is True

    def test_override_disagreeing_with_decision_marks_incorrect(self, monkeypatch):
        from memory import episodic_memory
        from memory.schemas import EpisodicCaseSummary
        from reflection.outcome_evaluator import evaluate_online

        override = OverrideRecord(
            override_id="o1", case_id="case_1", overriding_role="compliance_officer",
            original_decision="approve", corrected_decision="deny", reason="found prior default",
        )
        summary = EpisodicCaseSummary(
            case_id="case_1", borrower_id="b1", decision="approve", risk_band="Low",
            confidence=0.9, compliance_flag_count=0, contradiction_count=0,
        )

        monkeypatch.setattr(episodic_memory, "episodic_read_overrides_by_case", lambda case_id: [override])
        monkeypatch.setattr(episodic_memory, "episodic_read_by_case", lambda case_id: summary)

        verdict = evaluate_online("case_1")

        assert verdict is not None
        assert verdict.correct_decision is False
