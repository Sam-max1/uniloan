"""tests/test_memory.py

Working memory scope/eviction, episodic write/read, and the Memory
Manager's promote/evict/summarize/route gates. Per .claude/rules/testing.md:
the long-term promotion gate must FAIL without Compliance Officer approval,
not just succeed with it.
"""
from __future__ import annotations

import pytest

from knowledge.schemas import ChunkMetadata, Entity, Relationship, SourceType
from memory.schemas import CaseState, CaseStatus


class TestWorkingMemory:
    def test_write_then_read_round_trips(self, fake_redis, sample_case_state):
        from memory import working_memory

        working_memory.working_write(sample_case_state)
        result = working_memory.working_read(sample_case_state.case_id)

        assert result is not None
        assert result.case_id == sample_case_state.case_id
        assert result.borrower_id == sample_case_state.borrower_id

    def test_read_missing_case_returns_none(self, fake_redis):
        from memory import working_memory

        assert working_memory.working_read("case_does_not_exist") is None

    def test_mark_decided_sets_ttl(self, fake_redis, sample_case_state):
        from memory import working_memory

        working_memory.working_write(sample_case_state)
        working_memory.working_mark_decided(sample_case_state.case_id)

        key = f"uniloan:working:{sample_case_state.case_id}"
        assert key in fake_redis._ttls

    def test_mark_decided_missing_case_raises(self, fake_redis):
        from memory import working_memory

        with pytest.raises(ValueError):
            working_memory.working_mark_decided("case_does_not_exist")

    def test_evict_deletes_key(self, fake_redis, sample_case_state):
        from memory import working_memory

        working_memory.working_write(sample_case_state)
        assert working_memory.working_evict(sample_case_state.case_id) is True
        assert working_memory.working_read(sample_case_state.case_id) is None

    def test_publish_event_records_message(self, fake_redis, sample_case_state):
        from memory import working_memory
        from memory.schemas import SSEEvent

        working_memory.working_publish_event(
            sample_case_state.case_id,
            SSEEvent(event_type="node_completed", agent="term_extractor", payload={}),
        )
        assert len(fake_redis._published) == 1


class TestMemoryManagerSummarizeAndEvict:
    def test_summarize_rejects_non_terminal_case(self, sample_case_state):
        from memory import memory_manager

        with pytest.raises(ValueError):
            memory_manager.summarize(sample_case_state)

    def test_summarize_rejects_missing_risk_band(self, sample_case_state):
        from memory import memory_manager

        terminal_but_unscored = sample_case_state.model_copy(update={"status": CaseStatus.DECIDED})
        with pytest.raises(ValueError):
            memory_manager.summarize(terminal_but_unscored)

    def test_summarize_writes_episodic_record(self, monkeypatch, sample_case_state):
        from memory import episodic_memory, memory_manager

        written = {}
        monkeypatch.setattr(episodic_memory, "episodic_write_case", lambda summary: written.update(summary=summary))

        decided_state = sample_case_state.model_copy(
            update={"status": CaseStatus.DECIDED, "decision": "approve", "risk_band": "Low", "confidence": 0.9}
        )
        result = memory_manager.summarize(decided_state)

        assert "summary" in written
        assert result.decision == "approve"
        assert result.risk_band == "Low"

    def test_evict_refuses_silently_losing_unsummarized_in_progress_case(self, monkeypatch):
        from memory import episodic_memory, memory_manager, working_memory

        monkeypatch.setattr(episodic_memory, "episodic_read_by_case", lambda case_id: None)
        monkeypatch.setattr(working_memory, "working_read", lambda case_id: None)

        evicted_calls = []
        monkeypatch.setattr(working_memory, "working_evict", lambda case_id: evicted_calls.append(case_id) or True)

        result = memory_manager.evict("case_with_nothing_on_record")

        assert result is False
        assert evicted_calls == []

    def test_evict_summarizes_before_evicting_when_only_working_memory_exists(
        self, monkeypatch, sample_case_state
    ):
        from memory import episodic_memory, memory_manager, working_memory

        decided_state = sample_case_state.model_copy(
            update={"status": CaseStatus.DECIDED, "decision": "approve", "risk_band": "Low", "confidence": 0.9}
        )

        monkeypatch.setattr(episodic_memory, "episodic_read_by_case", lambda case_id: None)
        monkeypatch.setattr(working_memory, "working_read", lambda case_id: decided_state)

        summarize_calls = []
        monkeypatch.setattr(memory_manager, "summarize", lambda state: summarize_calls.append(state.case_id))
        monkeypatch.setattr(working_memory, "working_evict", lambda case_id: True)

        result = memory_manager.evict(decided_state.case_id)

        assert result is True
        assert summarize_calls == [decided_state.case_id]


class TestMemoryManagerPromote:
    def _entity(self, confidence: float = 0.9) -> Entity:
        return Entity(
            entity_id="ent_test_1",
            entity_type="Guarantor",
            name="Jane Doe",
            attributes={"ein": "12-3456789"},
            source_chunk_id="chk_app_field",
            confidence=confidence,
        )

    def test_promote_rejects_wrong_approver_role(self, monkeypatch):
        from memory import memory_manager

        with pytest.raises(memory_manager.MemoryAccessDeniedError):
            memory_manager.promote(
                case_id="case_1",
                candidate_entities=[self._entity()],
                candidate_relationships=[],
                approver_role="underwriter",
                corroborating_case_count=2,
            )

    def test_promote_rejects_insufficient_corroboration(self, monkeypatch):
        from memory import memory_manager

        result = memory_manager.promote(
            case_id="case_1",
            candidate_entities=[self._entity()],
            candidate_relationships=[],
            approver_role="compliance_officer",
            corroborating_case_count=1,
        )

        assert result["promoted_entities"] == 0
        assert result["rejected"] == 1

    def test_promote_filters_low_confidence_entities(self, monkeypatch):
        from memory import long_term_memory, memory_manager

        monkeypatch.setattr(long_term_memory, "ltm_query_graph", lambda cypher, params: [])
        write_calls = []
        monkeypatch.setattr(
            long_term_memory, "ltm_write_entities", lambda entities, rels: write_calls.append((entities, rels))
        )

        low_confidence_entity = self._entity(confidence=0.5)  # below entity_graph_config.yaml's 0.85 gate

        result = memory_manager.promote(
            case_id="case_1",
            candidate_entities=[low_confidence_entity],
            candidate_relationships=[],
            approver_role="compliance_officer",
            corroborating_case_count=2,
        )

        assert result["promoted_entities"] == 0
        assert write_calls == []

    def test_promote_writes_eligible_entities_above_threshold(self, monkeypatch):
        from memory import long_term_memory, memory_manager

        monkeypatch.setattr(long_term_memory, "ltm_query_graph", lambda cypher, params: [])
        write_calls = []
        monkeypatch.setattr(
            long_term_memory, "ltm_write_entities", lambda entities, rels: write_calls.append((entities, rels))
        )

        result = memory_manager.promote(
            case_id="case_1",
            candidate_entities=[self._entity(confidence=0.95)],
            candidate_relationships=[],
            approver_role="compliance_officer",
            corroborating_case_count=2,
        )

        assert result["promoted_entities"] == 1
        assert len(write_calls) == 1


class TestMemoryManagerAccessControl:
    def test_term_extractor_denied_policy_vector_access(self):
        from memory import memory_manager

        with pytest.raises(memory_manager.MemoryAccessDeniedError):
            memory_manager.route_policy_query("term_extractor", query_vector=[0.1, 0.2])

    def test_compliance_checker_allowed_policy_vector_access(self, monkeypatch):
        from memory import long_term_memory, memory_manager

        monkeypatch.setattr(long_term_memory, "ltm_query_policy_vectors", lambda query_vector, **kwargs: [{"chunk_id": "chk_1"}])

        result = memory_manager.route_policy_query("compliance_checker", query_vector=[0.1, 0.2])
        assert result == [{"chunk_id": "chk_1"}]

    def test_compliance_checker_denied_graph_access(self):
        from memory import memory_manager

        with pytest.raises(memory_manager.MemoryAccessDeniedError):
            memory_manager.route_graph_query("compliance_checker", borrower_entity_id="ent_1")

    def test_credit_risk_scorer_allowed_graph_access(self, monkeypatch):
        from memory import long_term_memory, memory_manager

        monkeypatch.setattr(long_term_memory, "ltm_query_borrower_graph", lambda entity_id: [{"name": "neighbor"}])

        result = memory_manager.route_graph_query("credit_risk_scorer", borrower_entity_id="ent_1")
        assert result == [{"name": "neighbor"}]
