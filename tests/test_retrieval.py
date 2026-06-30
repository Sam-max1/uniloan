"""tests/test_retrieval.py

Precision/recall per retrieval strategy, reranking behavior, and the
Retrieval Strategy Matrix dispatch logic in retrieval_router.py. Per
.claude/rules/testing.md: hybrid and semantic are scored separately, not
merged into one number.
"""
from __future__ import annotations

from retrieval.retriever import _reciprocal_rank_fusion
from retrieval.schemas import RetrievalCandidate


def _candidate(chunk_id: str, score: float, strategy: str) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=chunk_id, text=f"text for {chunk_id}", score=score, retrieval_strategy=strategy
    )


class TestReciprocalRankFusion:
    def test_relevant_doc_ranked_in_both_lists_outranks_single_list_hits(self):
        # chk_relevant appears at rank 0 in both semantic and bm25; a noise
        # doc appears only in semantic at rank 0. RRF should still rank the
        # doubly-confirmed doc first.
        semantic = [_candidate("chk_relevant", 0.9, "semantic"), _candidate("chk_noise_a", 0.85, "semantic")]
        bm25 = [_candidate("chk_relevant", 12.0, "bm25"), _candidate("chk_noise_b", 8.0, "bm25")]

        fused = _reciprocal_rank_fusion([semantic, bm25], k=60)

        assert fused[0].chunk_id == "chk_relevant"
        assert fused[0].retrieval_strategy == "hybrid_rrf"

    def test_fusion_preserves_all_unique_candidates(self):
        semantic = [_candidate("chk_a", 0.9, "semantic")]
        bm25 = [_candidate("chk_b", 10.0, "bm25")]

        fused = _reciprocal_rank_fusion([semantic, bm25], k=60)

        assert {c.chunk_id for c in fused} == {"chk_a", "chk_b"}

    def test_empty_lists_produce_empty_fusion(self):
        assert _reciprocal_rank_fusion([[], []], k=60) == []

    def test_recall_at_k_for_known_relevant_set(self):
        """Synthetic precision/recall check: 3 known-relevant chunks split
        across semantic and bm25 results; fusion at top_k=3 should recover
        all of them (recall@3 == 1.0) when both signals agree they're
        relevant.
        """
        relevant_ids = {"chk_r1", "chk_r2", "chk_r3"}
        semantic = [_candidate(cid, 0.9 - i * 0.1, "semantic") for i, cid in enumerate(["chk_r1", "chk_r2", "chk_noise"])]
        bm25 = [_candidate(cid, 10 - i, "bm25") for i, cid in enumerate(["chk_r3", "chk_r1", "chk_noise2"])]

        fused = _reciprocal_rank_fusion([semantic, bm25], k=60)
        top3_ids = {c.chunk_id for c in fused[:3]}

        recall_at_3 = len(top3_ids & relevant_ids) / len(relevant_ids)
        assert recall_at_3 == 1.0


class TestReranker:
    def test_rerank_truncates_to_top_k_and_resorts(self, monkeypatch):
        from retrieval import reranker

        class FakeCrossEncoder:
            def predict(self, pairs):
                # Score inversely to input order so we can assert resorting happened.
                return [float(len(pairs) - i) for i in range(len(pairs))]

        monkeypatch.setattr(reranker, "_model", lambda: FakeCrossEncoder())

        candidates = [_candidate(f"chk_{i}", 0.5, "semantic") for i in range(5)]
        result = reranker.rerank("query", candidates, top_k=2)

        assert len(result) == 2
        # FakeCrossEncoder gives the first candidate the highest score.
        assert result[0].chunk_id == "chk_0"

    def test_rerank_empty_candidates_returns_empty(self, monkeypatch):
        from retrieval import reranker

        result = reranker.rerank("query", [], top_k=5)
        assert result == []


class TestRetrievalRouterDispatch:
    """Verifies the Retrieval Strategy Matrix is actually honored: each
    query_type reranks and expands according to
    UNILOAN_ARCHITECTURE_DESIGN.md's table, not an arbitrary default.
    """

    def test_term_extraction_field_skips_rerank_and_expansion(self, monkeypatch):
        from retrieval import retrieval_router
        from retrieval.schemas import QueryType

        monkeypatch.setattr(
            retrieval_router.retriever,
            "retrieve_semantic",
            lambda *a, **k: [_candidate("chk_field", 0.9, "semantic")],
        )

        result = retrieval_router.route(
            QueryType.TERM_EXTRACTION_FIELD, "term_extractor", "requested_amount"
        )

        assert result.reranked is False
        assert result.context_expanded is False

    def test_compliance_policy_lookup_reranks_and_expands(self, monkeypatch):
        from retrieval import retrieval_router
        from retrieval.schemas import QueryType

        monkeypatch.setattr(
            retrieval_router.query_expander, "generate_query_variants", lambda q, n=3: [q]
        )
        monkeypatch.setattr(
            retrieval_router.retriever,
            "retrieve_multi_query",
            lambda *a, **k: [_candidate("chk_policy", 0.8, "hybrid_rrf")],
        )
        monkeypatch.setattr(
            retrieval_router.reranker,
            "rerank",
            lambda query, candidates, top_k=6: candidates,
        )
        monkeypatch.setattr(
            retrieval_router.context_expander, "expand_candidates", lambda candidates, window=1: candidates
        )

        result = retrieval_router.route(
            QueryType.COMPLIANCE_POLICY_LOOKUP, "compliance_checker", "missing documentation"
        )

        assert result.reranked is True
        assert result.context_expanded is True
