"""retrieval/retriever.py

Unified retrieval interface. Abstracts over strategy type so
retrieval_router.py can request "semantic" or "hybrid" without knowing
about embedding models, BM25 corpus management, or Qdrant directly — all
of that is routed through memory_manager.py per the access-control rules
in .claude/rules/memory-policy.md.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import voyageai
import yaml
from rank_bm25 import BM25Okapi
from tenacity import retry, stop_after_attempt, wait_exponential

from memory import memory_manager
from retrieval.schemas import RetrievalCandidate

_POLICY_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "index_config" / "policy_index.yaml"
)

_BM25_REFRESH_INTERVAL_SECONDS = 900  # 15 min — policy corpus is read-mostly


def _load_policy_config() -> dict:
    with open(_POLICY_CONFIG_PATH) as f:
        return yaml.safe_load(f)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _embed_query(text: str, model: str) -> list[float]:
    client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
    result = client.embed([text], model=model, input_type="query")
    return result.embeddings[0]


class _BM25Index:
    """In-memory BM25 index over the full policy corpus, lazily built and
    periodically refreshed. Singleton — rebuilding per request would make
    hybrid search far slower than semantic-only search, defeating the
    point of offering it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._texts: list[str] = []
        self._payloads: list[dict] = []
        self._built_at: float = 0.0

    def _build(self) -> None:
        points = memory_manager.route_policy_corpus_scroll("retrieval_layer")
        self._chunk_ids = [p["chunk_id"] for p in points]
        self._texts = [p["text"] for p in points]
        self._payloads = points
        tokenized = [t.lower().split() for t in self._texts]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._built_at = time.time()

    def ensure_fresh(self) -> None:
        with self._lock:
            if self._bm25 is None or (time.time() - self._built_at) > _BM25_REFRESH_INTERVAL_SECONDS:
                self._build()

    def search(self, query: str, top_k: int) -> list[RetrievalCandidate]:
        self.ensure_fresh()
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            RetrievalCandidate(
                chunk_id=self._chunk_ids[i],
                text=self._texts[i],
                score=float(scores[i]),
                metadata={k: v for k, v in self._payloads[i].items() if k not in ("chunk_id", "text")},
                retrieval_strategy="bm25",
            )
            for i in ranked_indices
            if scores[i] > 0
        ]


_bm25_index = _BM25Index()


def retrieve_semantic(
    requesting_agent: str,
    query_text: str,
    top_k: int = 25,
    jurisdiction: str | None = None,
    product_type: str | None = None,
) -> list[RetrievalCandidate]:
    config = _load_policy_config()
    query_vector = _embed_query(query_text, config["embedding_model"])
    raw_hits = memory_manager.route_policy_query(
        requesting_agent,
        query_vector=query_vector,
        top_k=top_k,
        jurisdiction=jurisdiction,
        product_type=product_type,
    )
    return [
        RetrievalCandidate(
            chunk_id=h["chunk_id"],
            text=h["text"],
            score=h["score"],
            metadata={k: v for k, v in h.items() if k not in ("chunk_id", "text", "score")},
            retrieval_strategy="semantic",
        )
        for h in raw_hits
    ]


def _reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalCandidate]], k: int
) -> list[RetrievalCandidate]:
    """Standard RRF: score(d) = sum(1 / (k + rank(d))) across all lists a
    candidate appears in. k is read from policy_index.yaml's rrf_k.
    """
    fused_scores: dict[str, float] = {}
    fused_candidates: dict[str, RetrievalCandidate] = {}
    for ranked_list in ranked_lists:
        for rank, candidate in enumerate(ranked_list):
            fused_scores[candidate.chunk_id] = fused_scores.get(candidate.chunk_id, 0.0) + 1.0 / (
                k + rank + 1
            )
            if candidate.chunk_id not in fused_candidates:
                fused_candidates[candidate.chunk_id] = candidate

    ordered_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)
    return [
        fused_candidates[cid].model_copy(
            update={"score": fused_scores[cid], "retrieval_strategy": "hybrid_rrf"}
        )
        for cid in ordered_ids
    ]


def retrieve_hybrid(
    requesting_agent: str,
    query_text: str,
    top_k: int = 25,
    jurisdiction: str | None = None,
    product_type: str | None = None,
) -> list[RetrievalCandidate]:
    """Hybrid search: BM25 + semantic, fused with Reciprocal Rank Fusion.
    Mandatory for compliance policy lookup per the Retrieval Strategy
    Matrix — exact statutory phrasing is under-retrieved by embeddings
    alone.
    """
    config = _load_policy_config()
    semantic_results = retrieve_semantic(
        requesting_agent, query_text, top_k=top_k, jurisdiction=jurisdiction, product_type=product_type
    )
    bm25_results = _bm25_index.search(query_text, top_k=top_k)

    # Jurisdiction/product filters were applied server-side for semantic
    # results; apply the same filters client-side to the BM25 results so
    # the fused list doesn't leak out-of-scope chunks back in.
    if jurisdiction:
        bm25_results = [c for c in bm25_results if c.metadata.get("jurisdiction") == jurisdiction]
    if product_type:
        bm25_results = [
            c for c in bm25_results if c.metadata.get("product_type") in (None, product_type)
        ]

    return _reciprocal_rank_fusion(
        [semantic_results, bm25_results], k=config["hybrid_search"]["rrf_k"]
    )


def retrieve_multi_query(
    requesting_agent: str,
    queries: list[str],
    strategy: str = "hybrid",
    top_k_per_query: int = 15,
    **filters,
) -> list[RetrievalCandidate]:
    """Runs each query variant through the given strategy and merges,
    deduplicating by chunk_id and keeping the best score seen for each.
    """
    strategy_fn = retrieve_hybrid if strategy == "hybrid" else retrieve_semantic
    merged: dict[str, RetrievalCandidate] = {}
    for query in queries:
        for candidate in strategy_fn(requesting_agent, query, top_k=top_k_per_query, **filters):
            existing = merged.get(candidate.chunk_id)
            if existing is None or candidate.score > existing.score:
                merged[candidate.chunk_id] = candidate
    return sorted(merged.values(), key=lambda c: c.score, reverse=True)
