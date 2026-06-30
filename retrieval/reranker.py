"""retrieval/reranker.py

Cross-encoder reranking. Per Design Principle 6 (rank relevance before
reasoning), every retrieval path except term_extraction_field (exact field
lookup has no relevance ambiguity to rank) passes through this module
before reasoning_chain.py ever sees the candidates.
"""
from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from retrieval.schemas import RetrievalCandidate

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _model() -> CrossEncoder:
    # Loaded once per process and cached — re-instantiating a cross-encoder
    # per call would dominate retrieval latency.
    return CrossEncoder(_MODEL_NAME)


def rerank(
    query: str, candidates: list[RetrievalCandidate], top_k: int = 6
) -> list[RetrievalCandidate]:
    """Scores each candidate against the query and returns the top_k,
    re-sorted by cross-encoder score. Does not mutate the original score
    field used by the upstream retrieval strategy — adds a new ranking on
    top, so the strategy-level score remains inspectable for debugging.
    """
    if not candidates:
        return []

    pairs = [(query, c.text) for c in candidates]
    scores = _model().predict(pairs)

    ranked = sorted(
        zip(candidates, scores), key=lambda pair: pair[1], reverse=True
    )
    reranked_candidates = []
    for candidate, score in ranked[:top_k]:
        reranked_candidates.append(
            candidate.model_copy(update={"score": float(score)})
        )
    return reranked_candidates


def llm_judge_rerank_fallback(
    query: str, candidates: list[RetrievalCandidate], top_k: int = 6
) -> list[RetrievalCandidate]:
    """Fallback path if the cross-encoder model fails to load (e.g. cold
    container without the model cached). Not used by default — the
    cross-encoder is preferred for latency and determinism. Kept narrow in
    scope: an LLM-as-judge rerank over many candidates is expensive and
    should not be the default hot path.
    """
    import json
    import os

    from anthropic import Anthropic

    if not candidates:
        return []

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    numbered = "\n".join(f"[{i}] {c.text[:300]}" for i, c in enumerate(candidates))
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        system=(
            "Rank the numbered passages by relevance to the query. "
            "Output ONLY a JSON array of indices, most relevant first, no preamble."
        ),
        messages=[{"role": "user", "content": f"Query: {query}\n\nPassages:\n{numbered}"}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    order = json.loads(cleaned)
    return [candidates[i] for i in order[:top_k] if i < len(candidates)]
