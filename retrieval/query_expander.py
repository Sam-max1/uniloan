"""retrieval/query_expander.py

Generates N query variants for multi-query retrieval. Used when
retrieval_router.py determines a query is ambiguous regulatory phrasing
(e.g. "default" vs "delinquency" vs "charge-off") and broad coverage
matters more than precision on a single phrasing.
"""
from __future__ import annotations

import json
import os

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

_EXPANSION_SYSTEM_PROMPT = """You generate alternate phrasings of a search query for a \
small-business lending compliance and credit-risk knowledge base.

Rules:
- Produce phrasings that a different but equally valid section of policy text might use.
- Do not change the underlying meaning or scope of the query.
- Do not invent regulatory terms that are not real.
- Output ONLY a JSON array of strings, no preamble, no markdown fences.
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_expansion_model(query: str, n: int) -> list[str]:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=_EXPANSION_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Query: {query}\nGenerate {n} variants."}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def generate_query_variants(query: str, n: int = 3) -> list[str]:
    """Returns up to n alternate phrasings, always including the original
    query first (multi-query retrieval merges deduplicated results across
    all variants — the original must always be one of them).
    """
    try:
        variants = _call_expansion_model(query, n)
    except Exception:
        # Persistent expansion failure degrades to single-query retrieval
        # rather than blocking the pipeline — see decision_engine.py's
        # fallback handling in Layer 5.
        return [query]

    deduped = [query] + [v for v in variants if v.strip().lower() != query.strip().lower()]
    return deduped[: n + 1]
