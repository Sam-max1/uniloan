"""reasoning/reasoning_chain.py

Chain-of-thought reasoning over retrieved context, constrained to cite a
source_ref for every factual claim. Per Design Principle 1 (retrieve before
guessing) and Design Principle 6 (rank relevance before reasoning): this
module never sees unranked candidates — retrieval_router.py has already
reranked them before they arrive here.
"""
from __future__ import annotations

import json
import os

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from reasoning.schemas import Claim, ReasoningStepOutput
from retrieval.schemas import RetrievalCandidate

_REASONING_SYSTEM_PROMPT_TEMPLATE = """You are the {agent_name} in UNILOAN, a small-business \
loan review system. {agent_instructions}

You are given retrieved evidence. Every claim you make MUST cite the chunk_id \
or graph reference of the evidence it is grounded in. If you cannot ground a \
claim in the provided evidence, do not make the claim — say what additional \
evidence would be needed instead.

Output ONLY valid JSON matching this schema, no preamble, no markdown fences:
{{
  "claims": [
    {{"text": str, "source_ref": str, "confidence": float}}
  ],
  "summary": str
}}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def _format_evidence(candidates: list[RetrievalCandidate]) -> str:
    lines = []
    for c in candidates:
        lines.append(f"[{c.chunk_id}] ({c.retrieval_strategy}, score={c.score:.3f}) {c.text}")
    return "\n".join(lines) if lines else "(no evidence retrieved)"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_reasoning_model(system_prompt: str, user_content: str) -> dict:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": user_content}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def run_reasoning_chain(
    agent_name: str,
    agent_instructions: str,
    task_description: str,
    evidence: list[RetrievalCandidate],
) -> ReasoningStepOutput:
    """Runs one agent's reasoning pass over its retrieved evidence.

    Claims that fail source_ref validation (Claim's field_validator) are
    dropped, not silently coerced — a claim without real grounding is worse
    than no claim, per Design Principle 1.
    """
    system_prompt = _REASONING_SYSTEM_PROMPT_TEMPLATE.format(
        agent_name=agent_name, agent_instructions=agent_instructions
    )
    user_content = f"Task: {task_description}\n\nRetrieved evidence:\n{_format_evidence(evidence)}"

    try:
        parsed = _call_reasoning_model(system_prompt, user_content)
    except Exception as exc:
        return ReasoningStepOutput(
            agent=agent_name,
            claims=[],
            rejected_claim_count=0,
            raw_summary=f"Reasoning call failed: {exc}",
        )

    valid_claims: list[Claim] = []
    rejected = 0
    for raw_claim in parsed.get("claims", []):
        try:
            valid_claims.append(Claim(**raw_claim))
        except Exception:
            rejected += 1

    return ReasoningStepOutput(
        agent=agent_name,
        claims=valid_claims,
        rejected_claim_count=rejected,
        raw_summary=parsed.get("summary", ""),
    )
