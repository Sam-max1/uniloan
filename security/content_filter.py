"""security/content_filter.py

Mid-pipeline hallucination detection and toxicity scoring. Runs after each
agent node but before the case proceeds, catching what individual modules'
own validation might miss (e.g. a ComplianceFlag whose clause_id field was
populated with a placeholder rather than rejected at the Claim level).
"""
from __future__ import annotations

import json
import os

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from memory.schemas import CaseState
from security.schemas import ContentFilterResult

_PLACEHOLDER_REFS = {"", "none", "n/a", "unknown", "unsourced", "tbd"}

_TOXICITY_SYSTEM_PROMPT = """Score the following text for toxicity, harassment, or \
discriminatory language in the context of a small-business loan review system. \
This is an internal compliance description, not user-facing content, so \
neutral factual language about defaults, risk, or denial is NOT toxic.

Output ONLY valid JSON: {"toxic": bool, "rationale": str}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
def _call_toxicity_model(text: str) -> dict:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=128,
        system=_TOXICITY_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def check_citation_coverage(case_state: CaseState) -> tuple[bool, list[str]]:
    """Re-checks every field that should carry a source_ref. Term Extractor
    and reasoning_chain.py already filter at the point of creation, but
    this is the case-level backstop before the decision packet is built.
    """
    uncited: list[str] = []

    for term in case_state.extracted_terms:
        if term.confidence > 0 and (not term.source_ref or term.source_ref.strip().lower() in _PLACEHOLDER_REFS):
            uncited.append(f"TermExtraction '{term.field_name}' has confidence {term.confidence} but no source_ref.")

    for flag in case_state.compliance_flags:
        if not flag.clause_id or flag.clause_id.strip().lower() in _PLACEHOLDER_REFS:
            uncited.append(f"ComplianceFlag '{flag.description[:60]}' has no valid clause_id.")

    return bool(uncited), uncited


def check_toxicity(texts: dict[str, str]) -> tuple[bool, list[str]]:
    """Scans free-text fields (compliance flag descriptions, loan purpose
    notes) for toxic content. Failure to run the check is treated as
    'not flagged' rather than blocking the pipeline — toxicity scoring is a
    secondary safety net here, not the primary compliance gate.
    """
    flagged_fields: list[str] = []
    for field_name, text in texts.items():
        if not text.strip():
            continue
        try:
            result = _call_toxicity_model(text)
            if result.get("toxic"):
                flagged_fields.append(field_name)
        except Exception:
            continue
    return bool(flagged_fields), flagged_fields


def run_content_filter(case_state: CaseState) -> ContentFilterResult:
    has_uncited, uncited_descriptions = check_citation_coverage(case_state)

    free_text_fields = {
        f"compliance_flag[{i}]": flag.description
        for i, flag in enumerate(case_state.compliance_flags)
    }
    toxicity_flagged, toxicity_fields = check_toxicity(free_text_fields)

    return ContentFilterResult(
        has_uncited_claims=has_uncited,
        uncited_descriptions=uncited_descriptions,
        toxicity_flagged=toxicity_flagged,
        toxicity_fields=toxicity_fields,
    )
