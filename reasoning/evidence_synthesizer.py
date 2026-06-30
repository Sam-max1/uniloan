"""reasoning/evidence_synthesizer.py

Merges evidence from Term Extractor, Compliance Checker, and Credit Risk
Scorer; detects contradictions between them; generates counterfactual
explanations as perturbations of already-cited evidence only (never free
generation — see UNILOAN_ARCHITECTURE_DESIGN.md hallucination risk profile,
which calls this exact surface out as highest-risk for ungrounded output).
"""
from __future__ import annotations

import json
import os

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from memory.schemas import CaseState, ContradictionRecord
from reasoning.schemas import Claim, CounterfactualExplanation

_CONTRADICTION_CHECK_SYSTEM_PROMPT = """You compare a stated loan purpose against \
compliance findings for a small-business loan application and identify any \
direct contradiction (not just a difference in phrasing).

Output ONLY valid JSON: {"contradicts": bool, "explanation": str}
"""

_COUNTERFACTUAL_SYSTEM_PROMPT = """You generate counterfactual explanations for a \
loan decision, using ONLY the cited evidence provided. Each counterfactual must \
perturb one already-cited fact (e.g. a different amount, a missing document \
that was actually missing) and state the resulting hypothetical outcome. Do \
NOT introduce any fact, field, or value not present in the cited evidence.

Output ONLY valid JSON array, no preamble:
[
  {"perturbed_field": str, "original_value": str, "hypothetical_value": str,
   "hypothetical_outcome": str, "grounded_in_source_ref": str}
]
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_model(system_prompt: str, user_content: str, max_tokens: int) -> str:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_content}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    return raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()


def merge_claims(*claim_lists: list[Claim]) -> list[Claim]:
    """Deduplicates by (text, source_ref) pair across agents' claim lists."""
    seen: set[tuple[str, str]] = set()
    merged: list[Claim] = []
    for claims in claim_lists:
        for claim in claims:
            key = (claim.text.strip().lower(), claim.source_ref)
            if key not in seen:
                seen.add(key)
                merged.append(claim)
    return merged


def detect_purpose_contradiction(
    stated_purpose: str, compliance_findings: list[str]
) -> ContradictionRecord | None:
    """Checks Term Extractor's stated loan purpose against Compliance
    Checker's document-derived findings. Returns None if no contradiction
    is detected — most cases will not produce a ContradictionRecord.
    """
    if not stated_purpose or not compliance_findings:
        return None

    findings_text = "\n".join(compliance_findings)
    try:
        cleaned = _call_model(
            _CONTRADICTION_CHECK_SYSTEM_PROMPT,
            f"Stated purpose: {stated_purpose}\n\nCompliance findings:\n{findings_text}",
            max_tokens=256,
        )
        parsed = json.loads(cleaned)
    except Exception:
        # A failed contradiction check is not the same as "no contradiction"
        # — surface it as an unresolved one so it forces escalation rather
        # than silently passing.
        return ContradictionRecord(
            field_in_question="loan_purpose",
            term_extractor_value=stated_purpose,
            compliance_checker_finding=findings_text[:200],
            resolved=False,
            resolution="Contradiction check failed to run; flagged for manual review.",
        )

    if not parsed.get("contradicts"):
        return None

    return ContradictionRecord(
        field_in_question="loan_purpose",
        term_extractor_value=stated_purpose,
        compliance_checker_finding=parsed.get("explanation", findings_text[:200]),
        resolved=False,
    )


def generate_counterfactuals(
    cited_evidence: list[Claim], max_counterfactuals: int = 3
) -> list[CounterfactualExplanation]:
    """Generates counterfactuals strictly from already-cited evidence. If
    the model output references a source_ref not present in cited_evidence,
    the counterfactual is dropped — this is the enforcement boundary that
    keeps this feature from becoming free generation.
    """
    if not cited_evidence:
        return []

    valid_refs = {c.source_ref for c in cited_evidence}
    evidence_text = "\n".join(f"[{c.source_ref}] {c.text}" for c in cited_evidence)

    try:
        cleaned = _call_model(
            _COUNTERFACTUAL_SYSTEM_PROMPT,
            f"Cited evidence:\n{evidence_text}\n\nGenerate up to {max_counterfactuals} counterfactuals.",
            max_tokens=1024,
        )
        raw_list = json.loads(cleaned)
        if not isinstance(raw_list, list):
            # A malformed (non-array) response is a failed generation, not
            # a crash — same fail-safe posture as every other model call in
            # this module.
            return []
    except Exception:
        return []

    counterfactuals: list[CounterfactualExplanation] = []
    for raw in raw_list[:max_counterfactuals]:
        if raw.get("grounded_in_source_ref") not in valid_refs:
            continue
        try:
            counterfactuals.append(CounterfactualExplanation(**raw))
        except Exception:
            continue
    return counterfactuals


def synthesize(case_state: CaseState) -> tuple[list[Claim], list[ContradictionRecord], list[CounterfactualExplanation]]:
    """Full synthesis pass run by Review Synthesizer: merge, contradiction-
    check, counterfactual-generate.
    """
    term_extraction_claims = [
        Claim(text=f"{t.field_name}: {t.value}", source_ref=t.source_ref or "unsourced", confidence=t.confidence)
        for t in case_state.extracted_terms
        if t.source_ref
    ]
    compliance_claims = [
        Claim(text=f.description, source_ref=f.clause_id, confidence=1.0)
        for f in case_state.compliance_flags
    ]

    merged = merge_claims(term_extraction_claims, compliance_claims)

    stated_purpose = next(
        (t.value for t in case_state.extracted_terms if t.field_name == "loan_purpose_category"),
        None,
    )
    compliance_finding_texts = [f.description for f in case_state.compliance_flags]
    new_contradiction = (
        detect_purpose_contradiction(stated_purpose, compliance_finding_texts)
        if stated_purpose
        else None
    )

    all_contradictions = list(case_state.contradictions)
    if new_contradiction:
        all_contradictions.append(new_contradiction)

    counterfactuals = generate_counterfactuals(merged)

    return merged, all_contradictions, counterfactuals
