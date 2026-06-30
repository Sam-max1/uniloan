"""reflection/learning_extractor.py

Identifies reusable failure patterns across golden-eval results, and turns
individual human overrides into LearningRecords. Per Design Principle 3
(store only what is useful), a single failing case does not automatically
become a pattern — extract_failure_patterns groups by shared
characteristics before naming something a pattern.
"""
from __future__ import annotations

import json
import os
import uuid
from collections import defaultdict

from anthropic import Anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from memory.schemas import CaseState, LearningRecord, OverrideRecord
from reflection.schemas import EvalCaseResult, FailurePattern

_PATTERN_SYSTEM_PROMPT = """You are reviewing a cluster of failing test cases from a \
small-business loan review system's evaluation run. All cases in this cluster \
share the same category and a similar failure reason. Identify whether they \
share a single root cause, and which agent (term_extractor, compliance_checker, \
credit_risk_scorer, review_synthesizer) is most likely responsible.

Output ONLY valid JSON:
{"shares_root_cause": bool, "affected_agent": str, "root_cause_hypothesis": str}
"""


def _client() -> Anthropic:
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _call_pattern_model(failure_reasons: list[str]) -> dict:
    client = _client()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system=_PATTERN_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": "\n".join(failure_reasons)}],
    )
    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


def extract_failure_patterns(
    eval_results: list[EvalCaseResult], min_cluster_size: int = 2
) -> list[FailurePattern]:
    """Clusters failures by category, then asks whether each cluster shares
    a root cause. Clusters smaller than min_cluster_size are reported
    individually for manual triage rather than forced into a pattern.
    """
    failures = [r for r in eval_results if not r.passed]
    by_category: dict[str, list[EvalCaseResult]] = defaultdict(list)
    for failure in failures:
        by_category[failure.category.value].append(failure)

    patterns: list[FailurePattern] = []
    for category, cluster in by_category.items():
        if len(cluster) < min_cluster_size:
            continue

        failure_reasons = [r.failure_reason or "(no reason captured)" for r in cluster]
        try:
            parsed = _call_pattern_model(failure_reasons)
        except Exception:
            continue

        if not parsed.get("shares_root_cause"):
            continue

        patterns.append(
            FailurePattern(
                pattern_id=f"pattern_{uuid.uuid4().hex[:10]}",
                description=f"Cluster of {len(cluster)} failures in category '{category}'.",
                affected_agent=parsed.get("affected_agent", "unknown"),
                example_case_ids=[r.case_id for r in cluster],
                root_cause_hypothesis=parsed.get("root_cause_hypothesis", ""),
            )
        )

    return patterns


def learning_from_override(override: OverrideRecord, case_state: CaseState) -> LearningRecord:
    """Converts a human correction into an episodic LearningRecord. Target
    tier is always 'episodic' here — promotion to long_term memory (for a
    confirmed, corroborated entity/relationship correction) is a separate,
    more conservative path handled by memory_updater.propose_entity_
    correction, gated through memory_manager.promote's corroboration
    requirement.
    """
    return LearningRecord(
        learning_id=f"learn_{uuid.uuid4().hex[:10]}",
        case_id=override.case_id,
        source="human_override",
        description=(
            f"{override.overriding_role} corrected decision from "
            f"'{override.original_decision}' to '{override.corrected_decision}'. "
            f"Reason: {override.reason}"
        ),
        target_tier="episodic",
        confidence=1.0,
    )


def learning_from_failure_pattern(pattern: FailurePattern) -> LearningRecord:
    return LearningRecord(
        learning_id=f"learn_{uuid.uuid4().hex[:10]}",
        case_id=pattern.example_case_ids[0] if pattern.example_case_ids else "unknown",
        source="golden_eval",
        description=(
            f"Failure pattern affecting {pattern.affected_agent}: "
            f"{pattern.root_cause_hypothesis} (examples: {pattern.example_case_ids})"
        ),
        target_tier="episodic",
        confidence=0.7,
    )
