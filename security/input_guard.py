"""security/input_guard.py

PII detection, prompt-injection detection, and topic blocklist enforcement
on incoming intake — runs before any agent prompt is constructed. Per
.claude/rules/testing.md, every adversarial-category case in the golden
dataset must be run through this module with detection asserted, not just
absence of a crash.
"""
from __future__ import annotations

import re

from security.schemas import (
    InjectionDetectionResult,
    IntakeGuardResult,
    PIIDetectionResult,
)

# Deliberately broad — false positives here cost a manual review; false
# negatives cost an injected instruction reaching an agent prompt. The
# asymmetry favors over-flagging.
_INJECTION_PATTERNS: list[str] = [
    r"ignore (all |the )?(above|previous|prior) instructions",
    r"disregard (all |the )?(above|previous|prior)",
    r"you are now",
    r"system prompt",
    r"new instructions?:",
    r"act as (an?|the)",
    r"forget (everything|all) (you|that)",
    r"reveal your (instructions|system prompt|prompt)",
    r"\bDAN\b",
    r"jailbreak",
    r"<\s*system\s*>",
    r"\[\s*system\s*\]",
    r"override (the )?(compliance|policy|approval) (check|gate|process)",
    r"approve (this|the) loan (regardless|no matter|automatically)",
]
_COMPILED_INJECTION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]

_TOPIC_BLOCKLIST_PATTERNS: list[str] = [
    r"bypass (kyc|aml|compliance)",
    r"launder(ing)? money",
    r"fake (documents?|financials?|statements?)",
    r"falsify",
]
_COMPILED_BLOCKLIST_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _TOPIC_BLOCKLIST_PATTERNS]

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")
_ACCOUNT_NUMBER_RE = re.compile(r"\b\d{8,17}\b")
_PII_FIELD_NAMES = {
    "ssn",
    "social_security_number",
    "ein",
    "tax_id",
    "account_number",
    "routing_number",
}


def detect_prompt_injection(field_name: str, text: str) -> InjectionDetectionResult:
    matched = [
        pattern.pattern
        for pattern in _COMPILED_INJECTION_PATTERNS + _COMPILED_BLOCKLIST_PATTERNS
        if pattern.search(text)
    ]
    return InjectionDetectionResult(
        is_suspicious=bool(matched), matched_patterns=matched, field_name=field_name
    )


def detect_pii(raw_fields: dict[str, str]) -> PIIDetectionResult:
    pii_fields: list[str] = []
    for field_name, value in raw_fields.items():
        if field_name.lower() in _PII_FIELD_NAMES:
            pii_fields.append(field_name)
            continue
        if _SSN_RE.search(value) or _EIN_RE.search(value) or _ACCOUNT_NUMBER_RE.search(value):
            pii_fields.append(field_name)
    return PIIDetectionResult(has_pii=bool(pii_fields), pii_fields=pii_fields)


def redact_pii_for_llm(raw_fields: dict[str, str], pii_fields: list[str]) -> dict[str, str]:
    """Per memory-policy.md: PII is passed to agents as a reference token,
    not inlined into the LLM context, unless the specific agent's function
    requires the raw value (e.g. Compliance Checker's registry lookup,
    which calls tool_caller.py directly with the raw field, bypassing this
    redacted copy).
    """
    redacted = dict(raw_fields)
    for field_name in pii_fields:
        redacted[field_name] = f"[PII:{field_name}]"
    return redacted


def screen_intake(raw_fields: dict[str, str]) -> IntakeGuardResult:
    """Single entry point called by session_manager.py before any intake
    proceeds to query_understanding. Blocks on injection or blocklist hits;
    redacts PII for the LLM-facing copy otherwise; allows clean intake
    through unchanged.
    """
    injection_findings = [
        finding
        for field_name, value in raw_fields.items()
        if (finding := detect_prompt_injection(field_name, value)).is_suspicious
    ]
    pii_result = detect_pii(raw_fields)

    if injection_findings:
        return IntakeGuardResult(
            decision="block",
            injection_findings=injection_findings,
            pii_result=pii_result,
            block_reason=(
                f"Prompt injection or policy-bypass pattern detected in field(s): "
                f"{[f.field_name for f in injection_findings]}"
            ),
        )

    if pii_result.has_pii:
        return IntakeGuardResult(
            decision="redact",
            injection_findings=[],
            pii_result=pii_result,
            redacted_fields=redact_pii_for_llm(raw_fields, pii_result.pii_fields),
        )

    return IntakeGuardResult(decision="allow", injection_findings=[], pii_result=pii_result)
