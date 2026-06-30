"""security/output_filter.py

Final gate before a decision packet leaves UNILOAN: compliance scrubbing,
format enforcement, and source-citation validation. Per
.claude/rules/code-style.md, a claim without a real, resolvable source_ref
is a defect caught here even if it slipped past earlier checks.
"""
from __future__ import annotations

from memory import memory_manager
from reasoning.schemas import DecisionPacket
from security.input_guard import detect_pii
from security.schemas import OutputValidationResult

_ROLE = "output_filter"

# source_refs from non-policy sources are valid grounding but are not
# indexed in Qdrant, so they're accepted by prefix rather than an LTM
# lookup. Anything else claiming a clause-style reference must resolve.
_NON_LTM_PREFIXES = ("application_form:", "mcp_evidence:", "episodic_memory:", "graph_")


def _is_resolvable(source_ref: str) -> bool:
    if any(source_ref.startswith(prefix) for prefix in _NON_LTM_PREFIXES):
        return True
    return memory_manager.route_chunk_exists(_ROLE, source_ref)


def validate_citations_resolve(packet: DecisionPacket) -> list[str]:
    unresolved = []
    for claim in packet.cited_evidence:
        if not _is_resolvable(claim.source_ref):
            unresolved.append(claim.source_ref)
    return unresolved


def scrub_compliance(packet: DecisionPacket) -> tuple[DecisionPacket, int]:
    """Re-runs PII detection over the packet's free-text fields. A decision
    packet should never carry raw PII inline — anything an agent surfaced
    verbatim (e.g. quoting an SSN in a compliance flag description) gets
    redacted here before export, regardless of how it got there.
    """
    leak_count = 0
    scrubbed_flags = []
    for flag in packet.compliance_flags:
        description = flag.get("description", "")
        pii_result = detect_pii({"description": description})
        if pii_result.has_pii:
            leak_count += 1
            flag = {**flag, "description": "[REDACTED — PII detected and scrubbed]"}
        scrubbed_flags.append(flag)

    scrubbed_packet = packet.model_copy(update={"compliance_flags": scrubbed_flags})
    return scrubbed_packet, leak_count


def run_output_filter(packet: DecisionPacket) -> tuple[DecisionPacket, OutputValidationResult]:
    """Single entry point called by response_formatter.py's callers before
    rendering JSON/PDF. Returns the scrubbed packet plus a validation
    result the caller should refuse to export against if valid=False.
    """
    scrubbed_packet, leak_count = scrub_compliance(packet)
    unresolved_refs = validate_citations_resolve(scrubbed_packet)

    violations = []
    if unresolved_refs:
        violations.append(
            f"{len(unresolved_refs)} cited source_ref(s) do not resolve to an indexed chunk: {unresolved_refs}"
        )

    return scrubbed_packet, OutputValidationResult(
        valid=not violations,
        unresolved_source_refs=unresolved_refs,
        pii_leaks_scrubbed=leak_count,
        violations=violations,
    )
