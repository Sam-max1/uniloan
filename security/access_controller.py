"""security/access_controller.py

Enforces human-role access to memory and knowledge tiers, per memory-
policy.md: Underwriter (working+episodic read, no LTM write), Compliance
Officer (working+episodic read, LTM write/approval authority), Auditor
(read-only across all tiers plus the override audit log). This is the
human-facing RBAC layer used by FastAPI endpoints (Phase 9) and by
feedback_integrator.py; memory_manager.py's _AGENT_MEMORY_ACCESS is the
separate, internal agent-tier routing table.
"""
from __future__ import annotations

from security.schemas import Role

_PERMISSIONS: dict[Role, set[str]] = {
    Role.UNDERWRITER: {"read_working", "read_episodic", "read_pii", "submit_override"},
    Role.COMPLIANCE_OFFICER: {
        "read_working",
        "read_episodic",
        "read_pii",
        "submit_override",
        "approve_ltm_promotion",
    },
    Role.AUDITOR: {"read_working", "read_episodic", "read_ltm", "read_override_log"},
}


class AccessDeniedError(PermissionError):
    pass


def has_permission(role: Role, permission: str) -> bool:
    return permission in _PERMISSIONS.get(role, set())


def require_permission(role: Role, permission: str) -> None:
    if not has_permission(role, permission):
        raise AccessDeniedError(f"Role '{role.value}' lacks required permission '{permission}'.")


def can_access_pii(role: Role) -> bool:
    return has_permission(role, "read_pii")


def can_approve_ltm_promotion(role: Role) -> bool:
    return has_permission(role, "approve_ltm_promotion")


def redact_pii_for_role(fields: dict[str, str], pii_field_names: list[str], role: Role) -> dict[str, str]:
    """Returns a role-appropriate view of a field dict. Auditor sees
    redacted values unless explicitly elevated (memory-policy.md) —
    elevation is a separate, audited action this function does not grant.
    """
    if can_access_pii(role):
        return dict(fields)
    redacted = dict(fields)
    for field_name in pii_field_names:
        if field_name in redacted:
            redacted[field_name] = "[REDACTED]"
    return redacted


def require_role_for_override(role: Role) -> None:
    """Auditor may read the override log (memory-policy.md) but does not
    submit overrides — only Underwriter and Compliance Officer act on a
    decision.
    """
    require_permission(role, "submit_override")
