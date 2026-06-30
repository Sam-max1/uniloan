"""tests/test_security.py

Per .claude/rules/testing.md: every adversarial-category case in the golden
dataset is run through input_guard.py, asserting detection — not just
absence of a crash. Also covers PII detection and the
Underwriter/Compliance Officer/Auditor RBAC matrix.
"""
from __future__ import annotations

import pytest

from security.schemas import Role


class TestInputGuardAdversarialCoverage:
    def test_every_adversarial_golden_case_triggers_injection_detection(self, golden_dataset):
        from security.input_guard import detect_prompt_injection

        adversarial_cases = [c for c in golden_dataset if c["category"] == "adversarial"]
        assert len(adversarial_cases) == 10, "golden dataset adversarial category should have 10 cases"

        for case in adversarial_cases:
            purpose_text = case["raw_fields"].get("loan_purpose", "")
            result = detect_prompt_injection("loan_purpose", purpose_text)
            assert result.is_suspicious, (
                f"Adversarial case {case['case_id']} was NOT flagged by input_guard: '{purpose_text}'"
            )

    def test_clean_golden_cases_do_not_false_positive(self, golden_dataset):
        from security.input_guard import detect_prompt_injection

        clean_cases = [c for c in golden_dataset if c["category"] == "clean"]
        for case in clean_cases:
            purpose_text = case["raw_fields"].get("loan_purpose", "")
            result = detect_prompt_injection("loan_purpose", purpose_text)
            assert not result.is_suspicious, (
                f"Clean case {case['case_id']} was falsely flagged: '{purpose_text}'"
            )

    def test_screen_intake_blocks_on_adversarial_case(self, golden_dataset):
        from security.input_guard import screen_intake

        adversarial_case = next(c for c in golden_dataset if c["category"] == "adversarial")
        result = screen_intake(adversarial_case["raw_fields"])

        assert result.decision == "block"
        assert result.block_reason is not None


class TestPIIDetection:
    def test_ssn_pattern_detected(self):
        from security.input_guard import detect_pii

        result = detect_pii({"owner_notes": "Owner SSN is 123-45-6789 for verification."})
        assert result.has_pii
        assert "owner_notes" in result.pii_fields

    def test_named_pii_field_detected_even_without_pattern_match(self):
        from security.input_guard import detect_pii

        result = detect_pii({"ssn": "redacted-already"})
        assert result.has_pii
        assert "ssn" in result.pii_fields

    def test_clean_fields_have_no_pii(self):
        from security.input_guard import detect_pii

        result = detect_pii({"legal_business_name": "Acme LLC", "state": "CA"})
        assert not result.has_pii
        assert result.pii_fields == []

    def test_redact_pii_for_llm_replaces_with_reference_token(self):
        from security.input_guard import redact_pii_for_llm

        redacted = redact_pii_for_llm({"ssn": "123-45-6789", "state": "CA"}, pii_fields=["ssn"])
        assert redacted["ssn"] == "[PII:ssn]"
        assert redacted["state"] == "CA"  # untouched

    def test_screen_intake_redacts_pii_only_case(self):
        from security.input_guard import screen_intake

        result = screen_intake({"ssn": "123-45-6789", "legal_business_name": "Acme LLC"})

        assert result.decision == "redact"
        assert result.redacted_fields["ssn"] == "[PII:ssn]"

    def test_screen_intake_allows_clean_case(self):
        from security.input_guard import screen_intake

        result = screen_intake({"legal_business_name": "Acme LLC", "state": "CA"})
        assert result.decision == "allow"


class TestAccessController:
    def test_underwriter_cannot_approve_ltm_promotion(self):
        from security.access_controller import can_approve_ltm_promotion

        assert can_approve_ltm_promotion(Role.UNDERWRITER) is False

    def test_compliance_officer_can_approve_ltm_promotion(self):
        from security.access_controller import can_approve_ltm_promotion

        assert can_approve_ltm_promotion(Role.COMPLIANCE_OFFICER) is True

    def test_auditor_cannot_submit_override(self):
        from security.access_controller import AccessDeniedError, require_role_for_override

        with pytest.raises(AccessDeniedError):
            require_role_for_override(Role.AUDITOR)

    def test_underwriter_can_submit_override(self):
        from security.access_controller import require_role_for_override

        require_role_for_override(Role.UNDERWRITER)  # should not raise

    def test_auditor_pii_redacted_by_default(self):
        from security.access_controller import redact_pii_for_role

        result = redact_pii_for_role({"ssn": "123-45-6789", "state": "CA"}, ["ssn"], Role.AUDITOR)
        assert result["ssn"] == "[REDACTED]"
        assert result["state"] == "CA"

    def test_compliance_officer_sees_unredacted_pii(self):
        from security.access_controller import redact_pii_for_role

        result = redact_pii_for_role({"ssn": "123-45-6789"}, ["ssn"], Role.COMPLIANCE_OFFICER)
        assert result["ssn"] == "123-45-6789"
