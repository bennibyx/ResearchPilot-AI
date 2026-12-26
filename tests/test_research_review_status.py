"""Tests for conservative aggregate comparison review status."""

import pytest

from researchpilot.research.evidence_audit import (
    EvidenceAuditFinding,
    EvidenceAuditReport,
)
from researchpilot.research.semantic_verification import (
    SemanticVerification,
    SemanticVerificationReport,
)
from researchpilot.research.review_status import (
    derive_comparison_review_status,
)


def make_semantic_report(outcomes):
    verifications = []
    for index, outcome in enumerate(outcomes, start=1):
        supported = [f"Supported aspect {index}"] if outcome in {
            "supported", "partially_supported"
        } else []
        unsupported = [f"Unsupported aspect {index}"] if outcome in {
            "unsupported", "partially_supported"
        } else []
        verifications.append(
            SemanticVerification(
                observation_index=index,
                dimension="methodology",
                observation_text=f"Claim {index}",
                evidence_ids=[f"E{index}"],
                outcome=outcome,
                explanation="Test explanation.",
                supported_aspects=supported,
                unsupported_aspects=unsupported,
            )
        )
    return SemanticVerificationReport(
        comparison_document_ids=["paper-a", "paper-b"],
        provider="test",
        model="test-model",
        verifications=verifications,
    )


def make_audit(findings=None):
    findings = findings or []
    return EvidenceAuditReport(
        observation_count=1,
        finding_count=len(findings),
        status="review_required" if findings else "no_heuristic_flags",
        findings=findings,
    )


def make_finding(severity="warning"):
    return EvidenceAuditFinding(
        observation_index=1,
        dimension="methodology",
        evidence_id="E1",
        document_id="paper-a",
        page_number=1,
        flag_code="test_finding",
        severity=severity,
        message="Test finding.",
    )


def test_all_supported_without_audit_flags_still_requires_human_review():
    status = derive_comparison_review_status(
        make_semantic_report(["supported"]),
        make_audit(),
    )
    assert status.status == "human_review_required"


def test_partial_or_insufficient_semantics_requires_review():
    status = derive_comparison_review_status(
        make_semantic_report(["supported", "insufficient_evidence"]),
        make_audit(),
    )
    assert status.status == "review_required"


def test_unsupported_semantics_is_a_critical_issue():
    status = derive_comparison_review_status(
        make_semantic_report(["unsupported"]),
        make_audit(),
    )
    assert status.status == "critical_evidence_issue_detected"


def test_error_level_audit_finding_is_a_critical_issue():
    status = derive_comparison_review_status(
        make_semantic_report(["supported"]),
        make_audit([make_finding("error")]),
    )
    assert status.status == "critical_evidence_issue_detected"


def test_warning_level_audit_finding_requires_review():
    status = derive_comparison_review_status(
        make_semantic_report(["supported"]),
        make_audit([make_finding("warning")]),
    )
    assert status.status == "review_required"


def test_rejects_wrong_input_types():
    with pytest.raises(TypeError, match="SemanticVerificationReport"):
        derive_comparison_review_status({}, make_audit())


def test_semantic_verification_error_requires_review_not_critical_status():
    failed = SemanticVerification(
        observation_index=1,
        dimension="methodology",
        observation_text="Claim 1",
        evidence_ids=["E1"],
        status="error",
        outcome=None,
        explanation="Semantic verification could not be completed.",
        execution_error="Simulated provider timeout",
    )
    report = SemanticVerificationReport(
        comparison_document_ids=["paper-a", "paper-b"],
        provider="test",
        model="test-model",
        verifications=[failed],
    )

    status = derive_comparison_review_status(report, make_audit())

    assert status.status == "review_required"
    assert status.verification_error_count == 1
    assert status.semantic_outcome_counts == {}
    assert any("execution errors" in reason for reason in status.reasons)
