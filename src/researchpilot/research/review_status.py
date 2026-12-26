"""Derive a conservative, human-review-oriented comparison status."""

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.research.evidence_audit import EvidenceAuditReport
from researchpilot.research.semantic_verification import (
    SemanticVerificationReport,
)


FinalReviewStatus = Literal[
    "human_review_required",
    "review_required",
    "critical_evidence_issue_detected",
]


class ComparisonReviewStatus(BaseModel):
    """Aggregate status; this model never represents human approval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: FinalReviewStatus
    semantic_outcome_counts: dict[str, int] = Field(default_factory=dict)
    verification_error_count: int = Field(ge=0, default=0)
    evidence_audit_finding_count: int = Field(ge=0)
    reasons: list[str] = Field(default_factory=list)


def derive_comparison_review_status(
    semantic_report: SemanticVerificationReport,
    evidence_audit: EvidenceAuditReport,
) -> ComparisonReviewStatus:
    """Combine deterministic audit and semantic outcomes conservatively."""
    if not isinstance(semantic_report, SemanticVerificationReport):
        raise TypeError("semantic_report must be a SemanticVerificationReport")
    if not isinstance(evidence_audit, EvidenceAuditReport):
        raise TypeError("evidence_audit must be an EvidenceAuditReport")

    counts = Counter(
        item.outcome
        for item in semantic_report.verifications
        if item.status == "completed" and item.outcome is not None
    )
    verification_error_count = sum(
        item.status == "error" for item in semantic_report.verifications
    )
    reasons: list[str] = []

    if verification_error_count:
        reasons.append(
            f"{verification_error_count} observation(s) could not be semantically verified because of execution errors."
        )
    if not semantic_report.verifications:
        reasons.append("No comparison observations received semantic verification.")

    if counts.get("unsupported", 0):
        reasons.append("At least one observation was assessed as unsupported.")

    if any(item.severity == "error" for item in evidence_audit.findings):
        reasons.append("The evidence audit reported at least one error-level finding.")

    if evidence_audit.finding_count:
        reasons.append("The evidence audit reported findings requiring inspection.")

    if counts.get("partially_supported", 0):
        reasons.append("At least one observation is only partially supported.")

    if counts.get("insufficient_evidence", 0):
        reasons.append("At least one observation has insufficient evidence.")

    critical = (
        counts.get("unsupported", 0) > 0
        or any(item.severity == "error" for item in evidence_audit.findings)
    )
    needs_review = (
        bool(reasons)
        or counts.get("supported", 0) != len(semantic_report.verifications)
    )

    if critical:
        status: FinalReviewStatus = "critical_evidence_issue_detected"
    elif needs_review:
        status = "review_required"
    else:
        status = "human_review_required"
        reasons.append(
            "Automated checks found no flags; human review is still required."
        )

    return ComparisonReviewStatus(
        status=status,
        semantic_outcome_counts=dict(counts),
        verification_error_count=verification_error_count,
        evidence_audit_finding_count=evidence_audit.finding_count,
        reasons=reasons,
    )
