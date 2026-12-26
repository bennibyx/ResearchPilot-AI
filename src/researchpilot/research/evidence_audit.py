"""Conservative heuristic auditing of research comparison evidence."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.retrieval.section_metadata import is_reference_section

from researchpilot.research.models import (
    ComparisonDimension,
    PaperComparison,
)


AuditSeverity = Literal["warning", "error"]

AuditStatus = Literal[
    "review_required",
    "no_heuristic_flags",
]


class EvidenceAuditFinding(BaseModel):
    """One potential evidence-quality issue requiring attention."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_index: int = Field(ge=1)
    dimension: ComparisonDimension
    evidence_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    flag_code: str = Field(min_length=1)
    severity: AuditSeverity
    message: str = Field(min_length=1)


class EvidenceAuditReport(BaseModel):
    """Machine-readable results of deterministic evidence checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_count: int = Field(ge=0)
    finding_count: int = Field(ge=0)
    status: AuditStatus
    semantic_support: Literal["not_verified"] = "not_verified"
    findings: list[EvidenceAuditFinding] = Field(
        default_factory=list
    )


_REFERENCE_SECTION_NAMES = {
    "references",
    "bibliography",
    "works cited",
    "literature cited",
}

_LIMITATION_SIGNALS = re.compile(
    r"\b("
    r"limitation|limitations|"
    r"future work|future research|"
    r"we leave|"
    r"does not address|do not address|"
    r"cannot|unable to|"
    r"challenge|challenges|"
    r"drawback|drawbacks|"
    r"shortcoming|shortcomings|"
    r"constraint|constraints"
    r")\b",
    flags=re.IGNORECASE,
)


def audit_comparison(
    comparison: PaperComparison,
) -> EvidenceAuditReport:
    """Flag suspicious citation patterns without rewriting observations."""

    if not isinstance(comparison, PaperComparison):
        raise TypeError("comparison must be a PaperComparison")

    findings: list[EvidenceAuditFinding] = []

    for observation_index, observation in enumerate(
        comparison.observations,
        start=1,
    ):
        for citation in observation.citations:
            if is_reference_section(citation.section_title):
                findings.append(
                    EvidenceAuditFinding(
                        observation_index=observation_index,
                        dimension=observation.dimension,
                        evidence_id=citation.evidence_id,
                        document_id=citation.document_id,
                        page_number=citation.page_number,
                        flag_code="reference_section_citation",
                        severity="warning",
                        message=(
                            "The citation comes from a reference or "
                            "bibliography section. Verify that this "
                            "passage supports the observation."
                        ),
                    )
                )

            if not citation.text.strip():
                findings.append(
                    EvidenceAuditFinding(
                        observation_index=observation_index,
                        dimension=observation.dimension,
                        evidence_id=citation.evidence_id,
                        document_id=citation.document_id,
                        page_number=citation.page_number,
                        flag_code="empty_evidence_text",
                        severity="error",
                        message=(
                            "The resolved citation contains no evidence "
                            "text."
                        ),
                    )
                )

            if (
                observation.dimension == "limitations"
                and not _LIMITATION_SIGNALS.search(citation.text)
            ):
                findings.append(
                    EvidenceAuditFinding(
                        observation_index=observation_index,
                        dimension=observation.dimension,
                        evidence_id=citation.evidence_id,
                        document_id=citation.document_id,
                        page_number=citation.page_number,
                        flag_code="limitation_signal_not_found",
                        severity="warning",
                        message=(
                            "The cited passage contains no recognized "
                            "limitation-related language. Manually "
                            "check whether it supports this claim."
                        ),
                    )
                )

    status: AuditStatus = (
        "review_required" if findings else "no_heuristic_flags"
    )

    return EvidenceAuditReport(
        observation_count=len(comparison.observations),
        finding_count=len(findings),
        status=status,
        semantic_support="not_verified",
        findings=findings,
    )
