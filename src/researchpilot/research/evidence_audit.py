"""Conservative heuristic auditing of research comparison evidence."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.retrieval.section_metadata import is_reference_section
from researchpilot.research.models import ComparisonDimension, PaperComparison


AuditSeverity = Literal["warning", "error"]
AuditStatus = Literal["review_required", "no_heuristic_flags"]


class EvidenceAuditFinding(BaseModel):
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
    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_count: int = Field(ge=0)
    finding_count: int = Field(ge=0)
    status: AuditStatus
    semantic_support: Literal["not_verified"] = "not_verified"
    findings: list[EvidenceAuditFinding] = Field(default_factory=list)


_LIMITATION_SIGNALS = re.compile(
    r"\b(limitation|limitations|future work|future research|we leave|"
    r"does not address|do not address|cannot|unable to|challenge|"
    r"challenges|drawback|drawbacks|shortcoming|shortcomings|"
    r"constraint|constraints)\b",
    flags=re.IGNORECASE,
)

# These patterns intentionally detect only explicit model-scale language.
# They are review signals, not a general-purpose experiment classifier.
_LARGE_MODEL_SIGNAL = re.compile(
    r"\b(?:longformer[- ]large|large[- ](?:scale )?model|large model)\b",
    flags=re.IGNORECASE,
)
_SMALL_MODEL_SIGNAL = re.compile(
    r"\b(?:small[- ](?:scale )?model|small model)\b",
    flags=re.IGNORECASE,
)


def _model_scale(text: str) -> str | None:
    """Return an explicit model-scale signal, if one is present."""

    has_large = bool(_LARGE_MODEL_SIGNAL.search(text))
    has_small = bool(_SMALL_MODEL_SIGNAL.search(text))

    # Ambiguous passages are not used to raise this warning.
    if has_large == has_small:
        return None
    return "large" if has_large else "small"


def audit_comparison(comparison: PaperComparison) -> EvidenceAuditReport:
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
                            "Citation metadata identifies a reference section; "
                            "review the passage before relying on it."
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
                        message="The cited evidence passage is empty.",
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
                            "The cited passage contains no explicit limitation "
                            "or future-work signal."
                        ),
                    )
                )

        # A single observation should not silently merge evidence from
        # explicitly different model scales. This warning requires the
        # conflicting signals to occur in separate cited passages.
        large_citations = [
            citation
            for citation in observation.citations
            if _model_scale(citation.text) == "large"
        ]
        small_citations = [
            citation
            for citation in observation.citations
            if _model_scale(citation.text) == "small"
        ]

        if large_citations and small_citations:
            large_ids = ", ".join(
                dict.fromkeys(item.evidence_id for item in large_citations)
            )
            for citation in small_citations:
                findings.append(
                    EvidenceAuditFinding(
                        observation_index=observation_index,
                        dimension=observation.dimension,
                        evidence_id=citation.evidence_id,
                        document_id=citation.document_id,
                        page_number=citation.page_number,
                        flag_code="potential_cross_experiment_merge",
                        severity="warning",
                        message=(
                            "This observation cites passages with conflicting "
                            "explicit model scales. Small-model evidence "
                            f"{citation.evidence_id} appears alongside "
                            f"large-model evidence {large_ids}. Review whether "
                            "these passages describe separate experiments."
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
