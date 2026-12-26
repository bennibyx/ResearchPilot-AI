"""Structured semantic verification of research comparison evidence."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from researchpilot.research.models import (
    ComparisonDimension,
    PaperComparison,
)


SemanticVerificationOutcome = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "insufficient_evidence",
]


class SemanticVerification(BaseModel):
    """Semantic verdict for one comparison observation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_index: int = Field(ge=1)
    dimension: ComparisonDimension
    observation_text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)

    status: Literal["completed", "error"] = "completed"
    outcome: SemanticVerificationOutcome | None
    explanation: str = Field(min_length=1)
    execution_error: str | None = None

    supported_aspects: list[str] = Field(default_factory=list)
    unsupported_aspects: list[str] = Field(default_factory=list)
    insufficient_aspects: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_review(self):
        if not self.observation_text.strip():
            raise ValueError("Observation text cannot be empty")

        if not self.explanation.strip():
            raise ValueError("Explanation cannot be empty")

        if any(not evidence_id.strip() for evidence_id in self.evidence_ids):
            raise ValueError("Evidence IDs cannot be empty")

        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Evidence IDs must be unique")

        if any(not item.strip() for item in self.supported_aspects):
            raise ValueError("Supported aspects cannot contain empty values")

        if any(not item.strip() for item in self.unsupported_aspects):
            raise ValueError("Unsupported aspects cannot contain empty values")
        if any(not item.strip() for item in self.insufficient_aspects):
            raise ValueError("Insufficient aspects cannot contain empty values")

        if self.status == "completed":
            if self.outcome is None:
                raise ValueError(
                    "Completed verification must have a semantic outcome"
                )
            if self.execution_error is not None:
                raise ValueError(
                    "Completed verification cannot contain an execution error"
                )
        else:
            if self.outcome is not None:
                raise ValueError(
                    "Failed verification cannot claim a semantic outcome"
                )
            if not self.execution_error or not self.execution_error.strip():
                raise ValueError(
                    "Failed verification must record its execution error"
                )
            if self.supported_aspects or self.unsupported_aspects or self.insufficient_aspects:
                raise ValueError(
                    "Failed verification cannot contain assessed aspects"
                )

        if self.outcome == "supported" and not self.supported_aspects:
            raise ValueError(
                "A supported verdict must identify supported aspects"
            )

        if self.outcome == "partially_supported":
            if not self.supported_aspects or not (self.unsupported_aspects or self.insufficient_aspects):
                raise ValueError(
                    "A partially supported verdict must identify supported aspects "
                    "and at least one other assessed or insufficient aspect"
                )

        if self.outcome == "unsupported" and not self.unsupported_aspects:
            raise ValueError(
                "An unsupported verdict must identify unsupported aspects"
            )

        return self


class SemanticVerificationReport(BaseModel):
    """Semantic verification results for a complete paper comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparison_document_ids: list[str] = Field(min_length=2)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)

    verifications: list[SemanticVerification] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_report(self):
        if any(
            not document_id.strip()
            for document_id in self.comparison_document_ids
        ):
            raise ValueError("Document IDs cannot be empty")

        if len(self.comparison_document_ids) != len(
            set(self.comparison_document_ids)
        ):
            raise ValueError("Document IDs must be unique")

        if not self.provider.strip():
            raise ValueError("Provider cannot be empty")

        if not self.model.strip():
            raise ValueError("Model cannot be empty")

        indexes = [
            verification.observation_index
            for verification in self.verifications
        ]

        if len(indexes) != len(set(indexes)):
            raise ValueError(
                "Each observation can have only one verification"
            )

        return self


def validate_semantic_verification_report(
    comparison: PaperComparison,
    report: SemanticVerificationReport,
) -> None:
    """Validate verification results against their original comparison."""

    if not isinstance(comparison, PaperComparison):
        raise TypeError("comparison must be a PaperComparison")

    if not isinstance(report, SemanticVerificationReport):
        raise TypeError(
            "report must be a SemanticVerificationReport"
        )

    if report.comparison_document_ids != comparison.document_ids:
        raise ValueError(
            "Verification report document IDs do not match "
            "the original comparison"
        )

    expected_indexes = set(
        range(1, len(comparison.observations) + 1)
    )

    actual_indexes = {
        verification.observation_index
        for verification in report.verifications
    }

    if actual_indexes != expected_indexes:
        raise ValueError(
            "Every comparison observation must have exactly one "
            "semantic verification"
        )

    for verification in report.verifications:
        observation = comparison.observations[
            verification.observation_index - 1
        ]

        if verification.dimension != observation.dimension:
            raise ValueError(
                f"Dimension mismatch at observation "
                f"{verification.observation_index}"
            )

        if verification.observation_text != observation.observation:
            raise ValueError(
                f"Observation text mismatch at observation "
                f"{verification.observation_index}"
            )

        expected_evidence_ids = [
            citation.evidence_id
            for citation in observation.citations
        ]

        if verification.evidence_ids != expected_evidence_ids:
            raise ValueError(
                f"Evidence provenance mismatch at observation "
                f"{verification.observation_index}"
            )


from researchpilot.research.models import ComparisonScope


class SemanticEvidence(BaseModel):
    """One source passage supplied to a semantic verifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    section_title: str | None = None
    chunk_id: str = Field(min_length=1)
    text: str


class SemanticVerificationRequest(BaseModel):
    """Evidence isolated to one comparison observation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_index: int = Field(ge=1)
    dimension: ComparisonDimension
    observation_text: str = Field(min_length=1)
    comparison_scope: ComparisonScope
    evidence: list[SemanticEvidence] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_request(self):
        if not self.observation_text.strip():
            raise ValueError("Observation text cannot be empty")

        evidence_ids = [
            item.evidence_id for item in self.evidence
        ]

        if any(not evidence_id.strip() for evidence_id in evidence_ids):
            raise ValueError("Evidence IDs cannot be empty")

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Evidence IDs must be unique")

        if any(not item.document_id.strip() for item in self.evidence):
            raise ValueError("Evidence document IDs cannot be empty")

        if any(not item.chunk_id.strip() for item in self.evidence):
            raise ValueError("Evidence chunk IDs cannot be empty")

        return self


def build_semantic_verification_requests(
    comparison: PaperComparison,
) -> tuple[SemanticVerificationRequest, ...]:
    """Build one isolated verification request per comparison observation."""

    if not isinstance(comparison, PaperComparison):
        raise TypeError("comparison must be a PaperComparison")

    requests = []

    for index, observation in enumerate(
        comparison.observations,
        start=1,
    ):
        evidence = [
            SemanticEvidence(
                evidence_id=citation.evidence_id,
                document_id=citation.document_id,
                document_name=citation.document_name,
                page_number=citation.page_number,
                section_title=citation.section_title,
                chunk_id=citation.chunk_id,
                text=citation.text,
            )
            for citation in observation.citations
        ]

        requests.append(
            SemanticVerificationRequest(
                observation_index=index,
                dimension=observation.dimension,
                observation_text=observation.observation,
                comparison_scope=observation.comparison_scope,
                evidence=evidence,
            )
        )

    return tuple(requests)
