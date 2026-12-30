"""Structured models for evidence-grounded research comparisons."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from researchpilot.rag.citation_resolver import ResolvedCitation


ComparisonDimension = Literal[
    "research_objective",
    "methodology",
    "dataset",
    "experimental_setup",
    "evaluation_metric",
    "results",
    "limitations",
    "other",
]

ObservationType = Literal["reported_fact", "inferred_observation"]
ComparisonScope = Literal["single_paper", "cross_paper"]

REQUIRED_COMPARISON_DIMENSIONS = {
    "research_objective",
    "methodology",
    "dataset",
    "experimental_setup",
    "evaluation_metric",
    "results",
    "limitations",
}


class PaperEvidenceCoverage(BaseModel):
    """Evidence coverage for one selected paper."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str = Field(min_length=1)
    insufficient_evidence_dimensions: list[ComparisonDimension] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_coverage(self):
        if not self.document_id.strip():
            raise ValueError("Document ID cannot be empty")

        if len(self.insufficient_evidence_dimensions) != len(
            set(self.insufficient_evidence_dimensions)
        ):
            raise ValueError(
                "Paper coverage dimensions must be unique"
            )

        return self



class NumericObservationRejection(BaseModel):
    """Audit record for an observation rejected by numeric validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str = Field(min_length=1)
    dimension: ComparisonDimension
    observation: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    unsupported_numeric_values: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rejection(self):
        if not self.document_id.strip():
            raise ValueError("Rejection document ID cannot be empty")
        if not self.observation.strip():
            raise ValueError("Rejected observation cannot be empty")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Rejection evidence IDs must be unique")
        if len(self.unsupported_numeric_values) != len(
            set(self.unsupported_numeric_values)
        ):
            raise ValueError("Unsupported numeric values must be unique")
        return self



class ExtractionRejection(BaseModel):
    """Audit record for an observation rejected during paper extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str = Field(min_length=1)
    dimension: ComparisonDimension
    observation: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rejection(self):
        if not self.document_id.strip():
            raise ValueError("Rejection document ID cannot be empty")
        if not self.observation.strip():
            raise ValueError("Rejected observation cannot be empty")
        if not self.reason.strip():
            raise ValueError("Rejection reason cannot be empty")
        if any(not evidence_id.strip() for evidence_id in self.evidence_ids):
            raise ValueError("Rejection evidence IDs cannot be empty")
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Rejection evidence IDs must be unique")
        return self


def _validate_document_ids(document_ids: list[str]) -> None:
    if any(not document_id.strip() for document_id in document_ids):
        raise ValueError("Document IDs cannot be empty")

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Document IDs must be unique")


def _validate_paper_coverage(
    document_ids: list[str],
    paper_coverage: list[PaperEvidenceCoverage],
) -> None:
    coverage_ids = [
        coverage.document_id for coverage in paper_coverage
    ]

    if len(coverage_ids) != len(set(coverage_ids)):
        raise ValueError("Paper coverage document IDs must be unique")

    if set(coverage_ids) != set(document_ids):
        raise ValueError(
            "Paper coverage must contain exactly the selected papers"
        )


class ComparisonObservation(BaseModel):
    """One evidence-supported observation about selected papers."""

    model_config = ConfigDict(frozen=True)

    dimension: ComparisonDimension
    observation: str = Field(min_length=1)
    observation_type: ObservationType
    comparison_scope: ComparisonScope
    citations: list[ResolvedCitation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_observation(self):
        if not self.observation.strip():
            raise ValueError("Observation cannot be empty")

        citation_keys = [
            (citation.document_id, citation.chunk_id)
            for citation in self.citations
        ]
        if len(citation_keys) != len(set(citation_keys)):
            raise ValueError("Duplicate source citations are not allowed")

        cited_documents = {
            citation.document_id for citation in self.citations
        }

        if self.comparison_scope == "single_paper" and len(cited_documents) != 1:
            raise ValueError(
                "A single-paper observation must cite exactly one paper"
            )

        if self.comparison_scope == "cross_paper" and len(cited_documents) < 2:
            raise ValueError(
                "A cross-paper observation must cite at least two papers"
            )

        return self


class PaperComparison(BaseModel):
    """Evidence-grounded comparison of multiple research papers."""

    model_config = ConfigDict(frozen=True)

    document_ids: list[str] = Field(min_length=2)
    observations: list[ComparisonObservation] = Field(default_factory=list)
    insufficient_evidence_dimensions: list[ComparisonDimension] = Field(
        default_factory=list
    )
    incompletely_covered_dimensions: list[ComparisonDimension] = Field(
        default_factory=list
    )
    paper_coverage: list[PaperEvidenceCoverage] = Field(default_factory=list)
    numeric_rejections: list[NumericObservationRejection] = Field(
        default_factory=list
    )
    extraction_rejections: list[ExtractionRejection] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_comparison(self):
        _validate_document_ids(self.document_ids)


        selected_ids = set(self.document_ids)

        if any(
            rejection.document_id not in selected_ids
            for rejection in self.extraction_rejections
        ):
            raise ValueError(
                "Extraction rejections must belong to selected papers"
            )

        for observation in self.observations:
            cited_ids = {
                citation.document_id for citation in observation.citations
            }
            if not cited_ids.issubset(selected_ids):
                raise ValueError(
                    "Comparison citations must belong to selected papers"
                )

        observed_dimensions = {
            observation.dimension for observation in self.observations
        }
        insufficient_dimensions = set(
            self.insufficient_evidence_dimensions
        )

        if observed_dimensions & insufficient_dimensions:
            raise ValueError(
                "A dimension cannot contain observations and be marked "
                "as having insufficient evidence"
            )

        if len(self.insufficient_evidence_dimensions) != len(
            insufficient_dimensions
        ):
            raise ValueError(
                "Insufficient-evidence dimensions must be unique"
            )
        incomplete_dimensions = set(
            self.incompletely_covered_dimensions
        )
        if len(self.incompletely_covered_dimensions) != len(
            incomplete_dimensions
        ):
            raise ValueError(
                "Incompletely-covered dimensions must be unique"
            )
        if incomplete_dimensions & insufficient_dimensions:
            raise ValueError(
                "A dimension cannot be both insufficient and incompletely covered"
            )

        if self.paper_coverage:
            _validate_paper_coverage(
                self.document_ids,
                self.paper_coverage,
            )

            for coverage in self.paper_coverage:
                paper_dimensions = {
                    observation.dimension
                    for observation in self.observations
                    if any(
                        citation.document_id == coverage.document_id
                        for citation in observation.citations
                    )
                }

                overlap = paper_dimensions & set(
                    coverage.insufficient_evidence_dimensions
                )
                if overlap:
                    raise ValueError(
                        "A paper dimension cannot contain observations "
                        "and be marked as having insufficient evidence"
                    )

        return self


class ComparisonCitationDraft(BaseModel):
    """An LLM-generated reference to an evidence item."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(pattern=r"^E[1-9][0-9]*$")


class ComparisonObservationDraft(BaseModel):
    """A comparison observation before citation resolution."""

    model_config = ConfigDict(frozen=True)

    dimension: ComparisonDimension
    observation: str = Field(min_length=1)
    observation_type: ObservationType
    comparison_scope: ComparisonScope
    citations: list[ComparisonCitationDraft] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_observation(self):
        if not self.observation.strip():
            raise ValueError("Observation cannot be empty")

        evidence_ids = [
            citation.evidence_id for citation in self.citations
        ]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Duplicate evidence IDs are not allowed")

        return self


class PaperComparisonDraft(BaseModel):
    """LLM-generated comparison awaiting citation resolution."""

    model_config = ConfigDict(frozen=True)

    document_ids: list[str] = Field(min_length=2)
    observations: list[ComparisonObservationDraft] = Field(
        default_factory=list
    )
    insufficient_evidence_dimensions: list[ComparisonDimension] = Field(
        default_factory=list
    )
    incompletely_covered_dimensions: list[ComparisonDimension] = Field(
        default_factory=list
    )
    paper_coverage: list[PaperEvidenceCoverage] = Field(default_factory=list)
    numeric_rejections: list[NumericObservationRejection] = Field(
        default_factory=list
    )
    extraction_rejections: list[ExtractionRejection] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_draft(self):
        _validate_document_ids(self.document_ids)


        selected_ids = set(self.document_ids)

        if any(
            rejection.document_id not in selected_ids
            for rejection in self.extraction_rejections
        ):
            raise ValueError(
                "Extraction rejections must belong to selected papers"
            )
        observed_dimensions = {
            observation.dimension for observation in self.observations
        }
        insufficient_dimensions = set(
            self.insufficient_evidence_dimensions
        )

        if observed_dimensions & insufficient_dimensions:
            raise ValueError(
                "A dimension cannot contain observations and be marked "
                "as having insufficient evidence"
            )

        if len(self.insufficient_evidence_dimensions) != len(
            insufficient_dimensions
        ):
            raise ValueError(
                "Insufficient-evidence dimensions must be unique"
            )
        incomplete_dimensions = set(
            self.incompletely_covered_dimensions
        )
        if len(self.incompletely_covered_dimensions) != len(
            incomplete_dimensions
        ):
            raise ValueError(
                "Incompletely-covered dimensions must be unique"
            )
        if incomplete_dimensions & insufficient_dimensions:
            raise ValueError(
                "A dimension cannot be both insufficient and incompletely covered"
            )

        if self.paper_coverage:
            _validate_paper_coverage(
                self.document_ids,
                self.paper_coverage,
            )


        return self


class PaperComparisonLLMResponse(BaseModel):
    """LLM response without application-owned document identifiers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observations: list[ComparisonObservationDraft]
    insufficient_evidence_dimensions: list[ComparisonDimension]

    @model_validator(mode="after")
    def validate_response(self):
        observed_dimensions = {
            item.dimension for item in self.observations
        }
        insufficient_dimensions = set(
            self.insufficient_evidence_dimensions
        )

        if observed_dimensions & insufficient_dimensions:
            raise ValueError(
                "A dimension cannot contain observations and be marked "
                "as having insufficient evidence"
            )

        if len(self.insufficient_evidence_dimensions) != len(
            insufficient_dimensions
        ):
            raise ValueError(
                "Insufficient-evidence dimensions must be unique"
            )

        return self
