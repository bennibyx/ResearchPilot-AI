"""Structured human review outcomes for research evidence."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from researchpilot.research.models import (
    ComparisonDimension,
    PaperComparison,
)


EvidenceReviewOutcome = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "insufficient_evidence",
    "not_reviewed",
]


class ObservationEvidenceReview(BaseModel):
    """Human review of whether cited evidence supports an observation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_index: int = Field(ge=1)
    dimension: ComparisonDimension
    observation_text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)

    outcome: EvidenceReviewOutcome

    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_evidence_ids(self):
        """Prevent duplicate evidence references within a review."""

        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError(
                "Evidence IDs must be unique within a review."
            )

        return self


class EvidenceReviewReport(BaseModel):
    """Collection of evidence reviews for a comparison report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_report: str = Field(min_length=1)

    reviews: list[ObservationEvidenceReview] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_unique_observation_indexes(self):
        """Prevent conflicting reviews for the same observation."""

        indexes = [
            review.observation_index
            for review in self.reviews
        ]

        if len(indexes) != len(set(indexes)):
            raise ValueError(
                "Each observation can have only one evidence review."
            )

        return self

    def get_review(
        self,
        observation_index: int,
    ) -> ObservationEvidenceReview | None:
        """Return the review for an observation, if one exists."""

        for review in self.reviews:
            if review.observation_index == observation_index:
                return review

        return None



def build_observation_evidence_review(
    comparison: PaperComparison,
    observation_index: int,
    outcome: EvidenceReviewOutcome,
    explanation: str,
) -> ObservationEvidenceReview:
    """Build a review using the original comparison observation and citations."""

    if not isinstance(comparison, PaperComparison):
        raise TypeError("comparison must be a PaperComparison")

    if observation_index < 1:
        raise ValueError("Observation index must be positive")

    if observation_index > len(comparison.observations):
        raise ValueError("Observation index is outside the comparison")

    observation = comparison.observations[observation_index - 1]

    evidence_ids = [
        citation.evidence_id
        for citation in observation.citations
    ]

    if any(
        not isinstance(evidence_id, str) or not evidence_id.strip()
        for evidence_id in evidence_ids
    ):
        raise ValueError("Observation contains an empty evidence ID")

    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("Observation contains duplicate evidence IDs")

    return ObservationEvidenceReview(
        observation_index=observation_index,
        dimension=observation.dimension,
        observation_text=observation.observation,
        evidence_ids=evidence_ids,
        outcome=outcome,
        explanation=explanation,
    )
