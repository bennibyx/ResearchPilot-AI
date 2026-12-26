"""Prepare validated human-reviewed comparison evaluation records."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.research.evidence_review import (
    EvidenceReviewOutcome,
    EvidenceReviewReport,
)
from researchpilot.research.evidence_review_io import (
    load_comparison_report,
)
from researchpilot.research.models import (
    ComparisonDimension,
    PaperComparison,
)


class ComparisonEvaluationRecord(BaseModel):
    """One AI observation paired with its human evidence-review label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_index: int = Field(ge=1)
    dimension: ComparisonDimension
    observation_text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    human_outcome: EvidenceReviewOutcome
    human_explanation: str = Field(min_length=1)


class ComparisonEvaluationDataset(BaseModel):
    """Validated comparison observations and human-review coverage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_observations: int = Field(ge=0)
    reviewed_observations: int = Field(ge=0)
    unreviewed_observation_indexes: list[int] = Field(default_factory=list)
    records: list[ComparisonEvaluationRecord] = Field(default_factory=list)

    @property
    def review_coverage(self) -> float:
        """Return the fraction of AI observations with human reviews."""
        if self.total_observations == 0:
            return 0.0
        return self.reviewed_observations / self.total_observations


def build_comparison_evaluation_dataset(
    comparison: PaperComparison,
    review_report: EvidenceReviewReport,
    *,
    require_complete: bool = False,
) -> ComparisonEvaluationDataset:
    """Match human reviews to AI observations and validate their provenance."""

    if not isinstance(comparison, PaperComparison):
        raise TypeError("comparison must be a PaperComparison")

    if not isinstance(review_report, EvidenceReviewReport):
        raise TypeError("review_report must be an EvidenceReviewReport")

    if type(require_complete) is not bool:
        raise TypeError("require_complete must be a boolean")

    records = []
    reviewed_indexes = set()

    for review in review_report.reviews:
        index = review.observation_index

        if index > len(comparison.observations):
            raise ValueError(
                f"Review index {index} exceeds the number of observations"
            )

        observation = comparison.observations[index - 1]

        if review.dimension != observation.dimension:
            raise ValueError(
                f"Dimension mismatch for observation {index}"
            )

        if review.observation_text != observation.observation:
            raise ValueError(
                f"Observation text mismatch for observation {index}"
            )

        expected_evidence_ids = [
            citation.evidence_id for citation in observation.citations
        ]

        if review.evidence_ids != expected_evidence_ids:
            raise ValueError(
                f"Evidence ID mismatch for observation {index}"
            )

        if review.outcome != "not_reviewed":
            records.append(
                ComparisonEvaluationRecord(
                    observation_index=index,
                    dimension=observation.dimension,
                    observation_text=observation.observation,
                    evidence_ids=expected_evidence_ids,
                    human_outcome=review.outcome,
                    human_explanation=review.explanation,
                )
            )
            reviewed_indexes.add(index)

    unreviewed_indexes = [
        index
        for index in range(1, len(comparison.observations) + 1)
        if index not in reviewed_indexes
    ]

    if require_complete and unreviewed_indexes:
        raise ValueError(
            "Complete review required; unreviewed observations: "
            f"{unreviewed_indexes}"
        )

    return ComparisonEvaluationDataset(
        total_observations=len(comparison.observations),
        reviewed_observations=len(records),
        unreviewed_observation_indexes=unreviewed_indexes,
        records=records,
    )


def load_comparison_evaluation_dataset(
    comparison_path: str | Path,
    review_path: str | Path,
    *,
    require_complete: bool = False,
) -> ComparisonEvaluationDataset:
    """Load comparison and review JSON files into a validated dataset."""

    comparison_path = Path(comparison_path)
    review_path = Path(review_path)

    comparison = load_comparison_report(comparison_path)

    review_report = EvidenceReviewReport.model_validate_json(
        review_path.read_text(encoding="utf-8")
    )

    expected_source = comparison_path.as_posix()

    if review_report.source_report != expected_source:
        raise ValueError(
            "Review source_report does not match the comparison report path"
        )

    return build_comparison_evaluation_dataset(
        comparison,
        review_report,
        require_complete=require_complete,
    )
