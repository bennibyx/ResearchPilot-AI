"""Metrics for evaluating human-reviewed research comparisons."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.evaluation.comparison_runner import (
    ComparisonEvaluationDataset,
    load_comparison_evaluation_dataset,
)


class ComparisonEvaluationMetrics(BaseModel):
    """Human-review outcome counts and rates for a comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_observations: int = Field(ge=0)
    reviewed_observations: int = Field(ge=0)
    unreviewed_observations: int = Field(ge=0)

    supported_count: int = Field(ge=0)
    partially_supported_count: int = Field(ge=0)
    unsupported_count: int = Field(ge=0)
    insufficient_evidence_count: int = Field(ge=0)

    review_coverage: float = Field(ge=0.0, le=1.0)
    supported_rate: float = Field(ge=0.0, le=1.0)
    partially_supported_rate: float = Field(ge=0.0, le=1.0)
    unsupported_rate: float = Field(ge=0.0, le=1.0)
    insufficient_evidence_rate: float = Field(ge=0.0, le=1.0)


def evaluate_comparison(
    dataset: ComparisonEvaluationDataset,
) -> ComparisonEvaluationMetrics:
    """Calculate outcome rates from validated human-reviewed observations.

    Supported, partially supported and unsupported rates use only
    evaluable verdicts as their denominator.

    Insufficient-evidence rate uses all reviewed observations.
    Not-reviewed observations are excluded from all verdict counts.
    """

    if not isinstance(dataset, ComparisonEvaluationDataset):
        raise TypeError(
            "dataset must be a ComparisonEvaluationDataset"
        )

    counts = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
        "insufficient_evidence": 0,
    }

    for record in dataset.records:
        outcome = record.human_outcome

        if outcome == "not_reviewed":
            continue

        counts[outcome] += 1

    reviewed_count = sum(counts.values())
    evaluable_count = (
        counts["supported"]
        + counts["partially_supported"]
        + counts["unsupported"]
    )

    def rate(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    return ComparisonEvaluationMetrics(
        total_observations=dataset.total_observations,
        reviewed_observations=dataset.reviewed_observations,
        unreviewed_observations=len(
            dataset.unreviewed_observation_indexes
        ),
        supported_count=counts["supported"],
        partially_supported_count=counts["partially_supported"],
        unsupported_count=counts["unsupported"],
        insufficient_evidence_count=counts["insufficient_evidence"],
        review_coverage=dataset.review_coverage,
        supported_rate=rate(counts["supported"], evaluable_count),
        partially_supported_rate=rate(
            counts["partially_supported"],
            evaluable_count,
        ),
        unsupported_rate=rate(
            counts["unsupported"],
            evaluable_count,
        ),
        insufficient_evidence_rate=rate(
            counts["insufficient_evidence"],
            reviewed_count,
        ),
    )



def evaluate_comparison_files(
    comparison_path: str | Path,
    review_path: str | Path,
    *,
    require_complete: bool = False,
) -> ComparisonEvaluationMetrics:
    """Load comparison and human-review files, then calculate metrics."""

    dataset = load_comparison_evaluation_dataset(
        comparison_path,
        review_path,
        require_complete=require_complete,
    )
    return evaluate_comparison(dataset)
