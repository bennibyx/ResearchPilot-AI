"""Tests for human-reviewed comparison evaluation metrics."""

import pytest

from researchpilot.evaluation.comparison_metrics import evaluate_comparison
from researchpilot.evaluation.comparison_runner import (
    ComparisonEvaluationDataset,
    ComparisonEvaluationRecord,
)


def make_record(index: int, outcome: str) -> ComparisonEvaluationRecord:
    return ComparisonEvaluationRecord(
        observation_index=index,
        dimension="results",
        observation_text=f"Observation {index}",
        evidence_ids=[f"E{index}"],
        human_outcome=outcome,
        human_explanation=f"Human review: {outcome}",
    )


def test_calculates_outcome_counts_and_rates():
    dataset = ComparisonEvaluationDataset(
        total_observations=7,
        reviewed_observations=5,
        unreviewed_observation_indexes=[6, 7],
        records=[
            make_record(1, "supported"),
            make_record(2, "supported"),
            make_record(3, "partially_supported"),
            make_record(4, "unsupported"),
            make_record(5, "insufficient_evidence"),
        ],
    )

    metrics = evaluate_comparison(dataset)

    assert metrics.total_observations == 7
    assert metrics.reviewed_observations == 5
    assert metrics.unreviewed_observations == 2
    assert metrics.review_coverage == pytest.approx(5 / 7)

    assert metrics.supported_count == 2
    assert metrics.partially_supported_count == 1
    assert metrics.unsupported_count == 1
    assert metrics.insufficient_evidence_count == 1

    # These three rates exclude insufficient-evidence verdicts.
    assert metrics.supported_rate == pytest.approx(2 / 4)
    assert metrics.partially_supported_rate == pytest.approx(1 / 4)
    assert metrics.unsupported_rate == pytest.approx(1 / 4)

    # This rate includes every reviewed verdict.
    assert metrics.insufficient_evidence_rate == pytest.approx(1 / 5)


def test_insufficient_evidence_is_not_counted_as_evaluable():
    dataset = ComparisonEvaluationDataset(
        total_observations=1,
        reviewed_observations=1,
        unreviewed_observation_indexes=[],
        records=[make_record(1, "insufficient_evidence")],
    )

    metrics = evaluate_comparison(dataset)

    assert metrics.supported_rate == 0.0
    assert metrics.partially_supported_rate == 0.0
    assert metrics.unsupported_rate == 0.0
    assert metrics.insufficient_evidence_rate == 1.0


def test_empty_dataset_returns_zero_rates():
    dataset = ComparisonEvaluationDataset(
        total_observations=0,
        reviewed_observations=0,
        unreviewed_observation_indexes=[],
        records=[],
    )

    metrics = evaluate_comparison(dataset)

    assert metrics.review_coverage == 0.0
    assert metrics.supported_rate == 0.0
    assert metrics.partially_supported_rate == 0.0
    assert metrics.unsupported_rate == 0.0
    assert metrics.insufficient_evidence_rate == 0.0


def test_rejects_wrong_dataset_type():
    with pytest.raises(TypeError, match="ComparisonEvaluationDataset"):
        evaluate_comparison({})
