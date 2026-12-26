"""Tests for AI–human semantic agreement metrics."""

import pytest

from researchpilot.evaluation.semantic_agreement import (
    SemanticAgreementDataset,
    SemanticAgreementRecord,
)
from researchpilot.evaluation.semantic_agreement_metrics import (
    AGREEMENT_OUTCOMES,
    evaluate_semantic_agreement,
)


def make_record(index, human, semantic):
    return SemanticAgreementRecord(
        observation_index=index,
        dimension="methodology",
        observation_text=f"Research observation {index}.",
        evidence_ids=[f"E{index}"],
        human_outcome=human,
        semantic_outcome=semantic,
        human_explanation="Human review explanation.",
        semantic_explanation="Semantic verification explanation.",
    )


def make_dataset(records, total=4, unreviewed=None, verification_errors=None):
    unreviewed = unreviewed or []
    verification_errors = verification_errors or []

    return SemanticAgreementDataset(
        provider="ollama",
        model="qwen3:1.7b",
        total_observations=total,
        compared_observations=len(records),
        unreviewed_observation_indexes=unreviewed,
        verification_error_observation_indexes=verification_errors,
        records=records,
    )


def test_calculates_agreement_and_disagreement_counts():
    dataset = make_dataset(
        [
            make_record(1, "supported", "supported"),
            make_record(2, "unsupported", "supported"),
            make_record(3, "partially_supported", "partially_supported"),
            make_record(4, "insufficient_evidence", "unsupported"),
        ]
    )

    metrics = evaluate_semantic_agreement(dataset)

    assert metrics.total_observations == 4
    assert metrics.compared_observations == 4
    assert metrics.agreement_count == 2
    assert metrics.disagreement_count == 2
    assert metrics.agreement_rate == 0.5


def test_confusion_matrix_uses_human_rows_and_ai_columns():
    dataset = make_dataset(
        [
            make_record(1, "supported", "supported"),
            make_record(2, "unsupported", "supported"),
            make_record(3, "unsupported", "unsupported"),
        ],
        total=3,
    )

    metrics = evaluate_semantic_agreement(dataset)
    matrix = metrics.confusion_matrix

    assert matrix["supported"]["supported"] == 1
    assert matrix["unsupported"]["supported"] == 1
    assert matrix["unsupported"]["unsupported"] == 1
    assert matrix["partially_supported"]["supported"] == 0

    assert set(matrix) == set(AGREEMENT_OUTCOMES)
    assert all(set(row) == set(AGREEMENT_OUTCOMES) for row in matrix.values())


def test_calculates_human_and_semantic_verdict_counts():
    dataset = make_dataset(
        [
            make_record(1, "supported", "supported"),
            make_record(2, "unsupported", "supported"),
            make_record(3, "unsupported", "unsupported"),
        ],
        total=3,
    )

    metrics = evaluate_semantic_agreement(dataset)

    assert metrics.human_verdict_counts["supported"] == 1
    assert metrics.human_verdict_counts["unsupported"] == 2
    assert metrics.semantic_verdict_counts["supported"] == 2
    assert metrics.semantic_verdict_counts["unsupported"] == 1


def test_unreviewed_observations_are_not_included():
    dataset = make_dataset(
        [make_record(1, "supported", "supported")],
        total=2,
        unreviewed=[2],
    )

    metrics = evaluate_semantic_agreement(dataset)

    assert metrics.total_observations == 2
    assert metrics.compared_observations == 1
    assert metrics.unreviewed_observations == 1
    assert metrics.agreement_count == 1
    assert metrics.agreement_rate == 1.0


def test_empty_comparison_returns_zero_agreement_rate():
    dataset = make_dataset([], total=0)

    metrics = evaluate_semantic_agreement(dataset)

    assert metrics.compared_observations == 0
    assert metrics.agreement_count == 0
    assert metrics.disagreement_count == 0
    assert metrics.agreement_rate == 0.0


def test_wrong_input_type_is_rejected():
    with pytest.raises(TypeError, match="SemanticAgreementDataset"):
        evaluate_semantic_agreement({})



def test_verification_errors_are_counted_but_excluded_from_agreement():
    dataset = make_dataset(
        [make_record(1, "supported", "supported")],
        total=2,
        verification_errors=[2],
    )

    metrics = evaluate_semantic_agreement(dataset)

    assert metrics.total_observations == 2
    assert metrics.compared_observations == 1
    assert metrics.verification_error_observations == 1
    assert metrics.agreement_count == 1
    assert metrics.disagreement_count == 0
    assert metrics.agreement_rate == 1.0
