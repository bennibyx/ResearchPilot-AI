import pytest

from researchpilot.evaluation.nli.metrics import (
    evaluate_nli_predictions,
)


def test_nli_metrics_calculate_classification_accuracy():
    result = evaluate_nli_predictions(
        expected=[
            "entailment",
            "contradiction",
            "neutral",
            "entailment",
        ],
        predicted=[
            "entailment",
            "contradiction",
            "entailment",
            "neutral",
        ],
    )

    assert result.total_examples == 4
    assert result.correct_predictions == 2
    assert result.accuracy == pytest.approx(0.5)
    assert result.macro_f1 == pytest.approx(0.5)


def test_nli_metrics_detect_false_acceptance():
    result = evaluate_nli_predictions(
        expected=["neutral", "contradiction"],
        predicted=["entailment", "contradiction"],
    )

    assert result.false_acceptance_count == 1
    assert result.false_acceptance_rate == pytest.approx(0.5)


def test_nli_metrics_detect_false_rejection():
    result = evaluate_nli_predictions(
        expected=["entailment", "entailment"],
        predicted=["neutral", "entailment"],
    )

    assert result.false_rejection_count == 1
    assert result.false_rejection_rate == pytest.approx(0.5)


def test_nli_metrics_calculate_per_class_precision_recall():
    result = evaluate_nli_predictions(
        expected=["entailment", "neutral"],
        predicted=["entailment", "entailment"],
    )

    assert result.class_metrics["entailment"].precision == 0.5
    assert result.class_metrics["entailment"].recall == 1.0
    assert result.class_metrics["neutral"].recall == 0.0


def test_nli_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_nli_predictions(
            ["entailment"],
            ["neutral", "contradiction"],
        )


def test_nli_metrics_reject_empty_inputs():
    with pytest.raises(ValueError, match="At least one"):
        evaluate_nli_predictions([], [])


def test_nli_metrics_reject_invalid_labels():
    with pytest.raises(ValueError, match="Invalid NLI label"):
        evaluate_nli_predictions(
            ["supported"],
            ["entailment"],
        )


def test_false_acceptance_rate_is_none_without_unsupported_examples():
    result = evaluate_nli_predictions(
        expected=["entailment", "entailment"],
        predicted=["entailment", "neutral"],
    )

    assert result.false_acceptance_rate is None


def test_false_rejection_rate_is_none_without_supported_examples():
    result = evaluate_nli_predictions(
        expected=["neutral", "contradiction"],
        predicted=["neutral", "entailment"],
    )

    assert result.false_rejection_rate is None


def test_nli_confusion_matrix_has_correct_order_and_counts():
    result = evaluate_nli_predictions(
        expected=[
            "entailment",
            "contradiction",
            "neutral",
            "entailment",
        ],
        predicted=[
            "entailment",
            "neutral",
            "neutral",
            "contradiction",
        ],
    )

    assert list(result.confusion_matrix) == [
        "entailment",
        "contradiction",
        "neutral",
    ]

    assert result.confusion_matrix == {
        "entailment": {
            "entailment": 1,
            "contradiction": 1,
            "neutral": 0,
        },
        "contradiction": {
            "entailment": 0,
            "contradiction": 0,
            "neutral": 1,
        },
        "neutral": {
            "entailment": 0,
            "contradiction": 0,
            "neutral": 1,
        },
    }
