"""Metrics for evaluating natural language inference predictions."""

from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field


NLILabel = Literal["entailment", "contradiction", "neutral"]

NLI_LABELS: tuple[NLILabel, ...] = (
    "entailment",
    "contradiction",
    "neutral",
)


class ClassMetrics(BaseModel):
    """Precision, recall and F1 for one NLI class."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    support: int = Field(ge=0)


class NLIEvaluationMetrics(BaseModel):
    """Classification metrics for an NLI benchmark run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_examples: int = Field(ge=1)
    correct_predictions: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    class_metrics: dict[str, ClassMetrics]
    confusion_matrix: dict[str, dict[str, int]]
    false_acceptance_count: int = Field(ge=0)
    false_rejection_count: int = Field(ge=0)
    false_acceptance_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_rejection_rate: float | None = Field(default=None, ge=0.0, le=1.0)


def evaluate_nli_predictions(
    expected: Sequence[NLILabel],
    predicted: Sequence[NLILabel],
) -> NLIEvaluationMetrics:
    """Evaluate predictions against manually assigned NLI labels.

    False acceptance:
        Expected label is contradiction or neutral, but prediction
        is entailment.

    False rejection:
        Expected label is entailment, but prediction is contradiction
        or neutral.

    False acceptance rate denominator:
        All examples that should not be accepted.

    False rejection rate denominator:
        All examples that should be accepted.
    """

    if len(expected) != len(predicted):
        raise ValueError(
            "Expected and predicted labels must have equal lengths"
        )

    if not expected:
        raise ValueError("At least one prediction is required")

    for label in [*expected, *predicted]:
        if label not in NLI_LABELS:
            raise ValueError(f"Invalid NLI label: {label}")

    confusion = {
        actual: {guess: 0 for guess in NLI_LABELS}
        for actual in NLI_LABELS
    }

    for actual, guess in zip(expected, predicted):
        confusion[actual][guess] += 1

    class_metrics = {}

    for label in NLI_LABELS:
        true_positive = confusion[label][label]

        false_positive = sum(
            confusion[actual][label]
            for actual in NLI_LABELS
            if actual != label
        )

        false_negative = sum(
            confusion[label][guess]
            for guess in NLI_LABELS
            if guess != label
        )

        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative

        precision = (
            true_positive / precision_denominator
            if precision_denominator else 0.0
        )

        recall = (
            true_positive / recall_denominator
            if recall_denominator else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        class_metrics[label] = ClassMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            support=recall_denominator,
        )

    total = len(expected)
    correct = sum(
        confusion[label][label]
        for label in NLI_LABELS
    )

    unsupported_count = sum(
        1 for label in expected if label != "entailment"
    )

    supported_count = sum(
        1 for label in expected if label == "entailment"
    )

    false_acceptance = sum(
        1 for actual, guess in zip(expected, predicted)
        if actual != "entailment" and guess == "entailment"
    )

    false_rejection = sum(
        1 for actual, guess in zip(expected, predicted)
        if actual == "entailment" and guess != "entailment"
    )

    return NLIEvaluationMetrics(
        total_examples=total,
        correct_predictions=correct,
        accuracy=correct / total,
        macro_f1=sum(
            metric.f1 for metric in class_metrics.values()
        ) / len(NLI_LABELS),
        class_metrics=class_metrics,
        confusion_matrix=confusion,
        false_acceptance_count=false_acceptance,
        false_rejection_count=false_rejection,
        false_acceptance_rate=(
            false_acceptance / unsupported_count
            if unsupported_count else None
        ),
        false_rejection_rate=(
            false_rejection / supported_count
            if supported_count else None
        ),
    )
