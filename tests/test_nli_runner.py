import math

import pytest

from researchpilot.evaluation.nli.benchmark import (
    NLIExample,
    NLIBenchmarkDataset,
)
from researchpilot.evaluation.nli.runner import (
    normalize_label_mapping,
    predict_logits,
)


VALID_MAPPING = {
    0: "contradiction",
    1: "entailment",
    2: "neutral",
}


def make_dataset():
    example = NLIExample(
        example_id="nli-test-001",
        category="direct_support",
        document_title="Test paper",
        evidence="The paper evaluates the proposed method.",
        claim="The proposed method was evaluated.",
        expected_label="entailment",
        difficulty="easy",
        source_type="controlled",
    )

    return NLIBenchmarkDataset(
        dataset_id="test_dataset",
        version="1.0.0",
        description="Runner unit-test dataset.",
        examples=[example],
    )


class FakeOutput:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeModel:
    def __init__(self, output):
        self.output = output
        self.received_pairs = None
        self.received_kwargs = None

    def predict(self, pairs, **kwargs):
        self.received_pairs = pairs
        self.received_kwargs = kwargs
        return FakeOutput(self.output)


def test_normalize_label_mapping_accepts_valid_mapping():
    assert normalize_label_mapping(VALID_MAPPING) == VALID_MAPPING


def test_normalize_label_mapping_rejects_missing_label():
    with pytest.raises(ValueError, match="Unexpected model labels"):
        normalize_label_mapping({
            0: "contradiction",
            1: "entailment",
            2: "positive",
        })


def test_normalize_label_mapping_rejects_wrong_output_ids():
    with pytest.raises(ValueError, match="Expected model output IDs"):
        normalize_label_mapping({
            1: "contradiction",
            2: "entailment",
            3: "neutral",
        })


def test_predict_logits_returns_raw_logits():
    model = FakeModel([[1.5, 3.2, -0.7]])
    dataset = make_dataset()

    result = predict_logits(model, dataset, batch_size=2)

    assert result == [[1.5, 3.2, -0.7]]
    assert model.received_pairs == [
        (
            "The paper evaluates the proposed method.",
            "The proposed method was evaluated.",
        )
    ]
    assert model.received_kwargs["apply_softmax"] is False
    assert model.received_kwargs["convert_to_numpy"] is True
    assert model.received_kwargs["batch_size"] == 2


def test_predict_logits_rejects_non_positive_batch_size():
    model = FakeModel([[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError, match="batch_size must be positive"):
        predict_logits(model, make_dataset(), batch_size=0)

    assert model.received_pairs is None


def test_predict_logits_rejects_wrong_prediction_count():
    model = FakeModel([])

    with pytest.raises(ValueError, match="different number of predictions"):
        predict_logits(model, make_dataset())


def test_predict_logits_rejects_wrong_number_of_logits():
    model = FakeModel([[1.0, 2.0]])

    with pytest.raises(ValueError, match="Expected 3 logits"):
        predict_logits(model, make_dataset())


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_predict_logits_rejects_non_finite_values(invalid_value):
    model = FakeModel([[1.0, invalid_value, 3.0]])

    with pytest.raises(ValueError, match="non-finite logits"):
        predict_logits(model, make_dataset())
