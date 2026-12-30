"""Tests for the provider-independent evidence entailment contract."""

import pytest
from pydantic import ValidationError

from researchpilot.research.evidence_entailment import (
    EvidenceEntailmentResult,
)


@pytest.mark.parametrize(
    "label",
    ["entailment", "contradiction", "neutral", "error"],
)
def test_result_accepts_all_supported_labels(label):
    result = EvidenceEntailmentResult(
        label=label,
        explanation="The result has been assessed.",
    )

    assert result.label == label


def test_result_rejects_unknown_label():
    with pytest.raises(ValidationError):
        EvidenceEntailmentResult(
            label="probably_supported",
            explanation="Unrecognized result.",
        )


@pytest.mark.parametrize("explanation", ["", " ", "\n\t"])
def test_result_rejects_empty_explanation(explanation):
    with pytest.raises(ValidationError):
        EvidenceEntailmentResult(
            label="neutral",
            explanation=explanation,
        )


def test_result_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        EvidenceEntailmentResult(
            label="entailment",
            explanation="Direct support.",
            confidence=0.99,
        )


def test_result_is_immutable():
    result = EvidenceEntailmentResult(
        label="neutral",
        explanation="The passage does not establish the claim.",
    )

    with pytest.raises(ValidationError):
        result.label = "entailment"
