"""Tests for evidence validation in paper comparison."""

import pytest

from researchpilot.research.models import (
    ComparisonCitationDraft,
    ComparisonObservationDraft,
    PaperComparisonLLMResponse,
)
from researchpilot.research.ollama_provider import (
    _validate_numeric_claim_support,
)


def make_response(observation: str) -> PaperComparisonLLMResponse:
    return PaperComparisonLLMResponse(
        observations=[
            ComparisonObservationDraft(
                dimension="results",
                observation=observation,
                observation_type="reported_fact",
                comparison_scope="single_paper",
                citations=[
                    ComparisonCitationDraft(evidence_id="E1"),
                ],
            )
        ],
        insufficient_evidence_dimensions=[],
    )


def test_supported_numeric_claim_passes():
    response = make_response("The model achieved BLEU 28.4.")
    _validate_numeric_claim_support(
        response,
        {"E1": "The model achieved a BLEU score of 28.4."},
    )


def test_unsupported_learning_rate_is_rejected():
    response = make_response("The model used a learning rate of 2e-5.")
    with pytest.raises(ValueError, match="2e-5"):
        _validate_numeric_claim_support(
            response,
            {"E1": "The model was trained for 100000 steps."},
        )


def test_numeric_claim_can_be_supported_by_another_cited_passage():
    response = PaperComparisonLLMResponse(
        observations=[
            ComparisonObservationDraft(
                dimension="results",
                observation="The model achieved BLEU 28.4 and 41.0.",
                observation_type="reported_fact",
                comparison_scope="single_paper",
                citations=[
                    ComparisonCitationDraft(evidence_id="E1"),
                    ComparisonCitationDraft(evidence_id="E2"),
                ],
            )
        ],
        insufficient_evidence_dimensions=[],
    )
    _validate_numeric_claim_support(
        response,
        {
            "E1": "The model achieved BLEU 28.4.",
            "E2": "The model achieved BLEU 41.0 on another task.",
        },
    )


def test_non_numeric_claim_is_not_rejected_by_numeric_gate():
    response = make_response("The architecture uses self-attention.")
    _validate_numeric_claim_support(
        response,
        {"E1": "The architecture relies on self-attention."},
    )


def test_comma_formatted_numbers_are_normalized():
    response = make_response("Training used 1000 steps.")
    _validate_numeric_claim_support(
        response,
        {"E1": "Training used 1,000 steps."},
    )


def test_section_number_is_not_treated_as_scientific_value():
    response = make_response(
        "Section 1 introduces the Transformer architecture."
    )
    _validate_numeric_claim_support(
        response,
        {"E1": "The Transformer architecture relies on attention."},
    )


def test_scientific_notation_is_still_detected():
    response = make_response("The learning rate was 2e-5.")
    with pytest.raises(ValueError, match="2e-5"):
        _validate_numeric_claim_support(
            response,
            {"E1": "The model was trained for 100000 steps."},
        )
