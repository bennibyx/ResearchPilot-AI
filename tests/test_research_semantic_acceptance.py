"""Tests for the semantic acceptance gate."""

import pytest

from researchpilot.research.models import ExtractionRejection

from researchpilot.research.semantic_acceptance import (
    build_semantically_accepted_comparison,
)
from researchpilot.research.semantic_verification import (
    SemanticVerificationReport,
)

from test_research_semantic_verification import (
    make_comparison,
    make_verification,
)


def make_report_with_outcomes(comparison, verifications):
    return SemanticVerificationReport(
        comparison_document_ids=comparison.document_ids,
        provider="test-provider",
        model="test-model",
        verifications=verifications,
    )


def test_accepts_supported_and_rejects_insufficient_observations():
    comparison = make_comparison()

    report = make_report_with_outcomes(
        comparison,
        [
            make_verification(comparison, 1),
            make_verification(
                comparison,
                2,
                outcome="insufficient_evidence",
                supported_aspects=[],
                insufficient_aspects=[
                    "The cited passage does not establish the claim."
                ],
                explanation="Insufficient evidence.",
            ),
        ],
    )

    result = build_semantically_accepted_comparison(comparison, report)

    assert len(result.comparison.observations) == 1
    assert result.comparison.observations[0].dimension == "methodology"

    assert len(result.rejected_observations) == 1
    assert result.rejected_observations[0].observation_index == 2
    assert (
        result.rejected_observations[0].verification_outcome
        == "insufficient_evidence"
    )

    assert "methodology" not in (
        result.comparison.insufficient_evidence_dimensions
    )
    assert "results" in result.comparison.insufficient_evidence_dimensions


def test_recalculates_per_paper_coverage_from_accepted_citations():
    comparison = make_comparison()

    report = make_report_with_outcomes(
        comparison,
        [
            make_verification(comparison, 1),
            make_verification(
                comparison,
                2,
                outcome="unsupported",
                supported_aspects=[],
                unsupported_aspects=[
                    "The cited passage contradicts the claim."
                ],
                explanation="The claim is unsupported.",
            ),
        ],
    )

    result = build_semantically_accepted_comparison(comparison, report)

    coverage = {
        item.document_id: set(item.insufficient_evidence_dimensions)
        for item in result.comparison.paper_coverage
    }

    assert set(coverage) == {"paper-1", "paper-2"}

    # The accepted methodology observation cites paper-1.
    assert "methodology" not in coverage["paper-1"]

    # The rejected results observation cannot count as coverage.
    assert "results" in coverage["paper-1"]

    # No accepted observation cites paper-2.
    assert coverage["paper-2"] == {
        "research_objective",
        "methodology",
        "dataset",
        "experimental_setup",
        "evaluation_metric",
        "results",
        "limitations",
    }


def test_rejects_partially_supported_observation():
    comparison = make_comparison()

    report = make_report_with_outcomes(
        comparison,
        [
            make_verification(
                comparison,
                1,
                outcome="partially_supported",
                supported_aspects=["One aspect is supported."],
                unsupported_aspects=["Another aspect is unsupported."],
                explanation="Only partial support.",
            ),
            make_verification(comparison, 2),
        ],
    )

    result = build_semantically_accepted_comparison(comparison, report)

    assert [
        item.dimension for item in result.comparison.observations
    ] == ["results"]

    assert result.rejected_observations[0].dimension == "methodology"
    assert (
        result.rejected_observations[0].verification_outcome
        == "partially_supported"
    )


def test_preserves_original_comparison_without_mutation():
    comparison = make_comparison()
    original_observations = comparison.observations

    report = make_report_with_outcomes(
        comparison,
        [
            make_verification(comparison, 1),
            make_verification(
                comparison,
                2,
                outcome="insufficient_evidence",
                supported_aspects=[],
                insufficient_aspects=["Not enough evidence."],
            ),
        ],
    )

    result = build_semantically_accepted_comparison(comparison, report)

    assert comparison.observations == original_observations
    assert len(comparison.observations) == 2
    assert len(result.comparison.observations) == 1


def test_rejects_report_with_missing_verification():
    comparison = make_comparison()

    report = make_report_with_outcomes(
        comparison,
        [make_verification(comparison, 1)],
    )

    with pytest.raises(
        ValueError,
        match="Every comparison observation",
    ):
        build_semantically_accepted_comparison(comparison, report)


def test_rejects_all_observations_when_none_are_supported():
    comparison = make_comparison()

    report = make_report_with_outcomes(
        comparison,
        [
            make_verification(
                comparison,
                1,
                outcome="insufficient_evidence",
                supported_aspects=[],
                insufficient_aspects=["Not enough evidence."],
            ),
            make_verification(
                comparison,
                2,
                outcome="insufficient_evidence",
                supported_aspects=[],
                insufficient_aspects=["Not enough evidence."],
            ),
        ],
    )

    result = build_semantically_accepted_comparison(comparison, report)

    assert result.comparison.observations == []
    assert len(result.rejected_observations) == 2
    assert set(
        result.comparison.insufficient_evidence_dimensions
    ) == {
        "research_objective",
        "methodology",
        "dataset",
        "experimental_setup",
        "evaluation_metric",
        "results",
        "limitations",
    }


def test_semantic_acceptance_preserves_extraction_rejections():
    comparison = make_comparison()
    rejection = ExtractionRejection(
        document_id="paper-1",
        dimension="dataset",
        observation="The paper uses an unsupported dataset.",
        evidence_ids=["E1"],
        reason="The observation was rejected as a placeholder.",
    )
    comparison = comparison.model_copy(
        update={"extraction_rejections": [rejection]}
    )

    report = make_report_with_outcomes(
        comparison,
        [
            make_verification(comparison, 1),
            make_verification(
                comparison,
                2,
                outcome="insufficient_evidence",
                supported_aspects=[],
                insufficient_aspects=["Not enough evidence."],
            ),
        ],
    )

    result = build_semantically_accepted_comparison(comparison, report)

    assert result.comparison.extraction_rejections == [rejection]
    assert result.comparison.model_dump(mode="json")[
        "extraction_rejections"
    ][0]["document_id"] == "paper-1"
