"""Tests for structured semantic verification of comparison evidence."""

import pytest
from pydantic import ValidationError

from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
)
from researchpilot.research.semantic_verification import (
    SemanticVerification,
    SemanticVerificationReport,
    validate_semantic_verification_report,
)


def make_comparison():
    observations = []

    for index, dimension in enumerate(
        ["methodology", "results"],
        start=1,
    ):
        citation = ResolvedCitation(
            evidence_id=f"E{index}",
            document_id="paper-1",
            document_name="Paper One",
            page_number=index,
            section_title=dimension.title(),
            chunk_id=f"chunk-{index}",
            text=f"Evidence passage {index}.",
        )

        observations.append(
            ComparisonObservation(
                dimension=dimension,
                observation=f"Research claim {index}.",
                observation_type="reported_fact",
                comparison_scope="single_paper",
                citations=[citation],
            )
        )

    return PaperComparison(
        document_ids=["paper-1", "paper-2"],
        observations=observations,
    )


def make_verification(
    comparison,
    index,
    **overrides,
):
    observation = comparison.observations[index - 1]

    values = {
        "observation_index": index,
        "dimension": observation.dimension,
        "observation_text": observation.observation,
        "evidence_ids": [
            citation.evidence_id
            for citation in observation.citations
        ],
        "outcome": "supported",
        "explanation": "The cited passage supports the claim.",
        "supported_aspects": ["The stated research approach."],
        "unsupported_aspects": [],
    }
    values.update(overrides)

    return SemanticVerification(**values)


def make_report(comparison):
    return SemanticVerificationReport(
        comparison_document_ids=comparison.document_ids,
        provider="ollama",
        model="qwen3:1.7b",
        verifications=[
            make_verification(comparison, 1),
            make_verification(comparison, 2),
        ],
    )


def test_valid_report_matches_every_comparison_observation():
    comparison = make_comparison()
    report = make_report(comparison)

    validate_semantic_verification_report(comparison, report)

    assert len(report.verifications) == 2
    assert report.verifications[0].outcome == "supported"
    assert report.verifications[1].outcome == "supported"


def test_rejects_non_comparison_input():
    report = make_report(make_comparison())

    with pytest.raises(TypeError, match="PaperComparison"):
        validate_semantic_verification_report({}, report)


def test_rejects_non_report_input():
    comparison = make_comparison()

    with pytest.raises(TypeError, match="SemanticVerificationReport"):
        validate_semantic_verification_report(comparison, {})


def test_rejects_report_with_missing_verification():
    comparison = make_comparison()
    report = SemanticVerificationReport(
        comparison_document_ids=comparison.document_ids,
        provider="ollama",
        model="qwen3:1.7b",
        verifications=[
            make_verification(comparison, 1),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Every comparison observation",
    ):
        validate_semantic_verification_report(comparison, report)


def test_rejects_report_with_extra_observation_index():
    comparison = make_comparison()
    report = SemanticVerificationReport(
        comparison_document_ids=comparison.document_ids,
        provider="ollama",
        model="qwen3:1.7b",
        verifications=[
            make_verification(comparison, 1),
            make_verification(comparison, 2),
            make_verification(
                comparison,
                2,
                observation_index=3,
            ),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Every comparison observation",
    ):
        validate_semantic_verification_report(comparison, report)


def test_rejects_mismatched_document_ids():
    comparison = make_comparison()
    report = make_report(comparison).model_copy(
        update={"comparison_document_ids": ["paper-1", "paper-3"]}
    )

    with pytest.raises(ValueError, match="document IDs do not match"):
        validate_semantic_verification_report(comparison, report)


def test_rejects_mismatched_dimension():
    comparison = make_comparison()
    report = make_report(comparison)
    changed = report.verifications[0].model_copy(
        update={"dimension": "dataset"}
    )
    report = report.model_copy(
        update={
            "verifications": [
                changed,
                report.verifications[1],
            ]
        }
    )

    with pytest.raises(ValueError, match="Dimension mismatch"):
        validate_semantic_verification_report(comparison, report)


def test_rejects_mismatched_observation_text():
    comparison = make_comparison()
    report = make_report(comparison)
    changed = report.verifications[0].model_copy(
        update={"observation_text": "A different claim."}
    )
    report = report.model_copy(
        update={
            "verifications": [
                changed,
                report.verifications[1],
            ]
        }
    )

    with pytest.raises(ValueError, match="Observation text mismatch"):
        validate_semantic_verification_report(comparison, report)


def test_rejects_mismatched_evidence_ids():
    comparison = make_comparison()
    report = make_report(comparison)
    changed = report.verifications[0].model_copy(
        update={"evidence_ids": ["E999"]}
    )
    report = report.model_copy(
        update={
            "verifications": [
                changed,
                report.verifications[1],
            ]
        }
    )

    with pytest.raises(ValueError, match="Evidence provenance mismatch"):
        validate_semantic_verification_report(comparison, report)


def test_rejects_duplicate_verification_indexes():
    comparison = make_comparison()

    with pytest.raises(
        ValidationError,
        match="only one verification",
    ):
        SemanticVerificationReport(
            comparison_document_ids=comparison.document_ids,
            provider="ollama",
            model="qwen3:1.7b",
            verifications=[
                make_verification(comparison, 1),
                make_verification(
                    comparison,
                    1,
                    outcome="unsupported",
                    unsupported_aspects=[
                        "The claimed performance improvement."
                    ],
                ),
            ],
        )


@pytest.mark.parametrize(
    "evidence_ids",
    [
        [" "],
        ["E1", "E1"],
    ],
)
def test_rejects_empty_or_duplicate_evidence_ids(evidence_ids):
    comparison = make_comparison()

    with pytest.raises(ValidationError):
        make_verification(
            comparison,
            1,
            evidence_ids=evidence_ids,
        )


def test_rejects_invalid_verification_outcome():
    comparison = make_comparison()

    with pytest.raises(ValidationError):
        make_verification(
            comparison,
            1,
            outcome="maybe",
        )


def test_rejects_extra_fields():
    comparison = make_comparison()

    with pytest.raises(ValidationError):
        make_verification(
            comparison,
            1,
            unsupported_extra_field="not allowed",
        )


def test_accepts_all_defined_verification_outcomes():
    comparison = make_comparison()
    valid_aspects = {
        "supported": {
            "supported_aspects": ["The stated research approach."],
        },
        "partially_supported": {
            "supported_aspects": ["The stated research approach."],
            "unsupported_aspects": ["The claimed performance improvement."],
        },
        "unsupported": {
            "unsupported_aspects": ["The claimed performance improvement."],
        },
        "insufficient_evidence": {
            "insufficient_aspects": ["The claimed dataset details."],
        },
    }

    for outcome, aspects in valid_aspects.items():
        verification = make_verification(
            comparison,
            1,
            outcome=outcome,
            **aspects,
        )
        assert verification.outcome == outcome


def test_accepts_partial_support_with_insufficient_aspects():
    comparison = make_comparison()

    verification = make_verification(
        comparison,
        1,
        outcome="partially_supported",
        supported_aspects=["The stated research approach."],
        insufficient_aspects=["The claimed dataset details."],
    )

    assert verification.supported_aspects
    assert verification.insufficient_aspects


def test_rejects_supported_verdict_without_supported_aspects():
    comparison = make_comparison()
    with pytest.raises(ValidationError, match="must identify supported"):
        make_verification(
            comparison, 1, outcome="supported",
            supported_aspects=[], unsupported_aspects=[],
        )


def test_rejects_partially_supported_verdict_without_required_aspects():
    comparison = make_comparison()
    invalid_aspects = [
        {
            "supported_aspects": [],
            "unsupported_aspects": ["The claimed performance improvement."],
        },
        {
            "supported_aspects": ["The stated research approach."],
            "unsupported_aspects": [],
            "insufficient_aspects": [],
        },
    ]

    for aspects in invalid_aspects:
        with pytest.raises(
            ValidationError,
            match="must identify supported aspects",
        ):
            make_verification(
                comparison, 1, outcome="partially_supported", **aspects,
            )


def test_rejects_unsupported_verdict_without_unsupported_aspects():
    comparison = make_comparison()

    with pytest.raises(ValidationError, match="must identify unsupported"):
        make_verification(
            comparison, 1, outcome="unsupported",
            supported_aspects=[], unsupported_aspects=[],
        )


def test_request_builder_includes_only_observation_citations():
    from researchpilot.research.semantic_verification import (
        build_semantic_verification_requests,
    )

    comparison = make_comparison()

    requests = build_semantic_verification_requests(comparison)

    assert len(requests) == 2

    first_request = requests[0]
    assert first_request.observation_index == 1
    assert first_request.dimension == "methodology"
    assert first_request.observation_text == "Research claim 1."
    assert [item.evidence_id for item in first_request.evidence] == ["E1"]
    assert first_request.evidence[0].text == "Evidence passage 1."

    second_request = requests[1]
    assert second_request.observation_index == 2
    assert second_request.dimension == "results"
    assert [item.evidence_id for item in second_request.evidence] == ["E2"]

    assert "E2" not in [
        item.evidence_id for item in first_request.evidence
    ]


def test_request_builder_preserves_cross_paper_citations():
    from researchpilot.research.semantic_verification import (
        build_semantic_verification_requests,
    )

    citations = [
        ResolvedCitation(
            evidence_id="E1",
            document_id="paper-1",
            document_name="Paper One",
            page_number=2,
            section_title="Methodology",
            chunk_id="chunk-1",
            text="Paper One uses full attention.",
        ),
        ResolvedCitation(
            evidence_id="E2",
            document_id="paper-2",
            document_name="Paper Two",
            page_number=4,
            section_title="Methodology",
            chunk_id="chunk-2",
            text="Paper Two uses sliding window attention.",
        ),
    ]

    observation = ComparisonObservation(
        dimension="methodology",
        observation="The papers use different attention mechanisms.",
        observation_type="reported_fact",
        comparison_scope="cross_paper",
        citations=citations,
    )

    comparison = PaperComparison(
        document_ids=["paper-1", "paper-2"],
        observations=[observation],
    )

    requests = build_semantic_verification_requests(comparison)

    assert len(requests) == 1

    request = requests[0]
    assert request.comparison_scope == "cross_paper"
    assert [item.evidence_id for item in request.evidence] == ["E1", "E2"]
    assert [item.document_id for item in request.evidence] == [
        "paper-1",
        "paper-2",
    ]


def test_request_builder_rejects_wrong_input_type():
    from researchpilot.research.semantic_verification import (
        build_semantic_verification_requests,
    )

    with pytest.raises(TypeError, match="PaperComparison"):
        build_semantic_verification_requests({})
