"""Tests for structured human evidence reviews."""

import pytest
from pydantic import ValidationError

from researchpilot.research.evidence_review import (
    EvidenceReviewReport,
    ObservationEvidenceReview,
)


def make_review(
    index=1,
    outcome="supported",
    dimension="methodology",
    evidence_ids=None,
):
    return ObservationEvidenceReview(
        observation_index=index,
        dimension=dimension,
        observation_text="The paper describes its research approach.",
        evidence_ids=["E1"] if evidence_ids is None else evidence_ids,
        outcome=outcome,
        explanation="The cited passage directly supports the claim.",
    )


def test_valid_review():
    review = make_review()

    assert review.observation_index == 1
    assert review.dimension == "methodology"
    assert review.evidence_ids == ["E1"]
    assert review.outcome == "supported"


@pytest.mark.parametrize(
    "outcome",
    [
        "supported",
        "partially_supported",
        "unsupported",
        "insufficient_evidence",
        "not_reviewed",
    ],
)
def test_all_review_outcomes_are_valid(outcome):
    review = make_review(outcome=outcome)

    assert review.outcome == outcome


def test_invalid_outcome_is_rejected():
    with pytest.raises(ValidationError):
        make_review(outcome="probably_supported")


def test_empty_explanation_is_rejected():
    with pytest.raises(ValidationError):
        ObservationEvidenceReview(
            observation_index=1,
            dimension="methodology",
            observation_text="A research claim.",
            evidence_ids=["E1"],
            outcome="supported",
            explanation="",
        )


def test_observation_index_must_be_positive():
    with pytest.raises(ValidationError):
        make_review(index=0)


def test_empty_observation_text_is_rejected():
    with pytest.raises(ValidationError):
        ObservationEvidenceReview(
            observation_index=1,
            dimension="methodology",
            observation_text="",
            evidence_ids=["E1"],
            outcome="supported",
            explanation="The passage supports the claim.",
        )


def test_empty_evidence_ids_are_rejected():
    with pytest.raises(ValidationError):
        make_review(evidence_ids=[])


def test_duplicate_evidence_ids_are_rejected():
    with pytest.raises(ValidationError):
        make_review(evidence_ids=["E1", "E1"])


def test_review_report_lookup():
    report = EvidenceReviewReport(
        source_report="comparison_v17.json",
        reviews=[
            make_review(index=1),
            make_review(index=3, outcome="unsupported"),
        ],
    )

    assert report.get_review(1).outcome == "supported"
    assert report.get_review(3).outcome == "unsupported"
    assert report.get_review(2) is None


def test_review_report_rejects_duplicate_indexes():
    with pytest.raises(ValidationError):
        EvidenceReviewReport(
            source_report="comparison_v17.json",
            reviews=[
                make_review(index=1),
                make_review(index=1, outcome="unsupported"),
            ],
        )


def test_review_report_is_immutable():
    report = EvidenceReviewReport(
        source_report="comparison_v17.json",
        reviews=[make_review()],
    )

    with pytest.raises(ValidationError):
        report.source_report = "another_report.json"


def make_comparison(citations=None):
    from researchpilot.rag.citation_resolver import ResolvedCitation
    from researchpilot.research.models import (
        ComparisonObservation,
        PaperComparison,
    )

    if citations is None:
        citations = [
            ResolvedCitation(
                evidence_id="E1",
                document_id="paper-1",
                document_name="Paper One",
                page_number=2,
                section_title="Methodology",
                chunk_id="chunk-1",
                text="The paper describes its research approach.",
            )
        ]

    observation = ComparisonObservation(
        dimension="methodology",
        observation="The paper describes its research approach.",
        observation_type="reported_fact",
        comparison_scope="single_paper",
        citations=citations,
    )

    return PaperComparison(
        document_ids=["paper-1", "paper-2"],
        observations=[observation],
    )


def test_factory_derives_review_from_comparison():
    from researchpilot.research.evidence_review import (
        build_observation_evidence_review,
    )

    comparison = make_comparison()

    review = build_observation_evidence_review(
        comparison=comparison,
        observation_index=1,
        outcome="supported",
        explanation="The cited passage supports the observation.",
    )

    assert review.observation_index == 1
    assert review.dimension == "methodology"
    assert review.observation_text == (
        "The paper describes its research approach."
    )
    assert review.evidence_ids == ["E1"]


def test_factory_rejects_wrong_comparison_type():
    from researchpilot.research.evidence_review import (
        build_observation_evidence_review,
    )

    with pytest.raises(TypeError):
        build_observation_evidence_review(
            comparison="not a comparison",
            observation_index=1,
            outcome="supported",
            explanation="A review explanation.",
        )


@pytest.mark.parametrize("index", [0, -1])
def test_factory_rejects_non_positive_observation_index(index):
    from researchpilot.research.evidence_review import (
        build_observation_evidence_review,
    )

    with pytest.raises(ValueError, match="positive"):
        build_observation_evidence_review(
            comparison=make_comparison(),
            observation_index=index,
            outcome="supported",
            explanation="A review explanation.",
        )


def test_factory_rejects_out_of_range_observation_index():
    from researchpilot.research.evidence_review import (
        build_observation_evidence_review,
    )

    with pytest.raises(ValueError, match="outside the comparison"):
        build_observation_evidence_review(
            comparison=make_comparison(),
            observation_index=2,
            outcome="supported",
            explanation="A review explanation.",
        )


def test_factory_rejects_empty_evidence_id():
    from researchpilot.rag.citation_resolver import ResolvedCitation
    from researchpilot.research.evidence_review import (
        build_observation_evidence_review,
    )

    citation = ResolvedCitation(
        evidence_id=" ",
        document_id="paper-1",
        document_name="Paper One",
        page_number=2,
        section_title="Methodology",
        chunk_id="chunk-1",
        text="A source passage.",
    )

    with pytest.raises(ValueError, match="empty evidence ID"):
        build_observation_evidence_review(
            comparison=make_comparison([citation]),
            observation_index=1,
            outcome="supported",
            explanation="A review explanation.",
        )


def test_factory_rejects_duplicate_evidence_ids():
    from researchpilot.rag.citation_resolver import ResolvedCitation
    from researchpilot.research.evidence_review import (
        build_observation_evidence_review,
    )

    citations = [
        ResolvedCitation(
            evidence_id="E1",
            document_id="paper-1",
            document_name="Paper One",
            page_number=2,
            section_title="Methodology",
            chunk_id="chunk-1",
            text="First passage.",
        ),
        ResolvedCitation(
            evidence_id="E1",
            document_id="paper-1",
            document_name="Paper One",
            page_number=3,
            section_title="Methodology",
            chunk_id="chunk-2",
            text="Second passage.",
        ),
    ]

    with pytest.raises(ValueError, match="duplicate evidence IDs"):
        build_observation_evidence_review(
            comparison=make_comparison(citations),
            observation_index=1,
            outcome="supported",
            explanation="A review explanation.",
        )
