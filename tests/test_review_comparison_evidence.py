"""Tests for the interactive comparison evidence-review workflow."""

from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.research.evidence_review import EvidenceReviewReport
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
)
from scripts.review_comparison_evidence import collect_reviews


def make_comparison():
    citation = ResolvedCitation(
        evidence_id="E1",
        document_id="paper-1",
        document_name="Paper One",
        page_number=2,
        section_title="Methodology",
        chunk_id="chunk-1",
        text="The paper describes its research approach.",
    )

    observation = ComparisonObservation(
        dimension="methodology",
        observation="The paper describes its research approach.",
        observation_type="reported_fact",
        comparison_scope="single_paper",
        citations=[citation],
    )

    return PaperComparison(
        document_ids=["paper-1", "paper-2"],
        observations=[observation],
    )


def make_input(responses):
    iterator = iter(responses)

    def ask(prompt):
        try:
            return next(iterator)
        except StopIteration as error:
            raise AssertionError(
                f"Unexpected extra input prompt: {prompt}"
            ) from error

    return ask


def test_supported_review_is_recorded():
    report = collect_reviews(
        comparison=make_comparison(),
        source_report="comparison.json",
        input_fn=make_input(["s", "The passage supports the claim."]),
        output_fn=lambda _message: None,
    )

    assert isinstance(report, EvidenceReviewReport)
    assert report.source_report == "comparison.json"
    assert len(report.reviews) == 1
    assert report.reviews[0].outcome == "supported"
    assert report.reviews[0].evidence_ids == ["E1"]


def test_skip_does_not_create_review():
    report = collect_reviews(
        comparison=make_comparison(),
        source_report="comparison.json",
        input_fn=make_input(["k"]),
        output_fn=lambda _message: None,
    )

    assert report.reviews == []


def test_early_finish_preserves_reviews_already_recorded():
    comparison = make_comparison()

    report = collect_reviews(
        comparison=comparison,
        source_report="comparison.json",
        input_fn=make_input([
            "u",
            "The passage does not support the claim.",
            "q",
        ]),
        output_fn=lambda _message: None,
    )

    assert len(report.reviews) == 1
    assert report.reviews[0].outcome == "unsupported"


def test_invalid_choice_and_empty_explanation_are_retried():
    messages = []

    report = collect_reviews(
        comparison=make_comparison(),
        source_report="comparison.json",
        input_fn=make_input([
            "invalid",
            "p",
            "   ",
            "The passage supports only part of the claim.",
        ]),
        output_fn=messages.append,
    )

    assert len(report.reviews) == 1
    assert report.reviews[0].outcome == "partially_supported"
    assert any("Invalid choice" in message for message in messages)
    assert any("required" in message for message in messages)


def test_insufficient_evidence_review_is_recorded():
    report = collect_reviews(
        comparison=make_comparison(),
        source_report="comparison.json",
        input_fn=make_input([
            "i",
            "The available passage is insufficient.",
        ]),
        output_fn=lambda _message: None,
    )

    assert report.reviews[0].outcome == "insufficient_evidence"
