"""Tests for structured research comparison models."""

import pytest

from pydantic import ValidationError

from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.research.models import (
    ComparisonObservation,
    ComparisonObservationDraft,
    ExtractionRejection,
    PaperComparison,
    PaperComparisonDraft,
    PaperEvidenceCoverage,
)


def make_citation(document_id="paper-a", chunk_id="chunk-1"):
    return ResolvedCitation(
        evidence_id=f"E-{document_id}-{chunk_id}",
        document_id=document_id,
        document_name=f"{document_id}.pdf",
        page_number=2,
        section_title="Methodology",
        chunk_id=chunk_id,
        text="The paper describes its methodology.",
    )


def test_comparison_observation_accepts_cross_paper_fact():
    observation = ComparisonObservation(
        dimension="methodology",
        observation="Both papers use attention mechanisms.",
        observation_type="reported_fact",
        comparison_scope="cross_paper",
        citations=[
            make_citation("paper-a"),
            make_citation("paper-b", "chunk-2"),
        ],
    )

    assert observation.dimension == "methodology"
    assert observation.comparison_scope == "cross_paper"
    assert len(observation.citations) == 2


def test_single_paper_observation_accepts_multiple_citations_from_same_paper():
    observation = ComparisonObservation(
        dimension="methodology",
        observation="The paper describes its attention mechanism.",
        observation_type="reported_fact",
        comparison_scope="single_paper",
        citations=[
            make_citation("paper-a", "chunk-1"),
            make_citation("paper-a", "chunk-2"),
        ],
    )

    assert observation.comparison_scope == "single_paper"
    assert len(observation.citations) == 2


def test_single_paper_observation_rejects_citations_from_two_papers():
    with pytest.raises(ValidationError, match="exactly one paper"):
        ComparisonObservation(
            dimension="methodology",
            observation="The papers use attention mechanisms.",
            observation_type="reported_fact",
            comparison_scope="single_paper",
            citations=[
                make_citation("paper-a"),
                make_citation("paper-b", "chunk-2"),
            ],
        )


def test_cross_paper_observation_rejects_citations_from_one_paper():
    with pytest.raises(ValidationError, match="at least two papers"):
        ComparisonObservation(
            dimension="methodology",
            observation="The paper uses attention mechanisms.",
            observation_type="reported_fact",
            comparison_scope="cross_paper",
            citations=[
                make_citation("paper-a"),
                make_citation("paper-a", "chunk-2"),
            ],
        )


def test_comparison_rejects_empty_observation():
    with pytest.raises(ValidationError):
        ComparisonObservation(
            dimension="results",
            observation="   ",
            observation_type="reported_fact",
            comparison_scope="single_paper",
            citations=[make_citation()],
        )


def test_comparison_requires_at_least_one_citation():
    with pytest.raises(ValidationError):
        ComparisonObservation(
            dimension="results",
            observation="The results differ.",
            observation_type="reported_fact",
            comparison_scope="single_paper",
            citations=[],
        )


def test_comparison_rejects_duplicate_citations():
    citation = make_citation()

    with pytest.raises(ValidationError, match="Duplicate"):
        ComparisonObservation(
            dimension="methodology",
            observation="A comparison observation.",
            observation_type="reported_fact",
            comparison_scope="single_paper",
            citations=[citation, citation],
        )


def test_paper_comparison_requires_multiple_unique_documents():
    with pytest.raises(ValidationError):
        PaperComparison(document_ids=["paper-a"])

    with pytest.raises(ValidationError, match="unique"):
        PaperComparison(document_ids=["paper-a", "paper-a"])


def test_comparison_rejects_citations_from_unselected_papers():
    with pytest.raises(ValidationError, match="selected papers"):
        PaperComparison(
            document_ids=["paper-a", "paper-b"],
            observations=[
                ComparisonObservation(
                    dimension="results",
                    observation="A reported result.",
                    observation_type="reported_fact",
                    comparison_scope="single_paper",
                    citations=[make_citation("paper-c")],
                )
            ],
        )


def test_comparison_accepts_insufficient_evidence_dimensions():
    comparison = PaperComparison(
        document_ids=["paper-a", "paper-b"],
        insufficient_evidence_dimensions=["dataset", "results"],
    )

    assert comparison.observations == []
    assert comparison.insufficient_evidence_dimensions == [
        "dataset",
        "results",
    ]


def test_comparison_rejects_duplicate_insufficient_dimensions():
    with pytest.raises(ValidationError, match="must be unique"):
        PaperComparison(
            document_ids=["paper-a", "paper-b"],
            insufficient_evidence_dimensions=["dataset", "dataset"],
        )


def test_comparison_draft_accepts_evidence_ids():
    draft = PaperComparisonDraft(
        document_ids=["paper-a", "paper-b"],
        observations=[
            ComparisonObservationDraft(
                dimension="methodology",
                observation="Both papers use attention mechanisms.",
                observation_type="reported_fact",
                comparison_scope="cross_paper",
                citations=[
                    {"evidence_id": "E1"},
                    {"evidence_id": "E2"},
                ],
            )
        ],
    )

    assert len(draft.observations) == 1
    assert draft.observations[0].citations[0].evidence_id == "E1"
    assert draft.observations[0].comparison_scope == "cross_paper"


def test_comparison_draft_rejects_invalid_evidence_id():
    with pytest.raises(ValidationError):
        ComparisonObservationDraft(
            dimension="results",
            observation="A reported result.",
            observation_type="reported_fact",
            comparison_scope="single_paper",
            citations=[{"evidence_id": "invalid"}],
        )


def test_comparison_draft_rejects_duplicate_evidence_ids():
    with pytest.raises(ValidationError, match="Duplicate"):
        ComparisonObservationDraft(
            dimension="results",
            observation="A reported result.",
            observation_type="reported_fact",
            comparison_scope="single_paper",
            citations=[
                {"evidence_id": "E1"},
                {"evidence_id": "E1"},
            ],
        )


def test_comparison_rejects_observed_and_insufficient_dimension():
    with pytest.raises(ValidationError, match="cannot contain observations"):
        PaperComparison(
            document_ids=["paper-a", "paper-b"],
            observations=[
                ComparisonObservation(
                    dimension="results",
                    observation="The papers report different results.",
                    observation_type="reported_fact",
                    comparison_scope="single_paper",
                    citations=[make_citation()],
                )
            ],
            insufficient_evidence_dimensions=["results"],
        )


def test_comparison_accepts_observed_dimension_without_insufficient_flag():
    comparison = PaperComparison(
        document_ids=["paper-a", "paper-b"],
        observations=[
            ComparisonObservation(
                dimension="methodology",
                observation="The paper uses an attention mechanism.",
                observation_type="reported_fact",
                comparison_scope="single_paper",
                citations=[make_citation()],
            )
        ],
    )

    assert len(comparison.observations) == 1
    assert comparison.insufficient_evidence_dimensions == []


def test_comparison_draft_rejects_observed_and_insufficient_dimension():
    with pytest.raises(ValidationError, match="cannot contain observations"):
        PaperComparisonDraft(
            document_ids=["paper-a", "paper-b"],
            observations=[
                ComparisonObservationDraft(
                    dimension="results",
                    observation="The papers report different results.",
                    observation_type="reported_fact",
                    comparison_scope="cross_paper",
                    citations=[{"evidence_id": "E1"}],
                )
            ],
            insufficient_evidence_dimensions=["results"],
        )

def test_paper_evidence_coverage_rejects_blank_document_id():
    with pytest.raises(ValidationError, match="Document ID cannot be empty"):
        PaperEvidenceCoverage(
            document_id="   ",
            insufficient_evidence_dimensions=["methodology"],
        )


def test_paper_evidence_coverage_rejects_duplicate_dimensions():
    with pytest.raises(ValidationError, match="must be unique"):
        PaperEvidenceCoverage(
            document_id="paper-a",
            insufficient_evidence_dimensions=["results", "results"],
        )


def test_comparison_accepts_different_coverage_for_each_paper():
    comparison = PaperComparison(
        document_ids=["paper-a", "paper-b"],
        observations=[
            ComparisonObservation(
                dimension="methodology",
                observation="Paper A describes its methodology.",
                observation_type="reported_fact",
                comparison_scope="single_paper",
                citations=[make_citation("paper-a")],
            )
        ],
        paper_coverage=[
            PaperEvidenceCoverage(document_id="paper-a"),
            PaperEvidenceCoverage(
                document_id="paper-b",
                insufficient_evidence_dimensions=["methodology"],
            ),
        ],
    )

    assert len(comparison.paper_coverage) == 2
    assert comparison.paper_coverage[1].insufficient_evidence_dimensions == [
        "methodology"
    ]


def test_comparison_rejects_per_paper_observed_and_insufficient_dimension():
    with pytest.raises(ValidationError, match="paper dimension"):
        PaperComparison(
            document_ids=["paper-a", "paper-b"],
            observations=[
                ComparisonObservation(
                    dimension="methodology",
                    observation="Paper A describes its methodology.",
                    observation_type="reported_fact",
                    comparison_scope="single_paper",
                    citations=[make_citation("paper-a")],
                )
            ],
            paper_coverage=[
                PaperEvidenceCoverage(
                    document_id="paper-a",
                    insufficient_evidence_dimensions=["methodology"],
                ),
                PaperEvidenceCoverage(document_id="paper-b"),
            ],
        )


def test_comparison_requires_coverage_for_exactly_selected_papers():
    with pytest.raises(ValidationError, match="exactly the selected papers"):
        PaperComparison(
            document_ids=["paper-a", "paper-b"],
            paper_coverage=[
                PaperEvidenceCoverage(document_id="paper-a"),
            ],
        )


def test_comparison_draft_requires_coverage_for_exactly_selected_papers():
    with pytest.raises(ValidationError, match="exactly the selected papers"):
        PaperComparisonDraft(
            document_ids=["paper-a", "paper-b"],
            paper_coverage=[
                PaperEvidenceCoverage(document_id="paper-a"),
            ],
        )


def test_comparison_draft_accepts_per_paper_coverage():
    draft = PaperComparisonDraft(
        document_ids=["paper-a", "paper-b"],
        paper_coverage=[
            PaperEvidenceCoverage(document_id="paper-a"),
            PaperEvidenceCoverage(
                document_id="paper-b",
                insufficient_evidence_dimensions=["methodology"],
            ),
        ],
    )

    assert len(draft.paper_coverage) == 2


def make_extraction_rejection(document_id="paper-a"):
    return ExtractionRejection(
        document_id=document_id,
        dimension="results",
        observation="[task]",
        evidence_ids=["E1"],
        reason="Placeholder observation rejected during extraction.",
    )


@pytest.mark.parametrize(
    "model",
    [PaperComparison, PaperComparisonDraft],
)
def test_comparison_models_preserve_extraction_rejections(model):
    rejection = make_extraction_rejection()

    comparison = model(
        document_ids=["paper-a", "paper-b"],
        extraction_rejections=[rejection],
    )

    serialized = comparison.model_dump()

    assert len(comparison.extraction_rejections) == 1
    assert serialized["extraction_rejections"][0]["document_id"] == "paper-a"
    assert serialized["extraction_rejections"][0]["reason"] == (
        "Placeholder observation rejected during extraction."
    )


@pytest.mark.parametrize(
    "model",
    [PaperComparison, PaperComparisonDraft],
)
def test_comparison_models_reject_extraction_rejections_from_unselected_papers(
    model,
):
    with pytest.raises(ValidationError, match="selected papers"):
        model(
            document_ids=["paper-a", "paper-b"],
            extraction_rejections=[
                make_extraction_rejection("paper-c")
            ],
        )
