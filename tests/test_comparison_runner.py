"""Tests for human-reviewed comparison evaluation datasets."""

import json

import pytest

from researchpilot.research.evidence_review import (
    EvidenceReviewReport,
    ObservationEvidenceReview,
    build_observation_evidence_review,
)
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
)
from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.evaluation.comparison_runner import (
    build_comparison_evaluation_dataset,
    load_comparison_evaluation_dataset,
)


def make_comparison():
    observations = []

    for index in range(1, 3):
        citation = ResolvedCitation(
            evidence_id=f"E{index}",
            document_id="paper-1",
            document_name="Paper One",
            page_number=index,
            section_title="Methodology",
            chunk_id=f"chunk-{index}",
            text=f"Evidence passage {index}.",
        )

        observations.append(
            ComparisonObservation(
                dimension="methodology",
                observation=f"Research observation {index}.",
                observation_type="reported_fact",
                comparison_scope="single_paper",
                citations=[citation],
            )
        )

    return PaperComparison(
        document_ids=["paper-1", "paper-2"],
        observations=observations,
    )


def make_review(comparison, index=1, **overrides):
    observation = comparison.observations[index - 1]

    values = {
        "observation_index": index,
        "dimension": observation.dimension,
        "observation_text": observation.observation,
        "evidence_ids": [
            citation.evidence_id for citation in observation.citations
        ],
        "outcome": "supported",
        "explanation": "The cited passage supports the observation.",
    }
    values.update(overrides)
    return ObservationEvidenceReview(**values)


def make_review_report(comparison, indexes=(1,)):
    reviews = [
        build_observation_evidence_review(
            comparison=comparison,
            observation_index=index,
            outcome="supported",
            explanation="The cited passage supports the observation.",
        )
        for index in indexes
    ]
    return EvidenceReviewReport(
        source_report="comparison.json",
        reviews=reviews,
    )


def test_build_dataset_preserves_human_review_labels():
    comparison = make_comparison()
    review_report = make_review_report(comparison)

    dataset = build_comparison_evaluation_dataset(
        comparison,
        review_report,
    )

    assert dataset.total_observations == 2
    assert dataset.reviewed_observations == 1
    assert dataset.review_coverage == 0.5
    assert dataset.unreviewed_observation_indexes == [2]

    record = dataset.records[0]
    assert record.observation_index == 1
    assert record.dimension == "methodology"
    assert record.observation_text == "Research observation 1."
    assert record.evidence_ids == ["E1"]
    assert record.human_outcome == "supported"


def test_complete_review_mode_rejects_unreviewed_observations():
    comparison = make_comparison()
    review_report = make_review_report(comparison)

    with pytest.raises(ValueError, match="Complete review required"):
        build_comparison_evaluation_dataset(
            comparison,
            review_report,
            require_complete=True,
        )


def test_complete_review_mode_accepts_all_reviews():
    comparison = make_comparison()
    review_report = make_review_report(comparison, indexes=(1, 2))

    dataset = build_comparison_evaluation_dataset(
        comparison,
        review_report,
        require_complete=True,
    )

    assert dataset.reviewed_observations == 2
    assert dataset.unreviewed_observation_indexes == []
    assert dataset.review_coverage == 1.0


def test_review_index_outside_comparison_is_rejected():
    comparison = make_comparison()
    review = make_review(comparison, index=1).model_copy(
        update={"observation_index": 3}
    )
    report = EvidenceReviewReport(
        source_report="comparison.json",
        reviews=[review],
    )

    with pytest.raises(ValueError, match="exceeds"):
        build_comparison_evaluation_dataset(comparison, report)


def test_dimension_mismatch_is_rejected():
    comparison = make_comparison()
    review = make_review(comparison, dimension="dataset")
    report = EvidenceReviewReport(
        source_report="comparison.json",
        reviews=[review],
    )

    with pytest.raises(ValueError, match="Dimension mismatch"):
        build_comparison_evaluation_dataset(comparison, report)


def test_observation_text_mismatch_is_rejected():
    comparison = make_comparison()
    review = make_review(
        comparison,
        observation_text="A different observation.",
    )
    report = EvidenceReviewReport(
        source_report="comparison.json",
        reviews=[review],
    )

    with pytest.raises(ValueError, match="Observation text mismatch"):
        build_comparison_evaluation_dataset(comparison, report)


def test_evidence_id_mismatch_is_rejected():
    comparison = make_comparison()
    review = make_review(comparison, evidence_ids=["E999"])
    report = EvidenceReviewReport(
        source_report="comparison.json",
        reviews=[review],
    )

    with pytest.raises(ValueError, match="Evidence ID mismatch"):
        build_comparison_evaluation_dataset(comparison, report)


def test_wrong_input_types_are_rejected():
    with pytest.raises(TypeError, match="PaperComparison"):
        build_comparison_evaluation_dataset(
            "not a comparison",
            EvidenceReviewReport(source_report="comparison.json"),
        )

    with pytest.raises(TypeError, match="EvidenceReviewReport"):
        build_comparison_evaluation_dataset(
            make_comparison(),
            "not a review report",
        )


def test_non_boolean_complete_flag_is_rejected():
    with pytest.raises(TypeError, match="boolean"):
        build_comparison_evaluation_dataset(
            make_comparison(),
            make_review_report(make_comparison()),
            require_complete=1,
        )


def test_loader_reads_matching_comparison_and_review_files(tmp_path):
    comparison = make_comparison()
    comparison_path = tmp_path / "comparison.json"
    review_path = tmp_path / "review.json"

    comparison_path.write_text(
        json.dumps({"comparison": comparison.model_dump(mode="json")}),
        encoding="utf-8",
    )

    review_report = make_review_report(comparison)
    review_report = review_report.model_copy(
        update={"source_report": comparison_path.as_posix()}
    )
    review_path.write_text(
        review_report.model_dump_json(),
        encoding="utf-8",
    )

    dataset = load_comparison_evaluation_dataset(
        comparison_path,
        review_path,
    )

    assert dataset.total_observations == 2
    assert dataset.reviewed_observations == 1
    assert dataset.records[0].human_outcome == "supported"


def test_loader_rejects_review_for_different_source_report(tmp_path):
    comparison = make_comparison()
    comparison_path = tmp_path / "comparison.json"
    review_path = tmp_path / "review.json"

    comparison_path.write_text(
        json.dumps({"comparison": comparison.model_dump(mode="json")}),
        encoding="utf-8",
    )

    review_report = make_review_report(comparison)
    review_path.write_text(
        review_report.model_dump_json(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        load_comparison_evaluation_dataset(
            comparison_path,
            review_path,
        )


def test_not_reviewed_outcome_does_not_count_toward_coverage():
    comparison = make_comparison()
    review = make_review(
        comparison,
        index=1,
        outcome="not_reviewed",
        explanation="This observation has not been evaluated.",
    )
    report = EvidenceReviewReport(
        source_report="comparison.json",
        reviews=[review],
    )

    dataset = build_comparison_evaluation_dataset(comparison, report)

    assert dataset.total_observations == 2
    assert dataset.reviewed_observations == 0
    assert dataset.review_coverage == 0.0
    assert dataset.records == []
    assert dataset.unreviewed_observation_indexes == [1, 2]


def test_not_reviewed_observation_fails_complete_review_mode():
    comparison = make_comparison()
    reviews = [
        make_review(comparison, index=1),
        make_review(
            comparison,
            index=2,
            outcome="not_reviewed",
            explanation="Not reviewed yet.",
        ),
    ]
    report = EvidenceReviewReport(
        source_report="comparison.json",
        reviews=reviews,
    )

    with pytest.raises(ValueError, match="Complete review required"):
        build_comparison_evaluation_dataset(
            comparison,
            report,
            require_complete=True,
        )
