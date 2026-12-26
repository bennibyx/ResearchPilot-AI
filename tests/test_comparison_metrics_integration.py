"""Integration tests for file-based comparison evaluation."""

import json

import pytest

from researchpilot.evaluation.comparison_metrics import (
    evaluate_comparison_files,
)
from researchpilot.research.evidence_review import (
    EvidenceReviewReport,
    build_observation_evidence_review,
)
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
)
from researchpilot.rag.citation_resolver import ResolvedCitation


def make_comparison():
    citation = ResolvedCitation(
        evidence_id="E1",
        document_id="paper-1",
        document_name="Paper One",
        page_number=1,
        section_title="Methodology",
        chunk_id="chunk-1",
        text="The paper describes its methodology.",
    )

    observation = ComparisonObservation(
        dimension="methodology",
        observation="The paper describes its methodology.",
        observation_type="reported_fact",
        comparison_scope="single_paper",
        citations=[citation],
    )

    return PaperComparison(
        document_ids=["paper-1", "paper-2"],
        observations=[observation],
    )


def create_evaluation_files(tmp_path, outcome="supported"):
    comparison = make_comparison()

    comparison_path = tmp_path / "comparison.json"
    review_path = tmp_path / "review.json"

    comparison_path.write_text(
        json.dumps(
            {"comparison": comparison.model_dump(mode="json")}
        ),
        encoding="utf-8",
    )

    review = build_observation_evidence_review(
        comparison=comparison,
        observation_index=1,
        outcome=outcome,
        explanation="The cited passage was manually reviewed.",
    )

    review_report = EvidenceReviewReport(
        source_report=comparison_path.as_posix(),
        reviews=[review],
    )

    review_path.write_text(
        review_report.model_dump_json(),
        encoding="utf-8",
    )

    return comparison_path, review_path


def test_evaluates_comparison_and_review_files(tmp_path):
    comparison_path, review_path = create_evaluation_files(
        tmp_path,
        outcome="supported",
    )

    metrics = evaluate_comparison_files(
        comparison_path,
        review_path,
    )

    assert metrics.total_observations == 1
    assert metrics.reviewed_observations == 1
    assert metrics.review_coverage == 1.0
    assert metrics.supported_count == 1
    assert metrics.supported_rate == 1.0


def test_file_evaluation_rejects_incomplete_review(tmp_path):
    comparison_path, review_path = create_evaluation_files(
        tmp_path,
        outcome="supported",
    )

    # Add a second observation without a corresponding human review.
    comparison = make_comparison()
    second_observation = comparison.observations[0].model_copy(
        update={
            "observation": "A second research observation.",
        }
    )
    comparison = comparison.model_copy(
        update={
            "observations": [
                comparison.observations[0],
                second_observation,
            ]
        }
    )

    comparison_path.write_text(
        json.dumps(
            {"comparison": comparison.model_dump(mode="json")}
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Complete review required"):
        evaluate_comparison_files(
            comparison_path,
            review_path,
            require_complete=True,
        )
