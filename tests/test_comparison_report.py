"""Tests for human-reviewed comparison evaluation reports."""

import json

import pytest
from pydantic import ValidationError

from researchpilot.evaluation.comparison_report import (
    ComparisonEvaluationReport,
    build_comparison_evaluation_report,
    save_comparison_evaluation_report,
)
from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.research.evidence_review import (
    EvidenceReviewReport,
    build_observation_evidence_review,
)
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
)


def make_comparison():
    observations = []

    for index in range(2):
        citation = ResolvedCitation(
            evidence_id=f"E{index + 1}",
            document_id="paper-1",
            document_name="Paper One",
            page_number=index + 1,
            section_title="Methodology",
            chunk_id=f"chunk-{index + 1}",
            text=f"Evidence passage {index + 1}.",
        )

        observations.append(
            ComparisonObservation(
                dimension="methodology",
                observation=f"Claim {index + 1}.",
                observation_type="reported_fact",
                comparison_scope="single_paper",
                citations=[citation],
            )
        )

    return PaperComparison(
        document_ids=["paper-1", "paper-2"],
        observations=observations,
    )


def make_source_files(tmp_path, review_count=2):
    comparison_path = tmp_path / "comparison.json"
    review_path = tmp_path / "review.json"

    comparison = make_comparison()

    comparison_path.write_text(
        json.dumps({"comparison": comparison.model_dump(mode="json")}),
        encoding="utf-8",
    )

    reviews = []

    outcomes = ["supported", "unsupported"]

    for index in range(review_count):
        reviews.append(
            build_observation_evidence_review(
                comparison=comparison,
                observation_index=index + 1,
                outcome=outcomes[index],
                explanation=f"Human review explanation {index + 1}.",
            )
        )

    review_report = EvidenceReviewReport(
        source_report=comparison_path.as_posix(),
        reviews=reviews,
    )

    review_path.write_text(
        review_report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return comparison_path, review_path


def test_build_evaluation_report_from_valid_files(tmp_path):
    comparison_path, review_path = make_source_files(tmp_path)

    report = build_comparison_evaluation_report(
        comparison_path,
        review_path,
    )

    assert isinstance(report, ComparisonEvaluationReport)
    assert report.comparison_source == comparison_path.as_posix()
    assert report.review_source == review_path.as_posix()
    assert report.complete_review_required is False

    assert report.metrics.total_observations == 2
    assert report.metrics.reviewed_observations == 2
    assert report.metrics.supported_count == 1
    assert report.metrics.unsupported_count == 1
    assert report.metrics.review_coverage == 1.0

    assert "supported_rate" in report.metric_definitions


def test_build_report_rejects_incomplete_review_when_required(tmp_path):
    comparison_path, review_path = make_source_files(
        tmp_path,
        review_count=1,
    )

    with pytest.raises(ValueError):
        build_comparison_evaluation_report(
            comparison_path,
            review_path,
            require_complete=True,
        )


def test_build_report_rejects_mismatched_review_source(tmp_path):
    comparison_path, review_path = make_source_files(tmp_path)

    review_data = json.loads(
        review_path.read_text(encoding="utf-8")
    )
    review_data["source_report"] = "different_comparison.json"

    review_path.write_text(
        json.dumps(review_data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="source"):
        build_comparison_evaluation_report(
            comparison_path,
            review_path,
        )


def test_build_report_rejects_non_boolean_complete_flag(tmp_path):
    comparison_path, review_path = make_source_files(tmp_path)

    with pytest.raises(TypeError, match="boolean"):
        build_comparison_evaluation_report(
            comparison_path,
            review_path,
            require_complete=1,
        )


def test_save_report_creates_valid_json(tmp_path):
    comparison_path, review_path = make_source_files(tmp_path)

    report = build_comparison_evaluation_report(
        comparison_path,
        review_path,
    )

    output_path = tmp_path / "reports" / "evaluation.json"

    saved_path = save_comparison_evaluation_report(
        output_path,
        report,
    )

    assert saved_path == output_path
    assert output_path.is_file()

    saved_data = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert saved_data["report_version"] == "1.0"
    assert saved_data["metrics"]["supported_count"] == 1
    assert saved_data["metrics"]["unsupported_count"] == 1
    assert "review_coverage" in saved_data["metric_definitions"]


def test_save_report_refuses_to_overwrite(tmp_path):
    comparison_path, review_path = make_source_files(tmp_path)

    report = build_comparison_evaluation_report(
        comparison_path,
        review_path,
    )

    output_path = tmp_path / "evaluation.json"
    output_path.write_text("original content", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_comparison_evaluation_report(output_path, report)

    assert output_path.read_text(encoding="utf-8") == "original content"


def test_save_report_rejects_wrong_type(tmp_path):
    with pytest.raises(TypeError):
        save_comparison_evaluation_report(
            tmp_path / "evaluation.json",
            {"metrics": {}},
        )


def test_report_model_rejects_unexpected_fields(tmp_path):
    comparison_path, review_path = make_source_files(tmp_path)

    report = build_comparison_evaluation_report(
        comparison_path,
        review_path,
    )

    data = report.model_dump()
    data["unexpected_field"] = "invalid"

    with pytest.raises(ValidationError):
        ComparisonEvaluationReport.model_validate(data)
