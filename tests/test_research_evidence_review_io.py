"""Tests for human evidence-review persistence."""

import json

import pytest
from pydantic import ValidationError

from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.research.evidence_review import (
    EvidenceReviewReport,
    build_observation_evidence_review,
)
from researchpilot.research.evidence_review_io import (
    load_comparison_report,
    save_evidence_review_report,
)
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
)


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


def make_review_report():
    comparison = make_comparison()

    review = build_observation_evidence_review(
        comparison=comparison,
        observation_index=1,
        outcome="supported",
        explanation="The cited passage supports the observation.",
    )

    return EvidenceReviewReport(
        source_report="comparison.json",
        reviews=[review],
    )


def test_load_valid_comparison_report(tmp_path):
    path = tmp_path / "comparison.json"
    comparison = make_comparison()

    path.write_text(
        json.dumps({"comparison": comparison.model_dump(mode="json")}),
        encoding="utf-8",
    )

    loaded = load_comparison_report(path)

    assert loaded == comparison
    assert loaded.observations[0].citations[0].evidence_id == "E1"


def test_load_missing_report_raises_error(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_comparison_report(path)


def test_load_malformed_json_raises_error(tmp_path):
    path = tmp_path / "malformed.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_comparison_report(path)


def test_load_non_object_json_raises_error(tmp_path):
    path = tmp_path / "array.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        load_comparison_report(path)


def test_load_missing_comparison_section_raises_error(tmp_path):
    path = tmp_path / "missing_comparison.json"
    path.write_text(
        json.dumps({"experiment_name": "test"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="comparison object"):
        load_comparison_report(path)


def test_load_invalid_comparison_data_raises_error(tmp_path):
    path = tmp_path / "invalid_comparison.json"
    path.write_text(
        json.dumps({"comparison": {"document_ids": ["paper-1"]}}),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_comparison_report(path)


def test_save_review_report_creates_valid_json(tmp_path):
    path = tmp_path / "reviews" / "review.json"
    report = make_review_report()

    saved_path = save_evidence_review_report(path, report)

    assert saved_path == path
    assert path.is_file()

    saved_data = json.loads(path.read_text(encoding="utf-8"))

    assert saved_data["source_report"] == "comparison.json"
    assert len(saved_data["reviews"]) == 1
    assert saved_data["reviews"][0]["evidence_ids"] == ["E1"]


def test_save_review_report_refuses_to_overwrite(tmp_path):
    path = tmp_path / "review.json"
    path.write_text("original content", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_evidence_review_report(path, make_review_report())

    assert path.read_text(encoding="utf-8") == "original content"


def test_save_rejects_wrong_report_type(tmp_path):
    path = tmp_path / "review.json"

    with pytest.raises(TypeError):
        save_evidence_review_report(path, {"reviews": []})
