"""Tests for persisted AI–human semantic agreement reports."""

import json

import pytest
from pydantic import ValidationError

from researchpilot.evaluation.comparison_runner import (
    build_comparison_evaluation_dataset,
)
from researchpilot.evaluation.semantic_agreement import (
    build_semantic_agreement_dataset,
)
from researchpilot.evaluation.semantic_agreement_report import (
    SemanticAgreementReport,
    build_semantic_agreement_report,
    save_semantic_agreement_report,
)
from researchpilot.evaluation.semantic_agreement_metrics import (
    evaluate_semantic_agreement,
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
from researchpilot.research.semantic_verification import (
    SemanticVerification,
    SemanticVerificationReport,
)
from researchpilot.research.evidence_review_io import (
    save_evidence_review_report,
)
from researchpilot.research.semantic_verification_io import (
    save_semantic_verification_report,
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


def make_review_report(comparison, source_report):
    reviews = [
        build_observation_evidence_review(
            comparison,
            1,
            "supported",
            "Human supports observation 1.",
        ),
        build_observation_evidence_review(
            comparison,
            2,
            "unsupported",
            "Human rejects observation 2.",
        ),
    ]

    return EvidenceReviewReport(
        source_report=source_report,
        reviews=reviews,
    )


def make_semantic_report(comparison, outcomes=None):
    outcomes = outcomes or {
        1: "supported",
        2: "supported",
    }

    verifications = []

    for index, observation in enumerate(
        comparison.observations,
        start=1,
    ):
        verifications.append(
            SemanticVerification(
                observation_index=index,
                dimension=observation.dimension,
                observation_text=observation.observation,
                evidence_ids=[
                    citation.evidence_id
                    for citation in observation.citations
                ],
                outcome=outcomes[index],
                supported_aspects=(
                    ["The claim aspect supported by the evidence."]
                    if outcomes[index] in ("supported", "partially_supported")
                    else []
                ),
                unsupported_aspects=(
                    ["The claim aspect not established by the evidence."]
                    if outcomes[index] in ("unsupported", "partially_supported")
                    else []
                ),
                explanation=f"AI explanation for observation {index}.",
            )
        )

    return SemanticVerificationReport(
        comparison_document_ids=comparison.document_ids,
        provider="ollama",
        model="qwen3:1.7b",
        verifications=verifications,
    )


def create_source_files(tmp_path):
    comparison = make_comparison()

    comparison_path = tmp_path / "comparison.json"
    review_path = tmp_path / "review.json"
    semantic_path = tmp_path / "semantic.json"

    comparison_path.write_text(
        json.dumps(
            {
                "comparison": comparison.model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )

    review_report = make_review_report(
        comparison,
        comparison_path.as_posix(),
    )

    save_evidence_review_report(review_path, review_report)

    semantic_report = make_semantic_report(comparison)
    save_semantic_verification_report(
        semantic_path,
        semantic_report,
    )

    return (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    )


def test_builds_report_from_valid_source_files(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    report = build_semantic_agreement_report(
        comparison_path,
        review_path,
        semantic_path,
    )

    assert report.report_version == "1.0"
    assert report.comparison_source == comparison_path.as_posix()
    assert report.review_source == review_path.as_posix()
    assert report.semantic_verification_source == semantic_path.as_posix()
    assert report.provider == "ollama"
    assert report.model == "qwen3:1.7b"


def test_report_contains_correct_agreement_metrics(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    report = build_semantic_agreement_report(
        comparison_path,
        review_path,
        semantic_path,
    )

    assert report.metrics.total_observations == 2
    assert report.metrics.compared_observations == 2
    assert report.metrics.verification_error_observations == 0
    assert report.metrics.agreement_count == 1
    assert report.metrics.disagreement_count == 1
    assert report.metrics.agreement_rate == 0.5


def test_report_contains_metric_definitions(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    report = build_semantic_agreement_report(
        comparison_path,
        review_path,
        semantic_path,
    )

    assert "agreement_rate" in report.metric_definitions
    assert "confusion_matrix" in report.metric_definitions
    assert "verification_error_observations" in report.metric_definitions


def test_incomplete_human_review_is_rejected_when_required(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    partial_review = EvidenceReviewReport(
        source_report=comparison_path.as_posix(),
        reviews=[
            build_observation_evidence_review(
                comparison,
                1,
                "supported",
                "Human review.",
            )
        ],
    )

    save_path = tmp_path / "partial_review.json"
    save_evidence_review_report(save_path, partial_review)

    with pytest.raises(ValueError, match="Complete review required"):
        build_semantic_agreement_report(
            comparison_path,
            save_path,
            semantic_path,
            require_complete=True,
        )


def test_semantic_report_with_wrong_document_ids_is_rejected(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    wrong_report = make_semantic_report(comparison).model_copy(
        update={"comparison_document_ids": ["paper-1", "paper-3"]}
    )

    wrong_path = tmp_path / "wrong_semantic.json"
    save_semantic_verification_report(wrong_path, wrong_report)

    with pytest.raises(ValueError, match="document IDs do not match"):
        build_semantic_agreement_report(
            comparison_path,
            review_path,
            wrong_path,
        )


def test_invalid_require_complete_type_is_rejected(tmp_path):
    with pytest.raises(TypeError, match="boolean"):
        build_semantic_agreement_report(
            tmp_path / "comparison.json",
            tmp_path / "review.json",
            tmp_path / "semantic.json",
            require_complete=1,
        )


def test_saves_report_as_json(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    report = build_semantic_agreement_report(
        comparison_path,
        review_path,
        semantic_path,
    )

    output_path = tmp_path / "reports" / "agreement.json"

    saved_path = save_semantic_agreement_report(
        output_path,
        report,
    )

    assert saved_path == output_path
    assert output_path.is_file()

    saved_data = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved_data["report_version"] == "1.0"
    assert saved_data["metrics"]["agreement_count"] == 1


def test_save_refuses_to_overwrite_existing_report(tmp_path):
    report = SemanticAgreementReport(
        comparison_source="comparison.json",
        review_source="review.json",
        semantic_verification_source="semantic.json",
        complete_review_required=False,
        provider="ollama",
        model="qwen3:1.7b",
        metrics=evaluate_semantic_agreement(
            build_semantic_agreement_dataset(
                make_comparison(),
                build_comparison_evaluation_dataset(
                    make_comparison(),
                    make_review_report(
                        make_comparison(),
                        "comparison.json",
                    ),
                ),
                make_semantic_report(make_comparison()),
            )
        ),
        metric_definitions={"agreement_rate": "Test definition."},
    )

    output_path = tmp_path / "existing.json"
    output_path.write_text("original", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_semantic_agreement_report(output_path, report)

    assert output_path.read_text(encoding="utf-8") == "original"


def test_wrong_report_type_is_rejected(tmp_path):
    with pytest.raises(TypeError, match="SemanticAgreementReport"):
        save_semantic_agreement_report(tmp_path / "report.json", {})


def test_report_rejects_extra_fields():
    with pytest.raises(ValidationError):
        SemanticAgreementReport(
            comparison_source="comparison.json",
            review_source="review.json",
            semantic_verification_source="semantic.json",
            complete_review_required=False,
            provider="ollama",
            model="qwen3:1.7b",
            metrics={
                "total_observations": 0,
                "compared_observations": 0,
                "unreviewed_observations": 0,
                "agreement_count": 0,
                "disagreement_count": 0,
                "agreement_rate": 0.0,
                "human_verdict_counts": {
                    "supported": 0,
                    "partially_supported": 0,
                    "unsupported": 0,
                    "insufficient_evidence": 0,
                },
                "semantic_verdict_counts": {
                    "supported": 0,
                    "partially_supported": 0,
                    "unsupported": 0,
                    "insufficient_evidence": 0,
                },
                "confusion_matrix": {
                    outcome: {
                        other: 0
                        for other in (
                            "supported",
                            "partially_supported",
                            "unsupported",
                            "insufficient_evidence",
                        )
                    }
                    for outcome in (
                        "supported",
                        "partially_supported",
                        "unsupported",
                        "insufficient_evidence",
                    )
                },
            },
            metric_definitions={},
            unexpected="not allowed",
        )


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("observation_text", "A different research claim."),
        ("dimension", "results"),
        ("evidence_ids", ["E999"]),
    ],
)
def test_semantic_observation_provenance_mismatches_are_rejected(
    tmp_path,
    field,
    replacement,
):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    semantic_report = make_semantic_report(comparison)
    first_verification = semantic_report.verifications[0]

    corrupted_verification = first_verification.model_copy(
        update={field: replacement}
    )

    corrupted_report = semantic_report.model_copy(
        update={
            "verifications": [
                corrupted_verification,
                semantic_report.verifications[1],
            ]
        }
    )

    corrupted_path = tmp_path / f"corrupted_{field}.json"
    save_semantic_verification_report(
        corrupted_path,
        corrupted_report,
    )

    with pytest.raises(ValueError):
        build_semantic_agreement_report(
            comparison_path,
            review_path,
            corrupted_path,
        )


def test_review_with_wrong_comparison_source_is_rejected(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    review_report = make_review_report(
        comparison,
        "another_comparison.json",
    )

    wrong_review_path = tmp_path / "wrong_review.json"
    save_evidence_review_report(
        wrong_review_path,
        review_report,
    )

    with pytest.raises(ValueError, match="source_report"):
        build_semantic_agreement_report(
            comparison_path,
            wrong_review_path,
            semantic_path,
        )


def test_malformed_semantic_json_is_rejected(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    malformed_path = tmp_path / "malformed_semantic.json"
    malformed_path.write_text(
        "{ invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        build_semantic_agreement_report(
            comparison_path,
            review_path,
            malformed_path,
        )


def test_missing_semantic_report_is_rejected(tmp_path):
    (
        comparison,
        comparison_path,
        review_path,
        semantic_path,
    ) = create_source_files(tmp_path)

    missing_path = tmp_path / "missing_semantic.json"

    with pytest.raises(FileNotFoundError):
        build_semantic_agreement_report(
            comparison_path,
            review_path,
            missing_path,
        )
