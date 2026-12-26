"""Tests for matching semantic verdicts with human evidence reviews."""

import pytest
from pydantic import ValidationError

from researchpilot.evaluation.comparison_runner import (
    build_comparison_evaluation_dataset,
)
from researchpilot.evaluation.semantic_agreement import (
    SemanticAgreementDataset,
    SemanticAgreementRecord,
    build_semantic_agreement_dataset,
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
from researchpilot.research.semantic_verification import (
    SemanticVerification,
    SemanticVerificationReport,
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


def make_human_dataset(comparison, reviewed_indexes=(1, 2)):
    reviews = [
        build_observation_evidence_review(
            comparison=comparison,
            observation_index=index,
            outcome="supported",
            explanation=f"Human review for observation {index}.",
        )
        for index in reviewed_indexes
    ]

    report = EvidenceReviewReport(
        source_report="comparison.json",
        reviews=reviews,
    )

    return build_comparison_evaluation_dataset(comparison, report)


def make_semantic_report(comparison, outcomes=None):
    outcomes = outcomes or {
        1: "supported",
        2: "unsupported",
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


def test_build_dataset_matches_human_and_semantic_verdicts():
    comparison = make_comparison()
    human_dataset = make_human_dataset(comparison)
    semantic_report = make_semantic_report(comparison)

    dataset = build_semantic_agreement_dataset(
        comparison,
        human_dataset,
        semantic_report,
    )

    assert dataset.total_observations == 2
    assert dataset.compared_observations == 2
    assert dataset.provider == "ollama"
    assert dataset.model == "qwen3:1.7b"

    assert dataset.records[0].human_outcome == "supported"
    assert dataset.records[0].semantic_outcome == "supported"
    assert dataset.records[0].is_agreement is True

    assert dataset.records[1].human_outcome == "supported"
    assert dataset.records[1].semantic_outcome == "unsupported"
    assert dataset.records[1].is_agreement is False


def test_unreviewed_observations_are_excluded():
    comparison = make_comparison()
    human_dataset = make_human_dataset(
        comparison,
        reviewed_indexes=(1,),
    )
    semantic_report = make_semantic_report(comparison)

    dataset = build_semantic_agreement_dataset(
        comparison,
        human_dataset,
        semantic_report,
    )

    assert dataset.compared_observations == 1
    assert len(dataset.records) == 1
    assert dataset.records[0].observation_index == 1
    assert dataset.unreviewed_observation_indexes == [2]


@pytest.mark.parametrize(
    ("human_overrides", "message"),
    [
        ({"dimension": "results"}, "Human dimension mismatch"),
        (
            {"observation_text": "Different claim."},
            "Human observation text mismatch",
        ),
        ({"evidence_ids": ["E999"]}, "Human evidence ID mismatch"),
    ],
)
def test_mismatched_human_provenance_is_rejected(
    human_overrides,
    message,
):
    comparison = make_comparison()

    review = build_observation_evidence_review(
        comparison,
        1,
        "supported",
        "Human explanation.",
    ).model_copy(update=human_overrides)

    from researchpilot.evaluation.comparison_runner import (
        ComparisonEvaluationDataset,
        ComparisonEvaluationRecord,
    )

    human_record = ComparisonEvaluationRecord(
        observation_index=1,
        dimension=review.dimension,
        observation_text=review.observation_text,
        evidence_ids=review.evidence_ids,
        human_outcome=review.outcome,
        human_explanation=review.explanation,
    )

    human_dataset = ComparisonEvaluationDataset(
        total_observations=2,
        reviewed_observations=1,
        unreviewed_observation_indexes=[2],
        records=[human_record],
    )

    with pytest.raises(ValueError, match=message):
        build_semantic_agreement_dataset(
            comparison,
            human_dataset,
            make_semantic_report(comparison),
        )


def test_semantic_report_from_different_documents_is_rejected():
    comparison = make_comparison()
    semantic_report = make_semantic_report(comparison).model_copy(
        update={"comparison_document_ids": ["paper-1", "paper-3"]}
    )

    with pytest.raises(ValueError, match="document IDs do not match"):
        build_semantic_agreement_dataset(
            comparison,
            make_human_dataset(comparison),
            semantic_report,
        )


def test_semantic_report_with_missing_verification_is_rejected():
    comparison = make_comparison()
    semantic_report = make_semantic_report(comparison).model_copy(
        update={
            "verifications": [
                make_semantic_report(comparison).verifications[0]
            ]
        }
    )

    with pytest.raises(ValueError, match="Every comparison observation"):
        build_semantic_agreement_dataset(
            comparison,
            make_human_dataset(comparison),
            semantic_report,
        )


def test_wrong_input_types_are_rejected():
    comparison = make_comparison()
    human_dataset = make_human_dataset(comparison)
    semantic_report = make_semantic_report(comparison)

    with pytest.raises(TypeError, match="PaperComparison"):
        build_semantic_agreement_dataset(
            {},
            human_dataset,
            semantic_report,
        )

    with pytest.raises(TypeError, match="ComparisonEvaluationDataset"):
        build_semantic_agreement_dataset(
            comparison,
            {},
            semantic_report,
        )

    with pytest.raises(TypeError, match="SemanticVerificationReport"):
        build_semantic_agreement_dataset(
            comparison,
            human_dataset,
            {},
        )


def test_dataset_rejects_inconsistent_counts():
    with pytest.raises(ValidationError, match="count"):
        SemanticAgreementDataset(
            provider="ollama",
            model="qwen3:1.7b",
            total_observations=2,
            compared_observations=1,
            records=[],
            unreviewed_observation_indexes=[1, 2],
        )


def test_dataset_rejects_incomplete_index_coverage():
    with pytest.raises(ValidationError, match="cover every observation"):
        SemanticAgreementDataset(
            provider="ollama",
            model="qwen3:1.7b",
            total_observations=2,
            compared_observations=1,
            records=[
                SemanticAgreementRecord(
                    observation_index=1,
                    dimension="methodology",
                    observation_text="Research observation 1.",
                    evidence_ids=["E1"],
                    human_outcome="supported",
                    semantic_outcome="supported",
                    human_explanation="Human explanation.",
                    semantic_explanation="AI explanation.",
                )
            ],
            unreviewed_observation_indexes=[],
        )


def test_verification_errors_are_excluded_but_recorded():
    comparison = make_comparison()
    human_dataset = make_human_dataset(comparison)
    semantic_report = make_semantic_report(comparison)

    failed_verification = semantic_report.verifications[1].model_copy(
        update={
            "status": "error",
            "outcome": None,
            "execution_error": "Simulated provider timeout",
            "supported_aspects": [],
            "unsupported_aspects": [],
        }
    )
    semantic_report = semantic_report.model_copy(
        update={
            "verifications": [
                semantic_report.verifications[0],
                failed_verification,
            ]
        }
    )

    dataset = build_semantic_agreement_dataset(
        comparison,
        human_dataset,
        semantic_report,
    )

    assert dataset.compared_observations == 1
    assert [record.observation_index for record in dataset.records] == [1]
    assert dataset.verification_error_observation_indexes == [2]
    assert dataset.unreviewed_observation_indexes == []
