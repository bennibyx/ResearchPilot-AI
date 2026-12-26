"""Metrics for agreement between semantic verification and human reviews."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.evaluation.semantic_agreement import (
    SemanticAgreementDataset,
)


AgreementOutcome = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "insufficient_evidence",
]

AGREEMENT_OUTCOMES: tuple[AgreementOutcome, ...] = (
    "supported",
    "partially_supported",
    "unsupported",
    "insufficient_evidence",
)


class SemanticAgreementMetrics(BaseModel):
    """Descriptive metrics comparing AI verdicts with human verdicts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_observations: int = Field(ge=0)
    compared_observations: int = Field(ge=0)
    unreviewed_observations: int = Field(ge=0)
    verification_error_observations: int = Field(ge=0)

    agreement_count: int = Field(ge=0)
    disagreement_count: int = Field(ge=0)
    agreement_rate: float = Field(ge=0.0, le=1.0)

    human_verdict_counts: dict[str, int]
    semantic_verdict_counts: dict[str, int]
    confusion_matrix: dict[str, dict[str, int]]


def evaluate_semantic_agreement(
    dataset: SemanticAgreementDataset,
) -> SemanticAgreementMetrics:
    """Calculate exact agreement and a human-versus-AI confusion matrix."""

    if not isinstance(dataset, SemanticAgreementDataset):
        raise TypeError(
            "dataset must be a SemanticAgreementDataset"
        )

    human_counts = {
        outcome: 0 for outcome in AGREEMENT_OUTCOMES
    }
    semantic_counts = {
        outcome: 0 for outcome in AGREEMENT_OUTCOMES
    }
    confusion_matrix = {
        human: {
            semantic: 0 for semantic in AGREEMENT_OUTCOMES
        }
        for human in AGREEMENT_OUTCOMES
    }

    agreement_count = 0

    for record in dataset.records:
        human_outcome = record.human_outcome
        semantic_outcome = record.semantic_outcome

        if human_outcome not in AGREEMENT_OUTCOMES:
            raise ValueError(
                "Human verdict must be a comparable review outcome"
            )

        human_counts[human_outcome] += 1
        semantic_counts[semantic_outcome] += 1
        confusion_matrix[human_outcome][semantic_outcome] += 1

        if human_outcome == semantic_outcome:
            agreement_count += 1

    compared = dataset.compared_observations
    disagreement_count = compared - agreement_count

    agreement_rate = (
        agreement_count / compared if compared else 0.0
    )

    return SemanticAgreementMetrics(
        total_observations=dataset.total_observations,
        compared_observations=compared,
        unreviewed_observations=len(
            dataset.unreviewed_observation_indexes
        ),
        verification_error_observations=len(
            dataset.verification_error_observation_indexes
        ),
        agreement_count=agreement_count,
        disagreement_count=disagreement_count,
        agreement_rate=agreement_rate,
        human_verdict_counts=human_counts,
        semantic_verdict_counts=semantic_counts,
        confusion_matrix=confusion_matrix,
    )
