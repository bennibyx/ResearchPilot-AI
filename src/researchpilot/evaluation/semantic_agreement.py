"""Match automated semantic verdicts with human-reviewed observations."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from researchpilot.evaluation.comparison_runner import (
    ComparisonEvaluationDataset,
)
from researchpilot.research.evidence_review import EvidenceReviewOutcome
from researchpilot.research.models import (
    ComparisonDimension,
    PaperComparison,
)
from researchpilot.research.semantic_verification import (
    SemanticVerificationOutcome,
    SemanticVerificationReport,
    validate_semantic_verification_report,
)


class SemanticAgreementRecord(BaseModel):
    """One provenance-validated AI verdict paired with a human verdict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_index: int = Field(ge=1)
    dimension: ComparisonDimension
    observation_text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    human_outcome: EvidenceReviewOutcome
    semantic_outcome: SemanticVerificationOutcome
    human_explanation: str = Field(min_length=1)
    semantic_explanation: str = Field(min_length=1)

    @property
    def is_agreement(self) -> bool:
        return self.human_outcome == self.semantic_outcome


class SemanticAgreementDataset(BaseModel):
    """Validated AI–human verdict pairs for a paper comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    total_observations: int = Field(ge=0)
    compared_observations: int = Field(ge=0)
    unreviewed_observation_indexes: list[int] = Field(default_factory=list)
    verification_error_observation_indexes: list[int] = Field(default_factory=list)
    records: list[SemanticAgreementRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_dataset(self):
        indexes = [record.observation_index for record in self.records]
        unreviewed = self.unreviewed_observation_indexes
        verification_errors = self.verification_error_observation_indexes

        if len(indexes) != len(set(indexes)):
            raise ValueError("Agreement observation indexes must be unique")

        if self.compared_observations != len(self.records):
            raise ValueError(
                "Compared observation count must match the number of records"
            )

        if self.compared_observations > self.total_observations:
            raise ValueError(
                "Compared observations cannot exceed total observations"
            )

        if len(unreviewed) != len(set(unreviewed)):
            raise ValueError("Unreviewed observation indexes must be unique")

        if set(indexes) & set(unreviewed):
            raise ValueError(
                "Reviewed and unreviewed observations cannot overlap"
            )

        if len(verification_errors) != len(set(verification_errors)):
            raise ValueError("Verification error indexes must be unique")

        if set(indexes) & set(verification_errors):
            raise ValueError("Compared and verification-error observations cannot overlap")

        all_indexes = set(indexes) | set(unreviewed) | set(verification_errors)
        expected_indexes = set(range(1, self.total_observations + 1))

        if all_indexes != expected_indexes:
            raise ValueError(
                "Compared, unreviewed, and verification-error indexes must cover every observation"
            )

        return self


def build_semantic_agreement_dataset(
    comparison: PaperComparison,
    human_dataset: ComparisonEvaluationDataset,
    semantic_report: SemanticVerificationReport,
) -> SemanticAgreementDataset:
    """Pair AI and human verdicts after validating their shared provenance."""

    if not isinstance(comparison, PaperComparison):
        raise TypeError("comparison must be a PaperComparison")

    if not isinstance(human_dataset, ComparisonEvaluationDataset):
        raise TypeError(
            "human_dataset must be a ComparisonEvaluationDataset"
        )

    if not isinstance(semantic_report, SemanticVerificationReport):
        raise TypeError(
            "semantic_report must be a SemanticVerificationReport"
        )

    validate_semantic_verification_report(comparison, semantic_report)

    if human_dataset.total_observations != len(comparison.observations):
        raise ValueError("Human dataset observation count mismatch")

    if human_dataset.reviewed_observations != len(human_dataset.records):
        raise ValueError("Human reviewed observation count mismatch")

    if human_dataset.reviewed_observations + len(
        human_dataset.unreviewed_observation_indexes
    ) != human_dataset.total_observations:
        raise ValueError("Human review coverage does not match total observations")

    reviewed_indexes = set()
    unreviewed_indexes = set(
        human_dataset.unreviewed_observation_indexes
    )

    records_by_index = {}

    for human_record in human_dataset.records:
        index = human_record.observation_index

        if index < 1 or index > len(comparison.observations):
            raise ValueError(f"Invalid human review index: {index}")

        if index in reviewed_indexes:
            raise ValueError(f"Duplicate human review index: {index}")

        observation = comparison.observations[index - 1]

        expected_evidence_ids = [
            citation.evidence_id
            for citation in observation.citations
        ]

        if human_record.dimension != observation.dimension:
            raise ValueError(f"Human dimension mismatch at observation {index}")

        if human_record.observation_text != observation.observation:
            raise ValueError(
                f"Human observation text mismatch at observation {index}"
            )

        if human_record.evidence_ids != expected_evidence_ids:
            raise ValueError(
                f"Human evidence ID mismatch at observation {index}"
            )

        reviewed_indexes.add(index)
        records_by_index[index] = human_record

    expected_indexes = set(range(1, len(comparison.observations) + 1))

    if reviewed_indexes & unreviewed_indexes:
        raise ValueError("Reviewed and unreviewed indexes overlap")

    if reviewed_indexes | unreviewed_indexes != expected_indexes:
        raise ValueError(
            "Human reviewed and unreviewed indexes must cover "
            "every comparison observation"
        )

    semantic_by_index = {
        item.observation_index: item
        for item in semantic_report.verifications
    }

    verification_error_indexes = sorted(
        item.observation_index
        for item in semantic_report.verifications
        if item.status == "error"
    )
    agreement_records = []

    for index in sorted(reviewed_indexes):
        human_record = records_by_index[index]
        semantic_record = semantic_by_index[index]
        if semantic_record.status == "error":
            continue

        agreement_records.append(
            SemanticAgreementRecord(
                observation_index=index,
                dimension=human_record.dimension,
                observation_text=human_record.observation_text,
                evidence_ids=human_record.evidence_ids,
                human_outcome=human_record.human_outcome,
                semantic_outcome=semantic_record.outcome,
                human_explanation=human_record.human_explanation,
                semantic_explanation=semantic_record.explanation,
            )
        )

    return SemanticAgreementDataset(
        provider=semantic_report.provider,
        model=semantic_report.model,
        total_observations=human_dataset.total_observations,
        compared_observations=len(agreement_records),
        unreviewed_observation_indexes=sorted(unreviewed_indexes),
        verification_error_observation_indexes=verification_error_indexes,
        records=agreement_records,
    )
