"""Conservative acceptance gate for semantically verified comparisons."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from researchpilot.research.models import (
    REQUIRED_COMPARISON_DIMENSIONS,
    PaperComparison,
    PaperEvidenceCoverage,
)
from researchpilot.research.semantic_verification import (
    SemanticVerificationReport,
    validate_semantic_verification_report,
)


class RejectedSemanticObservation(BaseModel):
    """Audit record for an observation excluded by semantic verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_index: int
    dimension: str
    observation: str
    evidence_ids: list[str]
    verification_status: Literal["completed", "error"]
    verification_outcome: str | None
    explanation: str
    execution_error: str | None = None


class SemanticAcceptanceResult(BaseModel):
    """Accepted comparison and diagnostics for rejected observations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparison: PaperComparison
    rejected_observations: list[RejectedSemanticObservation]


def build_semantically_accepted_comparison(
    comparison: PaperComparison,
    report: SemanticVerificationReport,
) -> SemanticAcceptanceResult:
    """Keep only fully supported observations and recalculate coverage.

    The original comparison and verification report are never modified.
    Partial support, insufficient evidence, unsupported claims, and
    verifier errors are all excluded from the accepted comparison.
    """

    validate_semantic_verification_report(comparison, report)

    verification_by_index = {
        item.observation_index: item
        for item in report.verifications
    }

    accepted_observations = []
    rejected_observations = []

    for index, observation in enumerate(comparison.observations, start=1):
        verification = verification_by_index[index]

        is_accepted = (
            verification.status == "completed"
            and verification.outcome == "supported"
        )

        if is_accepted:
            accepted_observations.append(observation)
            continue

        rejected_observations.append(
            RejectedSemanticObservation(
                observation_index=index,
                dimension=observation.dimension,
                observation=observation.observation,
                evidence_ids=[
                    citation.evidence_id
                    for citation in observation.citations
                ],
                verification_status=verification.status,
                verification_outcome=verification.outcome,
                explanation=verification.explanation,
                execution_error=verification.execution_error,
            )
        )

    accepted_dimensions = {
        observation.dimension
        for observation in accepted_observations
    }

    required_dimensions = set(REQUIRED_COMPARISON_DIMENSIONS)

    insufficient_dimensions = sorted(
        required_dimensions - accepted_dimensions
    )

    # An incomplete dimension is meaningful only if at least one
    # observation for that dimension survived the acceptance gate.
    incomplete_dimensions = sorted(
        (
            set(comparison.incompletely_covered_dimensions)
            & accepted_dimensions
        )
        - set(insufficient_dimensions)
    )

    paper_coverage = []

    for document_id in comparison.document_ids:
        paper_dimensions = {
            observation.dimension
            for observation in accepted_observations
            if any(
                citation.document_id == document_id
                for citation in observation.citations
            )
        }

        paper_coverage.append(
            PaperEvidenceCoverage(
                document_id=document_id,
                insufficient_evidence_dimensions=sorted(
                    required_dimensions - paper_dimensions
                ),
            )
        )

    accepted_comparison = PaperComparison(
        document_ids=comparison.document_ids,
        observations=accepted_observations,
        insufficient_evidence_dimensions=insufficient_dimensions,
        incompletely_covered_dimensions=incomplete_dimensions,
        paper_coverage=paper_coverage,
        numeric_rejections=comparison.numeric_rejections,
        extraction_rejections=comparison.extraction_rejections,
    )

    return SemanticAcceptanceResult(
        comparison=accepted_comparison,
        rejected_observations=rejected_observations,
    )
