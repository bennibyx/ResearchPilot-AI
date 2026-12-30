"""Orchestration for generating and semantically verifying paper comparisons."""

from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from researchpilot.rag.context import AssembledContext
from researchpilot.research.models import PaperComparison
from researchpilot.research.semantic_orchestrator import (
    verify_comparison_semantics,
)
from researchpilot.research.semantic_verification import (
    SemanticVerificationReport,
)


class VerifiedPaperComparison(BaseModel):
    """A comparison paired with its observation-level verification report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparison: PaperComparison
    verification_report: SemanticVerificationReport

    @model_validator(mode="after")
    def validate_alignment(self):
        if (
            self.verification_report.comparison_document_ids
            != self.comparison.document_ids
        ):
            raise ValueError(
                "Verification report document IDs must match the comparison"
            )

        expected_indexes = set(
            range(1, len(self.comparison.observations) + 1)
        )
        actual_indexes = {
            item.observation_index
            for item in self.verification_report.verifications
        }
        if actual_indexes != expected_indexes:
            raise ValueError(
                "Every comparison observation must have exactly one "
                "verification result"
            )

        for verification in self.verification_report.verifications:
            observation = self.comparison.observations[
                verification.observation_index - 1
            ]
            if verification.dimension != observation.dimension:
                raise ValueError(
                    "Verification dimension does not match its observation"
                )
            if verification.observation_text != observation.observation:
                raise ValueError(
                    "Verification text does not match its observation"
                )

            expected_evidence_ids = [
                citation.evidence_id
                for citation in observation.citations
            ]
            if verification.evidence_ids != expected_evidence_ids:
                raise ValueError(
                    "Verification evidence IDs do not match their observation"
                )

        return self


def run_verified_comparison(
    pipeline: Any,
    context: AssembledContext,
    document_ids: list[str],
    verifier: Any,
    *,
    provider: str,
    model: str,
    dimension_evidence: dict[str, dict[str, list[str]]] | None = None,
) -> VerifiedPaperComparison:
    """Generate a paper comparison and verify every resulting observation."""

    if pipeline is None or not callable(getattr(pipeline, "run", None)):
        raise TypeError("pipeline must provide a callable run method")

    comparison = pipeline.run(
        context,
        document_ids,
        dimension_evidence=dimension_evidence,
    )
    if not isinstance(comparison, PaperComparison):
        raise TypeError("Pipeline must return a PaperComparison")

    report = verify_comparison_semantics(
        comparison,
        verifier,
        provider=provider,
        model=model,
    )

    return VerifiedPaperComparison(
        comparison=comparison,
        verification_report=report,
    )
