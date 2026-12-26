"""Orchestrate semantic verification of paper comparison observations."""

from researchpilot.research.models import PaperComparison
from researchpilot.research.semantic_provider import SemanticVerifier
from researchpilot.research.semantic_verification import (
    SemanticVerificationReport,
    build_semantic_verification_requests,
    validate_semantic_verification_report,
)


def verify_comparison_semantics(
    comparison: PaperComparison,
    verifier: SemanticVerifier,
    *,
    provider: str,
    model: str,
) -> SemanticVerificationReport:
    """Verify every comparison observation and return a validated report."""

    if not isinstance(comparison, PaperComparison):
        raise TypeError("comparison must be a PaperComparison")

    if verifier is None or not callable(getattr(verifier, "verify", None)):
        raise TypeError("verifier must implement the SemanticVerifier interface")

    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("provider cannot be empty")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model cannot be empty")

    requests = build_semantic_verification_requests(comparison)
    verifications = []

    for request in requests:
        try:
            verification = verifier.verify(request)
        except Exception as exc:
            from researchpilot.research.semantic_verification import (
                SemanticVerification,
            )

            verifications.append(
                SemanticVerification(
                    observation_index=request.observation_index,
                    dimension=request.dimension,
                    observation_text=request.observation_text,
                    evidence_ids=[
                        item.evidence_id for item in request.evidence
                    ],
                    status="error",
                    outcome=None,
                    explanation="Semantic verification could not be completed.",
                    execution_error=str(exc)[:1000] or type(exc).__name__,
                )
            )
            continue

        verifications.append(verification)
    report = SemanticVerificationReport(
        comparison_document_ids=comparison.document_ids,
        provider=provider.strip(),
        model=model.strip(),
        verifications=verifications,
    )

    validate_semantic_verification_report(comparison, report)

    return report
