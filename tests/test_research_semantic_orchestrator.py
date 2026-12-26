"""Tests for semantic verification orchestration."""

import pytest

from pydantic import ValidationError

from researchpilot.research.semantic_orchestrator import (
    verify_comparison_semantics,
)
from researchpilot.research.semantic_verification import (
    SemanticVerification,
)

from test_research_semantic_verification import make_comparison


class FakeSemanticVerifier:
    """Deterministic verifier for orchestration tests."""

    def __init__(self):
        self.requests = []

    def verify(self, request):
        self.requests.append(request)

        return SemanticVerification(
            observation_index=request.observation_index,
            dimension=request.dimension,
            observation_text=request.observation_text,
            evidence_ids=[
                item.evidence_id for item in request.evidence
            ],
            outcome="supported",
            supported_aspects=["The research claim is supported by the supplied evidence."],
            explanation="The supplied evidence supports the claim.",
        )


def test_orchestrator_verifies_every_observation():
    comparison = make_comparison()
    verifier = FakeSemanticVerifier()

    report = verify_comparison_semantics(
        comparison,
        verifier,
        provider="test-provider",
        model="test-model",
    )

    assert len(verifier.requests) == len(comparison.observations)
    assert len(report.verifications) == len(comparison.observations)
    assert report.provider == "test-provider"
    assert report.model == "test-model"

    for index, verification in enumerate(
        report.verifications,
        start=1,
    ):
        assert verification.observation_index == index
        assert verification.outcome == "supported"


def test_orchestrator_preserves_original_comparison():
    comparison = make_comparison()
    original_observations = comparison.observations
    original_document_ids = comparison.document_ids

    verify_comparison_semantics(
        comparison,
        FakeSemanticVerifier(),
        provider="test-provider",
        model="test-model",
    )

    assert comparison.observations == original_observations
    assert comparison.document_ids == original_document_ids


def test_orchestrator_rejects_invalid_comparison():
    with pytest.raises(TypeError, match="PaperComparison"):
        verify_comparison_semantics(
            {},
            FakeSemanticVerifier(),
            provider="test-provider",
            model="test-model",
        )


def test_orchestrator_rejects_invalid_verifier():
    comparison = make_comparison()

    with pytest.raises(TypeError, match="SemanticVerifier"):
        verify_comparison_semantics(
            comparison,
            object(),
            provider="test-provider",
            model="test-model",
        )


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("", "test-model"),
        ("test-provider", ""),
        (" ", "test-model"),
        ("test-provider", " "),
    ],
)
def test_orchestrator_rejects_empty_provider_or_model(
    provider,
    model,
):
    with pytest.raises(ValueError):
        verify_comparison_semantics(
            make_comparison(),
            FakeSemanticVerifier(),
            provider=provider,
            model=model,
        )


def test_orchestrator_records_provider_failure():
    class FailingVerifier:
        def verify(self, request):
            raise ValueError("Simulated provider failure")

    comparison = make_comparison()
    report = verify_comparison_semantics(
        comparison,
        FailingVerifier(),
        provider="test-provider",
        model="test-model",
    )

    assert len(report.verifications) == len(comparison.observations)
    assert all(item.status == "error" for item in report.verifications)
    assert all(item.outcome is None for item in report.verifications)
    assert all(
        "Simulated provider failure" in item.execution_error
        for item in report.verifications
    )

def test_orchestrator_rejects_wrong_verification_provenance():
    class IncorrectVerifier:
        def verify(self, request):
            return SemanticVerification(
                observation_index=request.observation_index,
                dimension=request.dimension,
                observation_text=request.observation_text,
                evidence_ids=["E999"],
                outcome="supported",
            supported_aspects=["The research claim is supported by the supplied evidence."],
                explanation="Incorrect evidence provenance.",
            )

    with pytest.raises(
        ValueError,
        match="Evidence provenance mismatch",
    ):
        verify_comparison_semantics(
            make_comparison(),
            IncorrectVerifier(),
            provider="test-provider",
            model="test-model",
        )


def test_orchestrator_rejects_wrong_observation_index():
    class IncorrectVerifier:
        def verify(self, request):
            return SemanticVerification(
                observation_index=request.observation_index + 10,
                dimension=request.dimension,
                observation_text=request.observation_text,
                evidence_ids=[
                    item.evidence_id for item in request.evidence
                ],
                outcome="supported",
            supported_aspects=["The research claim is supported by the supplied evidence."],
                explanation="Incorrect observation index.",
            )

    with pytest.raises(
        ValueError,
        match="Every comparison observation",
    ):
        verify_comparison_semantics(
            make_comparison(),
            IncorrectVerifier(),
            provider="test-provider",
            model="test-model",
        )


def test_orchestrator_continues_after_one_observation_fails():
    class FailsOnSecondObservation:
        def __init__(self):
            self.calls = 0

        def verify(self, request):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("Second observation failed")

            return SemanticVerification(
                observation_index=request.observation_index,
                dimension=request.dimension,
                observation_text=request.observation_text,
                evidence_ids=[
                    item.evidence_id for item in request.evidence
                ],
                outcome="supported",
                supported_aspects=[
                    "The research claim is supported by the supplied evidence."
                ],
                explanation="Evidence supports the claim.",
            )

    comparison = make_comparison()
    verifier = FailsOnSecondObservation()

    report = verify_comparison_semantics(
        comparison,
        verifier,
        provider="test-provider",
        model="test-model",
    )

    assert verifier.calls == len(comparison.observations)
    assert len(report.verifications) == len(comparison.observations)

    failed = report.verifications[1]
    assert failed.observation_index == 2
    assert failed.status == "error"
    assert failed.outcome is None
    assert "Second observation failed" in failed.execution_error

    successful = [
        item for item in report.verifications if item.observation_index != 2
    ]
    assert successful
    assert all(item.status == "completed" for item in successful)
    assert all(item.outcome == "supported" for item in successful)
