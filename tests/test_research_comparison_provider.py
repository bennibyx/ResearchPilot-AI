"""Tests for the paper comparison provider interface."""

from researchpilot.rag.context import AssembledContext
from researchpilot.research.models import PaperComparisonDraft
from researchpilot.research.provider import PaperComparisonProvider


class FakeComparisonProvider:
    """Deterministic provider for testing the comparison contract."""

    def generate(self, context, document_ids):
        return PaperComparisonDraft(
            document_ids=document_ids,
            observations=[],
            insufficient_evidence_dimensions=["results"],
        )


def test_fake_provider_implements_comparison_contract():
    context = AssembledContext(
        question="Compare the selected papers.",
        evidence=[],
        context_text="",
        excluded_chunk_ids=[],
        context_char_count=0,
    )

    provider: PaperComparisonProvider = FakeComparisonProvider()

    result = provider.generate(
        context,
        ["paper-a", "paper-b"],
    )

    assert isinstance(result, PaperComparisonDraft)
    assert result.document_ids == ["paper-a", "paper-b"]
    assert result.insufficient_evidence_dimensions == ["results"]
