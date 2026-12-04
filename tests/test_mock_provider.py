from researchpilot.rag.context import (
    AssembledContext,
    EvidenceItem,
)
from researchpilot.rag.mock_provider import MockResearchAnswerProvider


def make_context(evidence=True):
    items = []

    if evidence:
        items.append(
            EvidenceItem(
                evidence_id="E1",
                document_id="doc-1",
                chunk_id="chunk-1",
                document_name="attention-paper.pdf",
                page_number=3,
                section_title="Introduction",
                text="Attention enables contextual information exchange.",
                start_char=0,
                end_char=52,
            )
        )

    return AssembledContext(
        question="How does attention work?",
        evidence=items,
        context_text="Test evidence context." if evidence else "",
        excluded_chunk_ids=[],
        context_char_count=23 if evidence else 0,
    )


def test_mock_provider_generates_cited_answer():
    provider = MockResearchAnswerProvider()

    answer = provider.generate(make_context())

    assert answer.question == "How does attention work?"
    assert answer.insufficient_evidence is False
    assert len(answer.claims) == 1
    assert answer.claims[0].citations[0].evidence_id == "E1"


def test_mock_provider_handles_empty_evidence():
    provider = MockResearchAnswerProvider()

    answer = provider.generate(make_context(evidence=False))

    assert answer.insufficient_evidence is True
    assert answer.claims == []
    assert "insufficient" in answer.summary.lower()


def test_mock_provider_rejects_invalid_context():
    provider = MockResearchAnswerProvider()

    import pytest

    with pytest.raises(TypeError, match="AssembledContext"):
        provider.generate("invalid context")
