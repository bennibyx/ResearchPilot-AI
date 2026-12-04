from researchpilot.rag.citation_validation import CitationValidator
from researchpilot.rag.context import AssembledContext, EvidenceItem
from researchpilot.rag.mock_provider import MockResearchAnswerProvider


def test_mock_provider_answer_passes_citation_validation():
    evidence = EvidenceItem(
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

    context = AssembledContext(
        question="How does attention work?",
        evidence=[evidence],
        context_text="Test evidence context.",
        excluded_chunk_ids=[],
        context_char_count=23,
    )

    provider = MockResearchAnswerProvider()
    answer = provider.generate(context)

    CitationValidator.validate(answer, context)


def test_insufficient_evidence_answer_passes_validation():
    context = AssembledContext(
        question="What does the paper conclude?",
        evidence=[],
        context_text="",
        excluded_chunk_ids=["chunk-1"],
        context_char_count=0,
    )

    provider = MockResearchAnswerProvider()
    answer = provider.generate(context)

    CitationValidator.validate(answer, context)

    assert answer.insufficient_evidence is True
    assert answer.claims == []
