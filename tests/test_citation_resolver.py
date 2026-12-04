import pytest

from researchpilot.rag.answer import (
    AnswerClaim,
    EvidenceCitation,
    ResearchAnswer,
)
from researchpilot.rag.citation_resolver import CitationResolver
from researchpilot.rag.context import (
    AssembledContext,
    EvidenceItem,
)


def make_evidence(evidence_id="E1", page_number=4):
    return EvidenceItem(
        evidence_id=evidence_id,
        document_id="doc-001",
        chunk_id=f"chunk-{evidence_id}",
        document_name="attention_is_all_you_need.pdf",
        page_number=page_number,
        section_title="Scaled Dot-Product Attention",
        text="Attention is computed using queries, keys and values.",
        start_char=0,
        end_char=55,
    )


def make_context(evidence):
    return AssembledContext(
        question="How does attention work?",
        evidence=evidence,
        context_text="Test evidence",
        excluded_chunk_ids=[],
        context_char_count=13,
    )


def make_answer(evidence_ids):
    return ResearchAnswer(
        question="How does attention work?",
        summary="Attention uses queries, keys and values.",
        claims=[
            AnswerClaim(
                statement="Attention uses queries, keys and values.",
                claim_type="reported_finding",
                citations=[
                    EvidenceCitation(evidence_id=evidence_id)
                    for evidence_id in evidence_ids
                ],
            )
        ],
    )


def test_resolves_citation_to_original_source():
    context = make_context([make_evidence()])
    answer = make_answer(["E1"])

    result = CitationResolver.resolve(answer, context)

    citation = result[0].citations[0]

    assert citation.evidence_id == "E1"
    assert citation.document_name == "attention_is_all_you_need.pdf"
    assert citation.page_number == 4
    assert citation.section_title == "Scaled Dot-Product Attention"
    assert citation.chunk_id == "chunk-E1"
    assert citation.text.startswith("Attention is computed")


def test_resolves_multiple_citations():
    context = make_context([
        make_evidence("E1", 4),
        make_evidence("E2", 5),
    ])
    answer = make_answer(["E1", "E2"])

    result = CitationResolver.resolve(answer, context)

    assert len(result[0].citations) == 2
    assert [c.page_number for c in result[0].citations] == [4, 5]


def test_rejects_unknown_citation():
    context = make_context([make_evidence("E1")])
    answer = make_answer(["E2"])

    with pytest.raises(ValueError, match="E2"):
        CitationResolver.resolve(answer, context)


def test_rejects_duplicate_evidence_ids():
    context = make_context([
        make_evidence("E1"),
        make_evidence("E1", 5),
    ])
    answer = make_answer(["E1"])

    with pytest.raises(ValueError, match="Duplicate evidence ID"):
        CitationResolver.resolve(answer, context)
