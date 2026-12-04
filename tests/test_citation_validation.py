import pytest

from researchpilot.rag.answer import (
    AnswerClaim,
    EvidenceCitation,
    ResearchAnswer,
)
from researchpilot.rag.context import AssembledContext, EvidenceItem
from researchpilot.rag.citation_validation import CitationValidator


def make_evidence(evidence_id="E1"):
    return EvidenceItem(
        evidence_id=evidence_id,
        document_id="doc-1",
        chunk_id="chunk-1",
        document_name="attention-paper.pdf",
        page_number=3,
        section_title="Introduction",
        text="Attention enables contextual information exchange.",
        start_char=0,
        end_char=52,
    )


def make_context(evidence_ids=("E1", "E2")):
    evidence = [
        make_evidence(evidence_id)
        for evidence_id in evidence_ids
    ]

    return AssembledContext(
        question="How does attention work?",
        evidence=evidence,
        context_text="Test evidence context.",
        excluded_chunk_ids=[],
        context_char_count=len("Test evidence context."),
    )


def make_answer(citation_ids=("E1",)):
    return ResearchAnswer(
        question="How does attention work?",
        summary="Attention enables contextual information exchange.",
        claims=[
            AnswerClaim(
                statement="Attention enables contextual information exchange.",
                claim_type="reported_finding",
                citations=[
                    EvidenceCitation(evidence_id=evidence_id)
                    for evidence_id in citation_ids
                ],
            )
        ],
    )


def test_validator_accepts_valid_citations():
    CitationValidator.validate(
        make_answer(("E1", "E2")),
        make_context(("E1", "E2")),
    )


def test_validator_rejects_unknown_citation():
    with pytest.raises(
        ValueError,
        match="E99",
    ):
        CitationValidator.validate(
            make_answer(("E99",)),
            make_context(("E1", "E2")),
        )


def test_validator_reports_all_unknown_citations():
    with pytest.raises(ValueError) as exc_info:
        CitationValidator.validate(
            make_answer(("E1", "E98", "E99")),
            make_context(("E1", "E2")),
        )

    message = str(exc_info.value)
    assert "E98" in message
    assert "E99" in message


def test_validator_rejects_duplicate_context_evidence_ids():
    with pytest.raises(
        ValueError,
        match="duplicate evidence IDs",
    ):
        CitationValidator.validate(
            make_answer(("E1",)),
            make_context(("E1", "E1")),
        )


def test_validator_accepts_answer_without_claims():
    answer = ResearchAnswer(
        question="What is known?",
        summary="The available evidence is insufficient.",
        insufficient_evidence=True,
    )

    CitationValidator.validate(answer, make_context())


def test_validator_rejects_invalid_answer_type():
    with pytest.raises(TypeError, match="ResearchAnswer"):
        CitationValidator.validate(
            "not an answer",
            make_context(),
        )


def test_validator_rejects_invalid_context_type():
    with pytest.raises(TypeError, match="AssembledContext"):
        CitationValidator.validate(
            make_answer(),
            "not a context",
        )
