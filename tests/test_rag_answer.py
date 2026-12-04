import pytest
from pydantic import ValidationError

from researchpilot.rag.answer import (
    AnswerClaim,
    EvidenceCitation,
    ResearchAnswer,
)


def test_valid_evidence_citation():
    citation = EvidenceCitation(evidence_id="E1")

    assert citation.evidence_id == "E1"


@pytest.mark.parametrize("invalid_id", ["E0", "E-1", "E", "e1", "1"])
def test_rejects_invalid_evidence_id(invalid_id):
    with pytest.raises(ValidationError):
        EvidenceCitation(evidence_id=invalid_id)


def test_valid_answer_claim():
    claim = AnswerClaim(
        statement="Attention allows tokens to exchange information.",
        claim_type="reported_finding",
        citations=[EvidenceCitation(evidence_id="E1")],
    )

    assert claim.claim_type == "reported_finding"
    assert len(claim.citations) == 1


def test_claim_requires_at_least_one_citation():
    with pytest.raises(ValidationError):
        AnswerClaim(
            statement="Attention allows tokens to exchange information.",
            claim_type="reported_finding",
            citations=[],
        )


def test_claim_rejects_duplicate_citations():
    with pytest.raises(ValidationError, match="Duplicate evidence citations"):
        AnswerClaim(
            statement="Attention allows tokens to exchange information.",
            claim_type="reported_finding",
            citations=[
                EvidenceCitation(evidence_id="E1"),
                EvidenceCitation(evidence_id="E1"),
            ],
        )


@pytest.mark.parametrize(
    "claim_type",
    [
        "reported_finding",
        "inferred_observation",
        "proposed_hypothesis",
    ],
)
def test_supports_all_claim_types(claim_type):
    claim = AnswerClaim(
        statement="Example research claim.",
        claim_type=claim_type,
        citations=[EvidenceCitation(evidence_id="E1")],
    )

    assert claim.claim_type == claim_type


def test_valid_research_answer():
    answer = ResearchAnswer(
        question="How does attention work?",
        summary="Attention enables contextual information exchange.",
        claims=[
            AnswerClaim(
                statement="Attention enables contextual information exchange.",
                claim_type="reported_finding",
                citations=[EvidenceCitation(evidence_id="E1")],
            )
        ],
    )

    assert len(answer.claims) == 1
    assert answer.insufficient_evidence is False


def test_allows_answer_with_insufficient_evidence():
    answer = ResearchAnswer(
        question="What is the effect on an untested dataset?",
        summary="The available evidence is insufficient to determine this.",
        insufficient_evidence=True,
    )

    assert answer.claims == []
    assert answer.insufficient_evidence is True


def test_rejects_claims_when_evidence_is_insufficient():
    with pytest.raises(ValidationError, match="cannot contain research claims"):
        ResearchAnswer(
            question="What is the effect?",
            summary="There is insufficient evidence.",
            insufficient_evidence=True,
            claims=[
                AnswerClaim(
                    statement="Example claim.",
                    claim_type="inferred_observation",
                    citations=[EvidenceCitation(evidence_id="E1")],
                )
            ],
        )


def test_rejects_empty_question():
    with pytest.raises(ValidationError, match="Question cannot be empty"):
        ResearchAnswer(
            question=" ",
            summary="Some summary.",
        )


def test_rejects_empty_summary():
    with pytest.raises(ValidationError, match="Answer summary cannot be empty"):
        ResearchAnswer(
            question="Explain attention.",
            summary=" ",
        )
