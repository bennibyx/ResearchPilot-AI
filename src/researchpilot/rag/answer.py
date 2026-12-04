"""Structured, evidence-linked research answer models."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceCitation(BaseModel):
    """Reference to an evidence item in an assembled context."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(pattern=r"^E[1-9][0-9]*$")


class AnswerClaim(BaseModel):
    """A research claim with its classification and supporting evidence."""

    model_config = ConfigDict(frozen=True)

    statement: str = Field(min_length=1)

    claim_type: Literal[
        "reported_finding",
        "inferred_observation",
        "proposed_hypothesis",
    ]

    citations: list[EvidenceCitation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_claim(self):
        if not self.statement.strip():
            raise ValueError("Claim statement cannot be empty")

        evidence_ids = [
            citation.evidence_id for citation in self.citations
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Duplicate evidence citations are not allowed")

        return self


class ResearchAnswer(BaseModel):
    """Structured answer generated from retrieved research evidence."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(min_length=1)

    summary: str = Field(min_length=1)

    claims: list[AnswerClaim] = Field(default_factory=list)

    insufficient_evidence: bool = False

    @model_validator(mode="after")
    def validate_answer(self):
        if not self.question.strip():
            raise ValueError("Question cannot be empty")

        if not self.summary.strip():
            raise ValueError("Answer summary cannot be empty")

        if self.insufficient_evidence and self.claims:
            raise ValueError(
                "An answer marked as having insufficient evidence "
                "cannot contain research claims"
            )

        return self
