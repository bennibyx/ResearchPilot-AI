"""Provider-independent contract for claim-to-evidence entailment checking."""

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator


EvidenceEntailmentLabel = Literal[
    "entailment",
    "contradiction",
    "neutral",
    "error",
]


class EvidenceEntailmentResult(BaseModel):
    """Result of independently checking one claim against one quotation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: EvidenceEntailmentLabel
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_explanation(self):
        if not self.explanation.strip():
            raise ValueError("Explanation cannot be empty")
        return self


class EvidenceEntailmentChecker(Protocol):
    """Contract for interchangeable claim-to-evidence checking providers."""

    def check(
        self,
        claim_aspect: str,
        evidence_quote: str,
    ) -> EvidenceEntailmentResult:
        """Assess whether the quotation entails or contradicts the claim."""
        ...
