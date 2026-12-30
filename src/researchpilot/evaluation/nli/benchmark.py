"""Validated datasets for experimental NLI evaluation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from researchpilot.evaluation.nli.metrics import NLILabel


NLICategory = Literal[
    "direct_support",
    "paraphrased_support",
    "direct_contradiction",
    "numerical_claim",
    "scope",
    "attribution",
    "unrelated_evidence",
    "document_context",
    "qualified_claim",
]

NLIDifficulty = Literal["easy", "moderate", "hard"]

NLISourceType = Literal["controlled", "paper_excerpt"]
NLIReviewStatus = Literal[
    "unreviewed",
    "source_verified",
    "adjudicated",
]


class NLIExample(BaseModel):
    """One manually labelled NLI evaluation example."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    example_id: str = Field(min_length=1)
    category: NLICategory
    document_title: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    expected_label: NLILabel
    difficulty: NLIDifficulty
    source_type: NLISourceType
    source_reference: str | None = None
    annotation_rationale: str | None = None
    review_status: NLIReviewStatus = "unreviewed"
    reviewer_notes: str | None = None

    @model_validator(mode="after")
    def validate_review_metadata(self):
        if self.review_status != "unreviewed":
            if not self.annotation_rationale or not self.annotation_rationale.strip():
                raise ValueError(
                    "Reviewed examples require an annotation rationale"
                )
            if not self.source_reference or not self.source_reference.strip():
                raise ValueError(
                    "Reviewed examples require a source reference"
                )
        return self


class NLIBenchmarkDataset(BaseModel):
    """A validated collection of manually labelled NLI examples."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    examples: list[NLIExample] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_example_ids(self):
        ids = [example.example_id for example in self.examples]

        if len(ids) != len(set(ids)):
            raise ValueError("NLI example IDs must be unique")

        return self
