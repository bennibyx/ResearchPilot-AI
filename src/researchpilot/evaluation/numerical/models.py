"""Validated models for evidence-grounded numerical verification."""

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


NumericalRelation = Literal[
    "greater_than",
    "less_than",
    "equal_to",
]

NumericalVerificationOutcome = Literal[
    "supported",
    "contradicted",
    "insufficient_evidence",
    "context_mismatch",
]


class NumericalEvidenceValue(BaseModel):
    """One numerical value extracted from a research evidence passage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str = Field(min_length=1)
    evidence_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)

    dataset: str = Field(min_length=1)
    model: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    evaluation_split: str = Field(min_length=1)

    value: Decimal
    unit: str = Field(default="score", min_length=1)

    # Exact PDF table provenance
    table_id: str = Field(min_length=1)
    table_bbox: tuple[float, float, float, float]
    cell_bbox: tuple[float, float, float, float]
    row_index: int = Field(ge=0)
    column_index: int = Field(ge=0)
    table_confidence: float = Field(ge=0, le=1)

    # Original source representation
    source_text: str = Field(min_length=1)
    source_metric_label: str = Field(min_length=1)
    caption_text: str | None = None

    @model_validator(mode="after")
    def validate_nonblank_metadata(self):
        fields = (
            self.document_id, self.evidence_id, self.chunk_id,
            self.dataset, self.model, self.metric,
            self.evaluation_split, self.unit, self.table_id,
            self.source_text, self.source_metric_label,
        )
        if any(not field.strip() for field in fields):
            raise ValueError("Numerical evidence metadata cannot be blank")

        if not self.value.is_finite():
            raise ValueError("Numerical evidence value must be finite")

        for name, bbox in (
            ("table_bbox", self.table_bbox),
            ("cell_bbox", self.cell_bbox),
        ):
            if not all(Decimal(str(v)).is_finite() for v in bbox):
                raise ValueError(f"{name} coordinates must be finite")
            x0, y0, x1, y1 = bbox
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f"{name} must have positive width and height")

        table_x0, table_y0, table_x1, table_y1 = self.table_bbox
        cell_x0, cell_y0, cell_x1, cell_y1 = self.cell_bbox
        tolerance = 1.0

        if (
            cell_x0 < table_x0 - tolerance
            or cell_y0 < table_y0 - tolerance
            or cell_x1 > table_x1 + tolerance
            or cell_y1 > table_y1 + tolerance
        ):
            raise ValueError("Cell bounding box must lie within table bounding box")

        try:
            source_value = Decimal(self.source_text.strip().replace(",", ""))
        except Exception as exc:
            raise ValueError("Source text must be a numeric cell value") from exc

        if not source_value.is_finite() or source_value != self.value:
            raise ValueError("Source text numeric value must match stored value")

        if self.caption_text is not None and not self.caption_text.strip():
            raise ValueError("Caption text cannot be blank when provided")

        return self



class NumericalComparisonClaim(BaseModel):
    """A structured comparison between two research model results."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject_model: str = Field(min_length=1)
    relation: NumericalRelation
    object_model: str = Field(min_length=1)

    dataset: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    evaluation_split: str = Field(min_length=1)
    unit: str = Field(default="score", min_length=1)

    @model_validator(mode="after")
    def validate_claim(self):
        fields = (
            self.subject_model,
            self.object_model,
            self.dataset,
            self.metric,
            self.evaluation_split,
            self.unit,
        )

        if any(not field.strip() for field in fields):
            raise ValueError("Numerical claim metadata cannot be blank")

        if self.subject_model.casefold() == self.object_model.casefold():
            raise ValueError("Compared models must be different")

        return self


class NumericalVerificationResult(BaseModel):
    """Auditable result of a deterministic numerical comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: NumericalVerificationOutcome
    explanation: str = Field(min_length=1)

    subject_value: Decimal | None = None
    object_value: Decimal | None = None

    evidence_ids: tuple[str, ...] = ()
    document_ids: tuple[str, ...] = ()
    page_numbers: tuple[int, ...] = ()
