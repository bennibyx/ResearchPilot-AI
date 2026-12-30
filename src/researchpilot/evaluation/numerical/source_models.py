"""Source-level models for numerical values extracted from scientific PDFs."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractedNumericalValue(BaseModel):
    """A numerical value linked to its original PDF table cell."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_name: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    table_id: str = Field(min_length=1)

    row_index: int = Field(ge=0)
    column_index: int = Field(ge=0)

    cell_bbox: tuple[float, float, float, float]

    model: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    evaluation_split: str = Field(min_length=1)

    value: Decimal
    unit: str = Field(default="score", min_length=1)

    @model_validator(mode="after")
    def validate_source_value(self):
        text_fields = (
            self.document_name,
            self.table_id,
            self.model,
            self.dataset,
            self.metric,
            self.evaluation_split,
            self.unit,
        )

        if any(not value.strip() for value in text_fields):
            raise ValueError("Numerical source metadata cannot be blank")

        if not self.value.is_finite():
            raise ValueError("Numerical value must be finite")

        x0, y0, x1, y1 = self.cell_bbox

        if not all(
            __import__("math").isfinite(value)
            for value in self.cell_bbox
        ):
            raise ValueError("Cell coordinates must be finite")

        if x1 < x0 or y1 < y0:
            raise ValueError("Invalid cell bounding box")

        return self
