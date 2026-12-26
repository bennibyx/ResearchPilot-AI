from math import isfinite
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PDFTextSpan(BaseModel):
    """A text span with its original PDF typography and layout identity."""

    text: str = Field(min_length=1)
    font: str = Field(min_length=1)
    font_size: float = Field(gt=0)
    font_flags: int = Field(ge=0)
    bbox: tuple[float, float, float, float]
    block_index: int = Field(ge=0)
    line_index: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_span(self):
        if not self.text.strip():
            raise ValueError("PDF text span cannot contain only whitespace")

        x0, y0, x1, y1 = self.bbox
        if x1 < x0 or y1 < y0:
            raise ValueError("Invalid PDF text span coordinates")

        return self


class PDFTextBlock(BaseModel):
    """A text block extracted from a PDF with its original page coordinates."""

    block_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    bbox: tuple[float, float, float, float]

    @model_validator(mode="after")
    def validate_block(self):
        if not self.text.strip():
            raise ValueError("PDF text block cannot contain only whitespace")

        x0, y0, x1, y1 = self.bbox

        if x1 < x0 or y1 < y0:
            raise ValueError("Invalid PDF text block coordinates")

        return self


def _validate_pdf_bbox(bbox: tuple[float, float, float, float]) -> None:
    """Validate finite, ordered PDF coordinates."""
    if not all(isfinite(value) for value in bbox):
        raise ValueError("PDF bounding box coordinates must be finite")

    x0, y0, x1, y1 = bbox

    if x1 < x0 or y1 < y0:
        raise ValueError("Invalid PDF bounding box coordinates")


class PDFCaption(BaseModel):
    """A figure or table caption with its original PDF location."""

    text: str = Field(min_length=1)
    bbox: tuple[float, float, float, float]
    block_index: int = Field(ge=0)
    caption_type: Literal["figure", "table"]
    caption_number: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_caption(self):
        if not self.text.strip():
            raise ValueError("PDF caption cannot contain only whitespace")

        _validate_pdf_bbox(self.bbox)
        return self


class PDFVisualRegion(BaseModel):
    """A spatially clustered visual region on a PDF page."""

    page_number: int = Field(ge=1)
    bbox: tuple[float, float, float, float]
    region_type: Literal["figure", "table", "unknown"]
    caption: PDFCaption | None = None
    associated_block_indices: list[int] = Field(default_factory=list)
    drawing_count: int = Field(default=0, ge=0)
    image_count: int = Field(default=0, ge=0)
    classification_reasons: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_region(self):
        _validate_pdf_bbox(self.bbox)

        if any(index < 0 for index in self.associated_block_indices):
            raise ValueError("Associated block indices cannot be negative")

        if len(set(self.associated_block_indices)) != len(
            self.associated_block_indices
        ):
            raise ValueError("Associated block indices must be unique")

        if any(not reason.strip() for reason in self.classification_reasons):
            raise ValueError("Classification reasons cannot be empty")

        if (
            self.caption is not None
            and self.region_type != "unknown"
            and self.caption.caption_type != self.region_type
        ):
            raise ValueError("Caption type must match the visual region type")

        return self


class PDFTableCell(BaseModel):
    """A reconstructed table cell with its logical column position."""

    text: str = Field(min_length=1)
    bbox: tuple[float, float, float, float]
    column_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_cell(self):
        if not self.text.strip():
            raise ValueError("Table cell text cannot contain only whitespace")
        _validate_pdf_bbox(self.bbox)
        return self


class PDFTableRow(BaseModel):
    """A reconstructed table row containing visually ordered cells."""

    cells: list[PDFTableCell] = Field(min_length=1)
    center_y: float

    @model_validator(mode="after")
    def validate_row(self):
        if not isfinite(self.center_y):
            raise ValueError("Table row center must be finite")
        return self


class PDFTableStructure(BaseModel):
    """A table candidate with reconstructed rows and logical column mappings."""

    page_number: int = Field(ge=1)
    bbox: tuple[float, float, float, float]
    row_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    block_indices: list[int] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    reasons: list[str] = Field(min_length=1)
    rows: list[PDFTableRow] = Field(min_length=1)
    header_rows: list[PDFTableRow] = Field(default_factory=list)
    column_anchors: list[float] = Field(min_length=1)
    section_labels: list[tuple[int, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_table(self):
        _validate_pdf_bbox(self.bbox)

        if self.row_count != len(self.rows):
            raise ValueError("row_count must match reconstructed rows")

        if self.column_count != len(self.column_anchors):
            raise ValueError("column_count must match column anchors")

        if any(not isfinite(anchor) for anchor in self.column_anchors):
            raise ValueError("Column anchors must be finite")

        if any(index < 0 for index in self.block_indices):
            raise ValueError("Block indices cannot be negative")

        if len(set(self.block_indices)) != len(self.block_indices):
            raise ValueError("Block indices must be unique")

        if any(not reason.strip() for reason in self.reasons):
            raise ValueError("Table detection reasons cannot be empty")

        for row in (*self.rows, *self.header_rows):
            for cell in row.cells:
                if (
                    cell.column_index is not None
                    and cell.column_index >= self.column_count
                ):
                    raise ValueError("Cell column index exceeds table columns")

        for row_index, label in self.section_labels:
            if not 0 <= row_index < self.row_count:
                raise ValueError("Section label row index is out of range")
            if not label.strip():
                raise ValueError("Section labels cannot be empty")

        return self


class PageContent(BaseModel):
    page_number: int = Field(ge=1)
    text: str
    character_count: int = Field(ge=0)
    has_text: bool
    image_count: int = Field(default=0, ge=0)
    text_blocks: list[PDFTextBlock] = Field(default_factory=list)
    text_spans: list[PDFTextSpan] = Field(default_factory=list)

    tables: list[PDFTableStructure] = Field(default_factory=list)

    @property
    def scan_suspected(self) -> bool:
        return self.image_count > 0 and self.character_count < 50

    @model_validator(mode="after")
    def validate_page_content(self):
        if self.character_count != len(self.text):
            raise ValueError(
                "character_count must match the length of text"
            )

        if self.has_text != bool(self.text.strip()):
            raise ValueError(
                "has_text must reflect whether text is present"
            )

        return self


class DocumentMetadata(BaseModel):
    title: str | None = None
    author: str | None = None
    subject: str | None = None
    creator: str | None = None


class DocumentQualityReport(BaseModel):
    total_pages: int = Field(ge=0)
    pages_with_text: int = Field(ge=0)
    pages_without_text: list[int]
    pages_with_images: list[int]
    suspected_scanned_pages: list[int]
    text_coverage_ratio: float = Field(ge=0, le=1)
    warnings: list[str]


class IngestedDocument(BaseModel):
    file_name: str
    source_path: str
    page_count: int = Field(ge=0)
    extracted_page_count: int = Field(ge=0)
    extraction_status: Literal[
        "extracted",
        "partially_extracted",
        "no_extractable_text",
    ]
    metadata: DocumentMetadata
    pages: list[PageContent]

    @property
    def suspected_scanned_pages(self) -> list[int]:
        return [
            page.page_number
            for page in self.pages
            if page.scan_suspected
        ]

    @property
    def quality_report(self) -> DocumentQualityReport:
        pages_with_text = [
            page.page_number for page in self.pages if page.has_text
        ]
        pages_without_text = [
            page.page_number for page in self.pages if not page.has_text
        ]
        pages_with_images = [
            page.page_number for page in self.pages if page.image_count > 0
        ]
        suspected_scanned_pages = self.suspected_scanned_pages

        coverage = (
            self.extracted_page_count / self.page_count
            if self.page_count > 0
            else 0.0
        )

        warnings = []

        if self.page_count == 0:
            warnings.append("The PDF contains no pages.")
        elif self.extracted_page_count == 0:
            warnings.append("No extractable text was found. OCR may be needed.")
        elif self.extracted_page_count < self.page_count:
            warnings.append("Some pages contain no extractable text.")

        if suspected_scanned_pages:
            warnings.append(
                "Some image-containing pages have little extractable text "
                "and may contain scanned content."
            )

        return DocumentQualityReport(
            total_pages=self.page_count,
            pages_with_text=len(pages_with_text),
            pages_without_text=pages_without_text,
            pages_with_images=pages_with_images,
            suspected_scanned_pages=suspected_scanned_pages,
            text_coverage_ratio=coverage,
            warnings=warnings,
        )

    @model_validator(mode="after")
    def validate_document(self):
        if self.page_count != len(self.pages):
            raise ValueError(
                "page_count must match the number of page records"
            )

        expected_page_numbers = list(range(1, self.page_count + 1))
        actual_page_numbers = [
            page.page_number for page in self.pages
        ]

        if actual_page_numbers != expected_page_numbers:
            raise ValueError(
                "Page numbers must be sequential, starting at 1"
            )

        actual_extracted_count = sum(
            page.has_text for page in self.pages
        )

        if self.extracted_page_count != actual_extracted_count:
            raise ValueError(
                "extracted_page_count must match pages containing text"
            )

        if actual_extracted_count == 0:
            expected_status = "no_extractable_text"
        elif actual_extracted_count < self.page_count:
            expected_status = "partially_extracted"
        else:
            expected_status = "extracted"

        if self.extraction_status != expected_status:
            raise ValueError(
                f"extraction_status must be '{expected_status}'"
            )

        return self
