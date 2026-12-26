import pytest
from pydantic import ValidationError

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
    PDFTableCell,
    PDFTableRow,
    PDFTableStructure,
)


def make_page(number, text):
    return PageContent(
        page_number=number,
        text=text,
        character_count=len(text),
        has_text=bool(text.strip()),
    )


def make_document(pages):
    extracted_count = sum(page.has_text for page in pages)

    if extracted_count == 0:
        status = "no_extractable_text"
    elif extracted_count < len(pages):
        status = "partially_extracted"
    else:
        status = "extracted"

    return IngestedDocument(
        file_name="research.pdf",
        source_path="/tmp/research.pdf",
        page_count=len(pages),
        extracted_page_count=extracted_count,
        extraction_status=status,
        metadata=DocumentMetadata(),
        pages=pages,
    )


def test_page_content_accepts_valid_data():
    page = make_page(1, "Introduction")

    assert page.character_count == 12
    assert page.has_text is True


def test_page_content_rejects_wrong_character_count():
    with pytest.raises(ValidationError):
        PageContent(
            page_number=1,
            text="Introduction",
            character_count=5,
            has_text=True,
        )


def test_page_content_rejects_incorrect_has_text():
    with pytest.raises(ValidationError):
        PageContent(
            page_number=1,
            text="Introduction",
            character_count=12,
            has_text=False,
        )


def test_document_accepts_valid_pages():
    document = make_document([
        make_page(1, "Introduction"),
        make_page(2, ""),
    ])

    assert document.page_count == 2
    assert document.extracted_page_count == 1
    assert document.extraction_status == "partially_extracted"


def test_document_rejects_wrong_page_count():
    with pytest.raises(ValidationError, match="page_count"):
        IngestedDocument(
            file_name="research.pdf",
            source_path="/tmp/research.pdf",
            page_count=3,
            extracted_page_count=1,
            extraction_status="extracted",
            metadata=DocumentMetadata(),
            pages=[make_page(1, "Introduction")],
        )


def test_document_rejects_non_sequential_page_numbers():
    with pytest.raises(ValidationError, match="sequential"):
        make_document([
            make_page(1, "Introduction"),
            make_page(3, "Conclusion"),
        ])


def test_document_rejects_wrong_extracted_page_count():
    with pytest.raises(ValidationError, match="extracted_page_count"):
        IngestedDocument(
            file_name="research.pdf",
            source_path="/tmp/research.pdf",
            page_count=1,
            extracted_page_count=0,
            extraction_status="extracted",
            metadata=DocumentMetadata(),
            pages=[make_page(1, "Introduction")],
        )


def test_document_rejects_wrong_extraction_status():
    with pytest.raises(ValidationError, match="extraction_status"):
        IngestedDocument(
            file_name="research.pdf",
            source_path="/tmp/research.pdf",
            page_count=1,
            extracted_page_count=1,
            extraction_status="partially_extracted",
            metadata=DocumentMetadata(),
            pages=[make_page(1, "Introduction")],
        )


def test_page_with_image_and_little_text_is_flagged():
    page = PageContent(
        page_number=1,
        text="",
        character_count=0,
        has_text=False,
        image_count=1,
    )

    assert page.scan_suspected is True


def test_blank_page_without_image_is_not_flagged_as_scanned():
    page = make_page(1, "")

    assert page.scan_suspected is False


def test_document_reports_suspected_scanned_page_numbers():
    document = make_document([
        PageContent(
            page_number=1,
            text="Introduction",
            character_count=12,
            has_text=True,
            image_count=0,
        ),
        PageContent(
            page_number=2,
            text="",
            character_count=0,
            has_text=False,
            image_count=1,
        ),
    ])

    assert document.suspected_scanned_pages == [2]


def test_quality_report_summarizes_document():
    document = make_document([
        PageContent(
            page_number=1,
            text="Introduction",
            character_count=12,
            has_text=True,
            image_count=0,
        ),
        PageContent(
            page_number=2,
            text="",
            character_count=0,
            has_text=False,
            image_count=1,
        ),
    ])

    report = document.quality_report

    assert report.total_pages == 2
    assert report.pages_with_text == 1
    assert report.pages_without_text == [2]
    assert report.pages_with_images == [2]
    assert report.suspected_scanned_pages == [2]
    assert report.text_coverage_ratio == 0.5
    assert len(report.warnings) == 2


def test_quality_report_handles_zero_page_document():
    document = make_document([])

    report = document.quality_report

    assert report.total_pages == 0
    assert report.text_coverage_ratio == 0.0
    assert report.warnings == ["The PDF contains no pages."]


def test_quality_report_detects_no_extractable_text():
    document = make_document([
        make_page(1, ""),
        make_page(2, ""),
    ])

    report = document.quality_report

    assert report.pages_with_text == 0
    assert report.text_coverage_ratio == 0.0
    assert any("OCR may be needed" in warning for warning in report.warnings)

def make_table():
    return PDFTableStructure(
        page_number=1,
        bbox=(0, 0, 100, 100),
        row_count=1,
        column_count=2,
        block_indices=[0],
        confidence=0.95,
        reasons=["Aligned text rows"],
        rows=[
            PDFTableRow(
                cells=[
                    PDFTableCell(
                        text="Method",
                        bbox=(0, 10, 40, 20),
                        column_index=0,
                    ),
                    PDFTableCell(
                        text="Accuracy",
                        bbox=(50, 10, 100, 20),
                        column_index=1,
                    ),
                ],
                center_y=15,
            )
        ],
        column_anchors=[20, 75],
        section_labels=[(0, "A")],
    )


def test_pdf_table_structure_accepts_valid_data():
    table = make_table()

    assert table.page_number == 1
    assert table.row_count == 1
    assert table.column_count == 2
    assert table.rows[0].cells[0].text == "Method"


def test_pdf_table_cell_rejects_invalid_bbox():
    with pytest.raises(ValidationError):
        PDFTableCell(
            text="Method",
            bbox=(10, 10, 5, 20),
            column_index=0,
        )


def test_pdf_table_cell_rejects_whitespace_text():
    with pytest.raises(ValidationError):
        PDFTableCell(
            text="   ",
            bbox=(0, 0, 10, 10),
            column_index=0,
        )


def test_pdf_table_structure_rejects_out_of_range_column_index():
    with pytest.raises(ValidationError, match="column index"):
        table = make_table()
        table.rows[0].cells[0].column_index = 2
        PDFTableStructure.model_validate(table.model_dump())


def test_pdf_table_structure_rejects_wrong_row_count():
    with pytest.raises(ValidationError, match="row_count"):
        table = make_table()
        table.row_count = 2
        PDFTableStructure.model_validate(table.model_dump())


def test_pdf_table_structure_rejects_wrong_column_count():
    with pytest.raises(ValidationError, match="column_count"):
        table = make_table()
        table.column_count = 3
        PDFTableStructure.model_validate(table.model_dump())


def test_pdf_table_structure_rejects_invalid_section_label_row():
    with pytest.raises(ValidationError, match="Section label row index"):
        table = make_table()
        table.section_labels = [(5, "Invalid")]
        PDFTableStructure.model_validate(table.model_dump())
