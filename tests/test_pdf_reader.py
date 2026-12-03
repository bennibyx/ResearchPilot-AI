import pymupdf
import pytest

from researchpilot.ingestion.pdf_reader import extract_pdf


def create_pdf(path, page_texts):
    document = pymupdf.open()

    for text in page_texts:
        page = document.new_page()

        if text:
            page.insert_text((72, 72), text)

    document.save(path)
    document.close()


def test_extract_pdf_preserves_page_numbers(tmp_path):
    pdf_path = tmp_path / "research.pdf"

    create_pdf(
        pdf_path,
        ["Introduction to AI", "Machine Learning Methods"],
    )

    result = extract_pdf(pdf_path)

    assert result.page_count == 2
    assert result.extracted_page_count == 2
    assert result.extraction_status == "extracted"

    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2

    assert "Introduction to AI" in result.pages[0].text


def test_extract_pdf_detects_empty_pages(tmp_path):
    pdf_path = tmp_path / "partial.pdf"

    create_pdf(pdf_path, ["Introduction", ""])

    result = extract_pdf(pdf_path)

    assert result.extraction_status == "partially_extracted"
    assert result.extracted_page_count == 1


def test_extract_pdf_detects_no_extractable_text(tmp_path):
    pdf_path = tmp_path / "empty.pdf"

    create_pdf(pdf_path, ["", ""])

    result = extract_pdf(pdf_path)

    assert result.extraction_status == "no_extractable_text"
    assert result.extracted_page_count == 0


def test_extract_pdf_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_pdf("missing.pdf")


def test_extract_pdf_rejects_non_pdf(tmp_path):
    text_file = tmp_path / "paper.txt"
    text_file.write_text("Not a PDF")

    with pytest.raises(ValueError, match="extension"):
        extract_pdf(text_file)


def test_extract_pdf_rejects_invalid_pdf(tmp_path):
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_text("This is not a valid PDF")

    with pytest.raises(ValueError, match="Unable to open PDF"):
        extract_pdf(invalid_pdf)

