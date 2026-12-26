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



def test_extract_pdf_detects_embedded_image(tmp_path):
    pdf_path = tmp_path / "scanned.pdf"
    image_path = tmp_path / "page.png"

    pixmap = pymupdf.Pixmap(
        pymupdf.csRGB,
        pymupdf.IRect(0, 0, 20, 20),
        0,
    )
    pixmap.clear_with(255)
    pixmap.save(image_path)

    document = pymupdf.open()
    page = document.new_page()

    page.insert_image(
        pymupdf.Rect(50, 50, 250, 250),
        filename=str(image_path),
    )

    document.save(pdf_path)
    document.close()

    result = extract_pdf(pdf_path)

    assert result.pages[0].image_count >= 1
    assert result.pages[0].scan_suspected is True
    assert result.suspected_scanned_pages == [1]


def test_extract_pdf_rejects_password_protected_pdf(tmp_path):
    pdf_path = tmp_path / "protected.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Confidential research paper")

    document.save(
        pdf_path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    document.close()

    with pytest.raises(ValueError, match="Password-protected"):
        extract_pdf(pdf_path)


def test_extract_pdf_rejects_file_exceeding_size_limit(tmp_path):
    pdf_path = tmp_path / "large.pdf"
    pdf_path.write_bytes(b"x" * 100)

    with pytest.raises(ValueError, match="maximum allowed size"):
        extract_pdf(pdf_path, max_file_size_bytes=50)


def test_extract_pdf_accepts_file_within_size_limit(tmp_path):
    pdf_path = tmp_path / "small.pdf"
    create_pdf(pdf_path, ["Small research paper"])

    result = extract_pdf(
        pdf_path,
        max_file_size_bytes=pdf_path.stat().st_size,
    )

    assert result.extraction_status == "extracted"


def test_extract_pdf_rejects_non_positive_size_limit(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    create_pdf(pdf_path, ["Research paper"])

    with pytest.raises(ValueError, match="greater than zero"):
        extract_pdf(pdf_path, max_file_size_bytes=0)


@pytest.mark.parametrize("invalid_limit", [50.5, "100", True])
def test_extract_pdf_rejects_invalid_size_limit_type(
    tmp_path, invalid_limit
):
    pdf_path = tmp_path / "paper.pdf"
    create_pdf(pdf_path, ["Research paper"])

    with pytest.raises(TypeError, match="must be an integer"):
        extract_pdf(pdf_path, max_file_size_bytes=invalid_limit)


def test_extract_pdf_rejects_excessive_page_count(tmp_path):
    pdf_path = tmp_path / "many_pages.pdf"
    create_pdf(pdf_path, ["Page one", "Page two", "Page three"])

    with pytest.raises(ValueError, match="maximum allowed page count"):
        extract_pdf(pdf_path, max_pages=2)


def test_extract_pdf_accepts_page_count_within_limit(tmp_path):
    pdf_path = tmp_path / "two_pages.pdf"
    create_pdf(pdf_path, ["Page one", "Page two"])

    result = extract_pdf(pdf_path, max_pages=2)

    assert result.page_count == 2


def test_extract_pdf_rejects_non_positive_page_limit(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    create_pdf(pdf_path, ["Research paper"])

    with pytest.raises(ValueError, match="greater than zero"):
        extract_pdf(pdf_path, max_pages=0)


@pytest.mark.parametrize("invalid_limit", [2.5, "10", True])
def test_extract_pdf_rejects_invalid_page_limit_type(
    tmp_path, invalid_limit
):
    pdf_path = tmp_path / "paper.pdf"
    create_pdf(pdf_path, ["Research paper"])

    with pytest.raises(TypeError, match="must be an integer"):
        extract_pdf(pdf_path, max_pages=invalid_limit)


def test_extract_pdf_preserves_metadata(tmp_path):
    pdf_path = tmp_path / "metadata.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Research paper content")

    document.set_metadata({
        "title": "ResearchPilot Test Paper",
        "author": "ResearchPilot Author",
        "subject": "Scientific Research",
        "creator": "ResearchPilot Test Suite",
    })

    document.save(pdf_path)
    document.close()

    result = extract_pdf(pdf_path)

    assert result.metadata.title == "ResearchPilot Test Paper"
    assert result.metadata.author == "ResearchPilot Author"
    assert result.metadata.subject == "Scientific Research"
    assert result.metadata.creator == "ResearchPilot Test Suite"


def test_extract_pdf_preserves_structured_text_blocks(tmp_path):
    pdf_path = tmp_path / "structured.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Introduction to ResearchPilot")
    page.insert_text((72, 120), "Structured PDF extraction")
    document.save(pdf_path)
    document.close()

    result = extract_pdf(pdf_path)
    extracted_page = result.pages[0]

    assert len(extracted_page.text_blocks) == 2

    first_block, second_block = extracted_page.text_blocks

    assert first_block.block_index == 0
    assert second_block.block_index == 1
    assert "Introduction to ResearchPilot" in first_block.text
    assert "Structured PDF extraction" in second_block.text

    for block in extracted_page.text_blocks:
        x0, y0, x1, y1 = block.bbox
        assert x1 >= x0
        assert y1 >= y0

    assert "Introduction to ResearchPilot" in extracted_page.text


def test_extract_pdf_empty_page_has_no_text_blocks(tmp_path):
    pdf_path = tmp_path / "empty_page.pdf"
    create_pdf(pdf_path, [""])

    result = extract_pdf(pdf_path)

    assert result.pages[0].text_blocks == []
    assert result.pages[0].has_text is False


def test_extract_pdf_preserves_transformer_table():
    from pathlib import Path

    pdf_path = (
        Path(__file__).resolve().parents[1]
        / "data/sample_papers/attention_is_all_you_need.pdf"
    )

    result = extract_pdf(pdf_path)
    tables = result.pages[8].tables

    assert len(tables) == 1

    table = tables[0]
    assert table.page_number == 9
    assert table.row_count == 20
    assert table.column_count == 13
    assert len(table.rows) == 20
    assert len(table.column_anchors) == 13
    assert (10, "(C)") in table.section_labels
    assert (18, "(E)") in table.section_labels


def test_extract_pdf_preserves_longformer_table():
    from pathlib import Path

    pdf_path = (
        Path(__file__).resolve().parents[1]
        / "data/sample_papers/longformer.pdf"
    )

    result = extract_pdf(pdf_path)
    tables = result.pages[9].tables

    assert len(tables) == 1

    table = tables[0]
    assert table.page_number == 10
    assert table.row_count == 7
    assert table.column_count == 4
    assert len(table.rows) == 7
    assert len(table.column_anchors) == 4

    first_row = table.rows[0]
    assert [cell.column_index for cell in first_row.cells] == [0, 1, 2, 3]
    assert first_row.cells[0].text == "Discourse-aware ( 2018 )"
    assert first_row.cells[1].text == "35.80"
    assert first_row.cells[3].text == "31.80"
