import pytest

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
    PDFTextSpan,
    PDFTableCell,
    PDFTableRow,
    PDFTableStructure,
)
from researchpilot.retrieval.chunking import DocumentChunker, TextChunk


def create_page(page_number, text):
    return PageContent(
        page_number=page_number,
        text=text,
        character_count=len(text),
        has_text=bool(text.strip()),
        image_count=0,
    )


def create_document(page_texts):
    pages = [
        create_page(index, text)
        for index, text in enumerate(page_texts, start=1)
    ]

    extracted_count = sum(bool(text.strip()) for text in page_texts)

    if extracted_count == len(pages):
        status = "extracted"
    elif extracted_count:
        status = "partially_extracted"
    else:
        status = "no_extractable_text"

    return IngestedDocument(
        file_name="research-paper.pdf",
        source_path="/papers/research-paper.pdf",
        page_count=len(pages),
        extracted_page_count=extracted_count,
        extraction_status=status,
        metadata=DocumentMetadata(),
        pages=pages,
    )


def test_short_page_returns_one_chunk():
    document = create_document(["A short research passage."])
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].text == "A short research passage."
    assert chunks[0].page_number == 1


def test_long_page_is_split_into_chunks():
    document = create_document(["abcdefghijklmnopqrstuvwxyz"])
    chunker = DocumentChunker(chunk_size=10, chunk_overlap=2)

    chunks = chunker.chunk_document(document)

    assert [chunk.text for chunk in chunks] == [
        "abcdefghij",
        "ijklmnopqr",
        "qrstuvwxyz",
    ]


def test_overlap_is_preserved():
    document = create_document(["abcdefghijklmnopqrstuvwxyz"])
    chunker = DocumentChunker(chunk_size=10, chunk_overlap=2)

    chunks = chunker.chunk_document(document)

    assert chunks[0].text[-2:] == chunks[1].text[:2]


def test_page_numbers_are_preserved():
    document = create_document(["Evidence from page one.", "Evidence from page two."])
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)

    chunks = chunker.chunk_document(document)

    assert [chunk.page_number for chunk in chunks] == [1, 2]


def test_empty_pages_are_skipped():
    document = create_document(["   ", "Useful evidence.", "\n"])
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].page_number == 2


def test_chunk_indexes_restart_for_each_page():
    document = create_document(["First page.", "Second page."])
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)

    chunks = chunker.chunk_document(document)

    assert [chunk.chunk_index for chunk in chunks] == [0, 0]


def test_character_offsets_reproduce_original_text():
    original_text = "abcdefghijklmnopqrstuvwxyz"
    document = create_document([original_text])
    chunker = DocumentChunker(chunk_size=10, chunk_overlap=2)

    chunks = chunker.chunk_document(document)

    for chunk in chunks:
        assert original_text[chunk.start_char:chunk.end_char] == chunk.text


def test_chunk_ids_are_generated():
    document = create_document(["Research evidence."])
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)

    chunks = chunker.chunk_document(document)

    assert chunks[0].chunk_id == "research-paper.pdf:page-1:chunk-0"


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True])
def test_invalid_chunk_size_is_rejected(chunk_size):
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=chunk_size)


@pytest.mark.parametrize("overlap", [-1, 1.5, True])
def test_invalid_overlap_is_rejected(overlap):
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=overlap)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=100)


def test_overlap_does_not_start_in_middle_of_word():
    original_text = (
        "Transformer models use attention mechanisms to process "
        "sequences efficiently. "
    ) * 8

    document = create_document([original_text])
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=30)

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 1

    for chunk in chunks[1:]:
        assert (
            chunk.start_char == 0
            or original_text[chunk.start_char - 1].isspace()
        )

    for previous, current in zip(chunks, chunks[1:]):
        assert current.start_char < previous.end_char
        assert (
            original_text[current.start_char:previous.end_char]
            == original_text[
                current.start_char:previous.end_char
            ]
        )


def test_numbered_headings_are_attached_to_chunks():
    text = """5 Training
Training uses a large dataset and several batches.
5.1 Training Data and Batching
The model uses parallel training batches.
"""

    document = create_document([text])
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 2
    assert chunks[0].section_title == "5 Training"
    assert chunks[1].section_title == "5.1 Training Data and Batching"

def test_standalone_heading_is_detected():
    text = (
        "Abstract\n"
        "This paper presents a research method.\n"
    )

    document = create_document([text])
    chunks = DocumentChunker(chunk_size=500).chunk_document(document)

    assert chunks[0].section_title == "Abstract"


def test_section_title_is_carried_across_pages():
    document = create_document([
        "1 Introduction\nThis is the first page.",
        "This paragraph continues on the second page.",
    ])

    chunks = DocumentChunker(chunk_size=500).chunk_document(document)

    assert len(chunks) == 2
    assert chunks[0].section_title == "1 Introduction"
    assert chunks[1].section_title == "1 Introduction"


def test_document_without_headings_has_no_section_title():
    document = create_document([
        "This is an ordinary research paragraph without a heading."
    ])

    chunks = DocumentChunker(chunk_size=500).chunk_document(document)

    assert chunks[0].section_title is None


def test_heading_changes_section_metadata():
    text = (
        "1 Introduction\n"
        "Introduction content.\n"
        "2 Background\n"
        "Background content.\n"
    )

    document = create_document([text])
    chunks = DocumentChunker(chunk_size=35, chunk_overlap=5).chunk_document(
        document
    )

    assert any(
        chunk.section_title == "1 Introduction"
        for chunk in chunks
    )
    assert any(
        chunk.section_title == "2 Background"
        for chunk in chunks
    )


def create_span(
    text, *, block_index=0, line_index=0,
    bold=True, font_size=12.0
):
    return PDFTextSpan(
        text=text,
        font="Test-Bold" if bold else "Test-Regular",
        font_size=font_size,
        font_flags=16 if bold else 0,
        bbox=(0.0, 0.0, 100.0, 12.0),
        block_index=block_index,
        line_index=line_index,
    )


def create_document_with_spans(text, spans):
    page = PageContent(
        page_number=1,
        text=text,
        character_count=len(text),
        has_text=bool(text.strip()),
        text_spans=spans,
    )
    return IngestedDocument(
        file_name="typography-paper.pdf",
        source_path="/papers/typography-paper.pdf",
        page_count=1,
        extracted_page_count=1,
        extraction_status="extracted",
        metadata=DocumentMetadata(),
        pages=[page],
    )


def test_typography_detects_split_numbered_heading_at_exact_offset():
    text = "1\nIntroduction\nPaper content follows here."
    spans = [
        create_span("1", block_index=0, line_index=0),
        create_span("Introduction", block_index=0, line_index=1),
        create_span("Paper content follows here.", block_index=1,
                    bold=False, font_size=10.0),
    ]
    assert DocumentChunker._find_section_headings(text, spans) == [
        (0, "1 Introduction")
    ]


def test_typography_attaches_heading_to_chunk():
    text = "1\nIntroduction\nPaper content follows here."
    spans = [
        create_span("1", block_index=0, line_index=0),
        create_span("Introduction", block_index=0, line_index=1),
        create_span("Paper content follows here.", block_index=1,
                    bold=False, font_size=10.0),
    ]
    chunks = DocumentChunker(chunk_size=200).chunk_document(
        create_document_with_spans(text, spans)
    )
    assert len(chunks) == 1
    assert chunks[0].section_title == "1 Introduction"
    assert text[chunks[0].start_char:chunks[0].end_char] == chunks[0].text


def test_typography_detects_inline_numbered_heading():
    text = "3.1 Attention Pattern\nDetails about attention."
    spans = [
        create_span("3.1 Attention Pattern", block_index=0),
        create_span("Details about attention.", block_index=1,
                    bold=False, font_size=10.0),
    ]
    assert DocumentChunker._find_section_headings(text, spans) == [
        (0, "3.1 Attention Pattern")
    ]


def test_typography_normalizes_unicode_ligatures():
    text = "1 Affinity\nThe model uses attention."
    spans = [
        create_span("1 Aﬃnity", block_index=0),
        create_span("The model uses attention.", block_index=1,
                    bold=False, font_size=10.0),
    ]
    headings = DocumentChunker._find_section_headings(text, spans)
    assert headings == [(0, "1 Aﬃnity")]
    assert text[headings[0][0]:].startswith("1 Affinity")


def test_typography_ignores_bold_inline_labels_and_unapproved_subheadings():
    text = (
        "Encoder:\nThe encoder processes tokens.\n"
        "Sliding Window\nThe model uses a sliding window."
    )
    spans = [
        create_span("Encoder:", block_index=0),
        create_span("The encoder processes tokens.", block_index=1,
                    bold=False, font_size=10.0),
        create_span("Sliding Window", block_index=2),
        create_span("The model uses a sliding window.", block_index=3,
                    bold=False, font_size=10.0),
    ]
    assert DocumentChunker._find_section_headings(text, spans) == []


def test_typography_uses_forward_cursor_for_repeated_heading_text():
    text = (
        "1 Results\nFirst results are reported.\n"
        "2 Results\nSecond results are reported."
    )
    spans = [
        create_span("1", block_index=0, line_index=0),
        create_span("Results", block_index=0, line_index=1),
        create_span("First results are reported.", block_index=1,
                    bold=False, font_size=10.0),
        create_span("2", block_index=2, line_index=0),
        create_span("Results", block_index=2, line_index=1),
        create_span("Second results are reported.", block_index=3,
                    bold=False, font_size=10.0),
    ]
    headings = DocumentChunker._find_section_headings(text, spans)
    assert headings == [
        (0, "1 Results"),
        (text.index("2 Results"), "2 Results"),
    ]


def test_typography_skips_unmatched_heading():
    text = "Ordinary paragraph without the extracted heading."
    spans = [
        create_span("1 Missing Heading", block_index=0),
        create_span(text, block_index=1, bold=False, font_size=10.0),
    ]
    assert DocumentChunker._find_section_headings(text, spans) == []


def test_typography_detects_prominent_standalone_abstract():
    text = "Abstract\nA short summary of the paper."
    spans = [
        create_span("Abstract", block_index=0, font_size=12.0),
        create_span("A short summary of the paper.", block_index=1,
                    bold=False, font_size=10.0),
    ]
    assert DocumentChunker._find_section_headings(text, spans) == [
        (0, "Abstract")
    ]


def test_typography_preserves_offsets_after_unicode_normalization():
    text = "Preface ﬁrst.\n1 Introduction\nEvidence begins."
    spans = [
        create_span("Preface ﬁrst.", block_index=0),
        create_span("1", block_index=1, line_index=0),
        create_span("Introduction", block_index=1, line_index=1),
        create_span("Evidence begins.", block_index=2,
                    bold=False, font_size=10.0),
    ]
    headings = DocumentChunker._find_section_headings(text, spans)
    assert headings == [(14, "1 Introduction")]
    assert text[headings[0][0]:].startswith("1 Introduction")


def test_typography_rejects_numbered_mathematical_expression():
    text = "3.3 · 1018\\nExperimental results follow."
    spans = [
        create_span("3.3 · 1018", block_index=0),
        create_span(
            "Experimental results follow.",
            block_index=1,
            bold=False,
            font_size=10.0,
        ),
    ]
    assert DocumentChunker._find_section_headings(text, spans) == []

def test_typography_detects_same_size_bold_references_heading():
    text = "Experimental setup\nReferences\nJoshua Ainslie et al. 2020."
    spans = [
        create_span(
            "Experimental setup",
            block_index=0,
            bold=False,
            font_size=10.0,
        ),
        create_span(
            "References",
            block_index=1,
            bold=True,
            font_size=10.0,
        ),
        create_span(
            "Joshua Ainslie et al. 2020.",
            block_index=2,
            bold=False,
            font_size=10.0,
        ),
    ]

    assert DocumentChunker._find_section_headings(text, spans) == [
        (text.index("References"), "References")
    ]


def test_typography_splits_experimental_content_from_references():
    text = (
        "Experimental setup uses V100 GPUs.\n"
        "References\n"
        "Joshua Ainslie et al. 2020."
    )
    spans = [
        create_span(
            "Experimental setup uses V100 GPUs.",
            block_index=0,
            bold=False,
            font_size=10.0,
        ),
        create_span(
            "References",
            block_index=1,
            bold=True,
            font_size=10.0,
        ),
        create_span(
            "Joshua Ainslie et al. 2020.",
            block_index=2,
            bold=False,
            font_size=10.0,
        ),
    ]

    chunks = DocumentChunker(chunk_size=200).chunk_document(
        create_document_with_spans(text, spans)
    )

    assert len(chunks) == 2
    assert chunks[0].text == "Experimental setup uses V100 GPUs."
    assert chunks[0].section_title is None
    assert chunks[1].text.startswith("References")
    assert chunks[1].section_title == "References"



def test_typography_detects_lettered_appendix_heading():
    text = (
        "A\n"
        "Implementation Details\n"
        "The implementation uses sliding window attention."
    )
    letter = create_span("A", block_index=0, line_index=0)
    title = create_span(
        "Implementation Details",
        block_index=0,
        line_index=1,
    )
    body = create_span(
        "The implementation uses sliding window attention.",
        block_index=1,
        bold=False,
        font_size=10.0,
    )

    letter = letter.model_copy(
        update={"bbox": (72.0, 64.6, 80.6, 76.5)}
    )
    title = title.model_copy(
        update={"bbox": (92.6, 64.6, 212.5, 76.5)}
    )

    headings = DocumentChunker._find_section_headings(
        text,
        [letter, title, body],
    )

    assert headings == [(0, "A Implementation Details")]


def test_typography_does_not_combine_letter_and_title_from_different_blocks():
    text = "A\\nImplementation Details\\nOrdinary content."

    spans = [
        create_span("A", block_index=0, line_index=0),
        create_span("Implementation Details", block_index=1, line_index=0),
        create_span(
            "Ordinary content.",
            block_index=2,
            bold=False,
            font_size=10.0,
        ),
    ]

    headings = DocumentChunker._find_section_headings(text, spans)

    assert headings == []


def make_text_chunk(**overrides):
    values = {
        "chunk_id": "research-paper:page-1:chunk-0",
        "document_name": "research-paper.pdf",
        "page_number": 1,
        "chunk_index": 0,
        "text": "Method | Accuracy",
        "start_char": 0,
        "end_char": len("Method | Accuracy"),
    }
    values.update(overrides)
    return TextChunk(**values)


def test_text_chunk_defaults_to_text_content_type():
    chunk = make_text_chunk()

    assert chunk.content_type == "text"
    assert chunk.table_id is None
    assert chunk.table_row_start is None
    assert chunk.table_row_end is None
    assert chunk.table_column_count is None


def test_table_chunk_preserves_table_metadata():
    chunk = make_text_chunk(
        content_type="table",
        table_id="research-paper:page-1:table-0",
        table_row_start=0,
        table_row_end=3,
        table_column_count=2,
    )

    assert chunk.content_type == "table"
    assert chunk.table_id == "research-paper:page-1:table-0"
    assert chunk.table_row_start == 0
    assert chunk.table_row_end == 3
    assert chunk.table_column_count == 2


def test_table_chunk_rejects_incomplete_metadata():
    with pytest.raises(ValueError, match="complete table metadata"):
        make_text_chunk(
            content_type="table",
            table_id="research-paper:page-1:table-0",
            table_row_start=0,
            table_row_end=3,
        )


def test_table_chunk_rejects_invalid_row_range():
    with pytest.raises(ValueError, match="table_row_end must exceed"):
        make_text_chunk(
            content_type="table",
            table_id="research-paper:page-1:table-0",
            table_row_start=3,
            table_row_end=3,
            table_column_count=2,
        )


def test_text_chunk_rejects_table_metadata():
    with pytest.raises(ValueError, match="Text chunks cannot contain"):
        make_text_chunk(
            table_id="research-paper:page-1:table-0",
        )


def create_test_table():
    return PDFTableStructure(
        page_number=1,
        bbox=(0, 0, 100, 100),
        row_count=3,
        column_count=3,
        block_indices=[0],
        confidence=0.95,
        reasons=["Aligned table rows"],
        rows=[
            PDFTableRow(
                cells=[
                    PDFTableCell(text="Method", bbox=(0, 0, 20, 10), column_index=0),
                    PDFTableCell(text="Dataset", bbox=(30, 0, 50, 10), column_index=1),
                    PDFTableCell(text="Accuracy", bbox=(60, 0, 100, 10), column_index=2),
                ],
                center_y=5,
            ),
            PDFTableRow(
                cells=[
                    PDFTableCell(text="Method A", bbox=(0, 20, 20, 30), column_index=0),
                    PDFTableCell(text="Dataset X", bbox=(30, 20, 50, 30), column_index=1),
                    PDFTableCell(text="91.2", bbox=(60, 20, 100, 30), column_index=2),
                ],
                center_y=25,
            ),
            PDFTableRow(
                cells=[
                    PDFTableCell(text="Method B", bbox=(0, 40, 20, 50), column_index=0),
                    PDFTableCell(text="88.4", bbox=(60, 40, 100, 50), column_index=2),
                ],
                center_y=45,
            ),
        ],
        column_anchors=[10, 40, 80],
        section_labels=[(1, "A")],
    )


def create_document_with_table(text=""):
    document = create_document([text])
    page = document.pages[0].model_copy(
        update={"tables": [create_test_table()]}
    )
    return document.model_copy(update={"pages": [page]})


def test_table_chunking_preserves_columns_and_rows():
    document = create_document_with_table()
    chunks = DocumentChunker(chunk_size=500).chunk_document(document)

    assert len(chunks) == 1
    chunk = chunks[0]

    assert chunk.content_type == "table"
    assert chunk.table_row_start == 0
    assert chunk.table_row_end == 3
    assert chunk.table_column_count == 3
    assert "Method B |  | 88.4" in chunk.text
    assert "[A] Method A | Dataset X | 91.2" in chunk.text


def test_table_chunking_groups_rows_without_splitting_them():
    document = create_document_with_table()
    chunker = DocumentChunker(chunk_size=45, chunk_overlap=0)

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 1
    assert chunks[0].table_row_start == 0
    assert chunks[-1].table_row_end == 3

    for chunk in chunks:
        assert chunk.content_type == "table"
        assert chunk.table_row_end > chunk.table_row_start


def test_table_only_page_produces_chunks():
    document = create_document_with_table("")

    chunks = DocumentChunker().chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].content_type == "table"
    assert chunks[0].page_number == 1


def test_table_chunk_ids_are_unique_and_have_table_metadata():
    document = create_document_with_table("A short paragraph.")
    chunks = DocumentChunker().chunk_document(document)

    assert len(chunks) == 2
    assert chunks[0].content_type == "text"
    assert chunks[1].content_type == "table"
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert chunks[1].table_id.endswith(":table-0")

def test_table_chunking_repeats_detected_headers():
    document = create_document_with_table()

    header = PDFTableRow(
        cells=[
            PDFTableCell(
                text="Approach", bbox=(0, 0, 20, 10), column_index=0
            ),
            PDFTableCell(
                text="Corpus", bbox=(30, 0, 50, 10), column_index=1
            ),
            PDFTableCell(
                text="F1", bbox=(60, 0, 100, 10), column_index=2
            ),
        ],
        center_y=0,
    )

    table = document.pages[0].tables[0].model_copy(
        update={"header_rows": [header]}
    )
    page = document.pages[0].model_copy(update={"tables": [table]})
    document = document.model_copy(update={"pages": [page]})

    chunks = DocumentChunker(
        chunk_size=45,
        chunk_overlap=0,
    ).chunk_document(document)

    assert len(chunks) > 1

    header_text = "Approach | Corpus | F1"

    for chunk in chunks:
        assert chunk.text.startswith(header_text + "\\n")
        assert chunk.content_type == "table"

    # Header rows must not affect original data-row indexing.
    assert chunks[0].table_row_start == 0
    assert chunks[-1].table_row_end == 3

    for previous, current in zip(chunks, chunks[1:]):
        assert previous.table_row_end == current.table_row_start
