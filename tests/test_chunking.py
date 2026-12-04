import pytest

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
)
from researchpilot.retrieval.chunking import DocumentChunker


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
