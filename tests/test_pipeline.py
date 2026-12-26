import pytest

from researchpilot.ingestion.models import (
    IngestedDocument,
    PageContent,
    DocumentMetadata,
)
from researchpilot.retrieval.chunking import DocumentChunker
from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.pipeline import (
    DocumentProcessingPipeline,
    EmbeddedChunk,
)


class FakeEmbeddingModel:
    """Small deterministic model for pipeline tests."""

    def encode(
        self,
        sentences,
        *,
        batch_size,
        normalize_embeddings,
        convert_to_numpy,
        show_progress_bar,
    ):
        return [
            [float(len(sentence)), 1.0, 2.0]
            for sentence in sentences
        ]

    def get_sentence_embedding_dimension(self):
        return 3


def make_document(text: str) -> IngestedDocument:
    page = PageContent(
        page_number=1,
        text=text,
        character_count=len(text),
        has_text=bool(text.strip()),
        image_count=0,
    )

    extracted_count = int(page.has_text)

    if extracted_count == 0:
        status = "no_extractable_text"
    else:
        status = "extracted"

    return IngestedDocument(
        file_name="sample.pdf",
        source_path="/tmp/sample.pdf",
        page_count=1,
        extracted_page_count=extracted_count,
        extraction_status=status,
        metadata=DocumentMetadata(title="Sample Paper"),
        pages=[page],
    )


def make_pipeline() -> DocumentProcessingPipeline:
    embedding_service = EmbeddingService(
        model_name="fake-test-model",
        model=FakeEmbeddingModel(),
    )

    return DocumentProcessingPipeline(
        chunker=DocumentChunker(
            chunk_size=100,
            chunk_overlap=20,
        ),
        embedding_service=embedding_service,
    )


def test_pipeline_processes_document_into_embedded_chunks():
    document = make_document(
        "This is a sentence about machine learning. " * 12
    )

    result = make_pipeline().process_document(document)

    assert result.document.file_name == "sample.pdf"
    assert result.quality_report.total_pages == 1
    assert len(result.chunks) > 1
    assert result.embedding_model == "fake-test-model"

    for item in result.chunks:
        assert isinstance(item, EmbeddedChunk)
        assert item.chunk.page_number == 1
        assert len(item.embedding) == 3


def test_pipeline_preserves_original_chunk_text_and_offsets():
    text = "Research evidence should remain traceable. " * 8
    document = make_document(text)

    result = make_pipeline().process_document(document)

    for item in result.chunks:
        chunk = item.chunk
        assert text[chunk.start_char:chunk.end_char] == chunk.text


def test_pipeline_handles_document_without_extractable_text():
    document = make_document("")

    result = make_pipeline().process_document(document)

    assert result.chunks == []
    assert result.document.extraction_status == "no_extractable_text"
    assert result.quality_report.pages_without_text == [1]


def test_pipeline_process_pdf_uses_pdf_extractor(monkeypatch):
    import researchpilot.retrieval.pipeline as pipeline_module

    document = make_document("A small research paper.")

    def fake_extract_pdf(path):
        assert str(path) == "sample.pdf"
        return document

    monkeypatch.setattr(
        pipeline_module,
        "extract_pdf",
        fake_extract_pdf,
    )

    result = make_pipeline().process_pdf("sample.pdf")

    assert result.document.file_name == "sample.pdf"
    assert len(result.chunks) == 1


def test_embedded_chunk_rejects_non_finite_values():
    document = make_document("A short sentence.")
    chunk = DocumentChunker().chunk_document(document)[0]

    with pytest.raises(ValueError, match="finite"):
        EmbeddedChunk(
            chunk=chunk,
            embedding=[1.0, float("nan")],
        )


def test_result_rejects_chunks_from_pages_without_text():
    from researchpilot.retrieval.chunking import TextChunk
    from researchpilot.retrieval.pipeline import DocumentProcessingResult

    document = make_document("")

    invalid_chunk = TextChunk(
        chunk_id="sample.pdf:page-1:chunk-0",
        document_name="sample.pdf",
        page_number=1,
        chunk_index=0,
        text="Invalid source text",
        start_char=0,
        end_char=19,
    )

    with pytest.raises(
        ValueError,
        match="Text chunks must reference pages containing extracted text",
    ):
        DocumentProcessingResult(
            document=document,
            quality_report=document.quality_report,
            chunks=[
                EmbeddedChunk(
                    chunk=invalid_chunk,
                    embedding=[1.0, 2.0, 3.0],
                )
            ],
            embedding_model="fake-test-model",
        )


def test_result_rejects_empty_embedding_model_name():
    from researchpilot.retrieval.pipeline import DocumentProcessingResult

    document = make_document("A research sentence.")

    with pytest.raises(ValueError, match="Embedding model name cannot be empty"):
        DocumentProcessingResult(
            document=document,
            quality_report=document.quality_report,
            chunks=[],
            embedding_model="   ",
        )


def make_pipeline_test_table():
    from researchpilot.ingestion.models import (
        PDFTableCell,
        PDFTableRow,
        PDFTableStructure,
    )

    return PDFTableStructure(
        page_number=1,
        bbox=(0, 0, 100, 100),
        row_count=1,
        column_count=2,
        block_indices=[0],
        confidence=0.95,
        reasons=["Aligned table rows"],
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
    )


def test_result_accepts_table_chunk_on_table_only_page():
    from researchpilot.retrieval.chunking import TextChunk
    from researchpilot.retrieval.pipeline import DocumentProcessingResult

    document = make_document("")
    table = make_pipeline_test_table()
    page = document.pages[0].model_copy(update={"tables": [table]})
    document = document.model_copy(update={"pages": [page]})

    chunk = TextChunk(
        chunk_id="sample.pdf:page-1:chunk-0",
        document_name="sample.pdf",
        page_number=1,
        chunk_index=0,
        text="Method | Accuracy",
        start_char=0,
        end_char=len("Method | Accuracy"),
        content_type="table",
        table_id="sample.pdf:page-1:table-0",
        table_row_start=0,
        table_row_end=1,
        table_column_count=2,
    )

    result = DocumentProcessingResult(
        document=document,
        quality_report=document.quality_report,
        chunks=[EmbeddedChunk(chunk=chunk, embedding=[1.0, 2.0, 3.0])],
        embedding_model="fake-test-model",
    )

    assert len(result.chunks) == 1
    assert result.chunks[0].chunk.content_type == "table"


def test_result_rejects_table_chunk_with_unknown_table_id():
    from researchpilot.retrieval.chunking import TextChunk
    from researchpilot.retrieval.pipeline import DocumentProcessingResult

    document = make_document("")
    table = make_pipeline_test_table()
    page = document.pages[0].model_copy(update={"tables": [table]})
    document = document.model_copy(update={"pages": [page]})

    chunk = TextChunk(
        chunk_id="sample.pdf:page-1:chunk-0",
        document_name="sample.pdf",
        page_number=1,
        chunk_index=0,
        text="Method | Accuracy",
        start_char=0,
        end_char=len("Method | Accuracy"),
        content_type="table",
        table_id="sample.pdf:page-1:table-99",
        table_row_start=0,
        table_row_end=1,
        table_column_count=2,
    )

    with pytest.raises(
        ValueError,
        match="Table chunks must reference a table extracted from the same page",
    ):
        DocumentProcessingResult(
            document=document,
            quality_report=document.quality_report,
            chunks=[EmbeddedChunk(chunk=chunk, embedding=[1.0, 2.0, 3.0])],
            embedding_model="fake-test-model",
        )

def test_result_rejects_table_chunk_with_invalid_row_range():
    from researchpilot.retrieval.chunking import TextChunk
    from researchpilot.retrieval.pipeline import DocumentProcessingResult

    document = make_document("")
    table = make_pipeline_test_table()
    page = document.pages[0].model_copy(update={"tables": [table]})
    document = document.model_copy(update={"pages": [page]})

    chunk = TextChunk(
        chunk_id="sample.pdf:page-1:chunk-0",
        document_name="sample.pdf",
        page_number=1,
        chunk_index=0,
        text="Method | Accuracy",
        start_char=0,
        end_char=len("Method | Accuracy"),
        content_type="table",
        table_id="sample.pdf:page-1:table-0",
        table_row_start=0,
        table_row_end=2,
        table_column_count=2,
    )

    with pytest.raises(
        ValueError,
        match="Table chunk row range must be valid",
    ):
        DocumentProcessingResult(
            document=document,
            quality_report=document.quality_report,
            chunks=[EmbeddedChunk(chunk=chunk, embedding=[1.0, 2.0, 3.0])],
            embedding_model="fake-test-model",
        )


def test_result_rejects_table_chunk_with_mismatched_column_count():
    from researchpilot.retrieval.chunking import TextChunk
    from researchpilot.retrieval.pipeline import DocumentProcessingResult

    document = make_document("")
    table = make_pipeline_test_table()
    page = document.pages[0].model_copy(update={"tables": [table]})
    document = document.model_copy(update={"pages": [page]})

    chunk = TextChunk(
        chunk_id="sample.pdf:page-1:chunk-0",
        document_name="sample.pdf",
        page_number=1,
        chunk_index=0,
        text="Method | Accuracy",
        start_char=0,
        end_char=len("Method | Accuracy"),
        content_type="table",
        table_id="sample.pdf:page-1:table-0",
        table_row_start=0,
        table_row_end=1,
        table_column_count=3,
    )

    with pytest.raises(
        ValueError,
        match="Table chunk column count must match",
    ):
        DocumentProcessingResult(
            document=document,
            quality_report=document.quality_report,
            chunks=[EmbeddedChunk(chunk=chunk, embedding=[1.0, 2.0, 3.0])],
            embedding_model="fake-test-model",
        )
