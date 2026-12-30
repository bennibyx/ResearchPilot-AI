from decimal import Decimal
from pathlib import Path

import pytest

from researchpilot.evaluation.numerical.extractor import (
    extract_numerical_table_values,
    extract_numerical_values_from_result,
)
from researchpilot.evaluation.numerical.models import (
    NumericalComparisonClaim,
)
from researchpilot.evaluation.numerical.verifier import (
    verify_numerical_comparison,
)
from researchpilot.ingestion.pdf_reader import extract_pdf
from researchpilot.retrieval.chunking import DocumentChunker
from researchpilot.retrieval.pipeline import (
    DocumentProcessingResult,
    EmbeddedChunk,
)
from researchpilot.retrieval.vector_store import ChromaVectorStore

PDF_PATH = Path("data/sample_papers/longformer.pdf")


@pytest.fixture(scope="module")
def longformer_document():
    if not PDF_PATH.exists():
        pytest.skip("Longformer sample PDF is unavailable")
    return extract_pdf(str(PDF_PATH))


def extract(document, model="Longformer-large", page=9, table=0):
    return extract_numerical_table_values(
        document=document,
        document_id="test-canonical-document-id",
        page_number=page,
        table_index=table,
        target_model=model,
    )


def test_extracts_three_longformer_large_metrics(longformer_document):
    values = extract(longformer_document)

    assert len(values) == 3

    assert [item.metric for item in values] == [
        "Answer F1",
        "Supporting fact F1",
        "Joint F1",
    ]

    assert [item.value for item in values] == [
        Decimal("81.3"),
        Decimal("88.3"),
        Decimal("73.2"),
    ]


def test_preserves_exact_pdf_cell_provenance(longformer_document):
    values = extract(longformer_document)

    assert all(
        item.document_id == "test-canonical-document-id"
        for item in values
    )
    assert all(
        item.table_id.startswith("longformer.pdf:")
        for item in values
    )
    assert all(item.page_number == 9 for item in values)
    assert all(
        item.table_id == "longformer.pdf:page-9:table-0"
        for item in values
    )
    assert all(
        item.chunk_id == "longformer.pdf:page-9:chunk-7"
        for item in values
    )
    assert [item.row_index for item in values] == [5, 5, 5]
    assert [item.column_index for item in values] == [1, 2, 3]
    assert [item.source_text for item in values] == [
        "81.3",
        "88.3",
        "73.2",
    ]
    assert all(item.table_confidence >= 0.80 for item in values)
    assert all(item.cell_bbox[2] > item.cell_bbox[0] for item in values)
    assert all(
        item.cell_bbox[0] >= item.table_bbox[0] - 1.0
        and item.cell_bbox[1] >= item.table_bbox[1] - 1.0
        and item.cell_bbox[2] <= item.table_bbox[2] + 1.0
        and item.cell_bbox[3] <= item.table_bbox[3] + 1.0
        for item in values
    )


def test_extracts_verified_caption_context(longformer_document):
    values = extract(longformer_document)

    assert all(item.dataset == "HotpotQA" for item in values)
    assert all(
        item.evaluation_split == "test set (distractor setting)"
        for item in values
    )
    assert all(item.unit == "F1" for item in values)
    assert all("Table 9:" in item.caption_text for item in values)


def test_rejects_missing_page(longformer_document):
    with pytest.raises(ValueError, match="Page 99 was not found"):
        extract(longformer_document, page=99)


def test_rejects_invalid_table_index(longformer_document):
    with pytest.raises(ValueError, match="Table index 99 was not found"):
        extract(longformer_document, table=99)


def test_rejects_row_with_unassigned_extra_cell(longformer_document):
    with pytest.raises(
        ValueError,
        match="missing or unassigned cells",
    ):
        extract(longformer_document, model="ETC-large")


def test_rejects_blank_document_id(longformer_document):
    with pytest.raises(ValueError, match="cannot be blank"):
        extract_numerical_table_values(
            document=longformer_document,
            document_id=" ",
            page_number=9,
            table_index=0,
            target_model="Longformer-large",
        )


def test_rejects_missing_caption(longformer_document):
    page = next(
        item for item in longformer_document.pages
        if item.page_number == 9
    )

    altered_spans = [
        span for span in page.text_spans
        if not span.text.strip().startswith("Table 9:")
    ]

    altered_page = page.model_copy(
        update={"text_spans": altered_spans}
    )
    altered_pages = [
        altered_page if item.page_number == 9 else item
        for item in longformer_document.pages
    ]
    altered_document = longformer_document.model_copy(
        update={"pages": altered_pages}
    )

    with pytest.raises(ValueError, match="nearby table caption"):
        extract(altered_document)


def test_rejects_low_confidence_table(longformer_document):
    page = next(
        item for item in longformer_document.pages
        if item.page_number == 9
    )

    altered_table = page.tables[0].model_copy(
        update={"confidence": 0.50}
    )
    altered_page = page.model_copy(
        update={"tables": [altered_table, *page.tables[1:]]}
    )
    altered_pages = [
        altered_page if item.page_number == 9 else item
        for item in longformer_document.pages
    ]
    altered_document = longformer_document.model_copy(
        update={"pages": altered_pages}
    )

    with pytest.raises(ValueError, match="confidence is too low"):
        extract(altered_document)


def test_rejects_ambiguous_caption(longformer_document):
    page = next(
        item for item in longformer_document.pages
        if item.page_number == 9
    )

    caption_spans = [
        span for span in page.text_spans
        if span.text.strip().startswith("Table 9:")
    ]
    assert caption_spans, "Expected the real Table 9 caption in the PDF"

    altered_page = page.model_copy(
        update={"text_spans": [*page.text_spans, *caption_spans]}
    )
    altered_pages = [
        altered_page if item.page_number == 9 else item
        for item in longformer_document.pages
    ]
    altered_document = longformer_document.model_copy(
        update={"pages": altered_pages}
    )

    with pytest.raises(ValueError, match="nearby table caption"):
        extract(altered_document)

def test_rejects_duplicate_model_rows(longformer_document):
    page = next(
        item for item in longformer_document.pages
        if item.page_number == 9
    )

    table = page.tables[0]
    target_row = table.rows[5]

    altered_table = table.model_copy(
        update={"rows": [*table.rows, target_row]}
    )

    altered_page = page.model_copy(
        update={"tables": [altered_table, *page.tables[1:]]}
    )

    altered_pages = [
        altered_page if item.page_number == 9 else item
        for item in longformer_document.pages
    ]

    altered_document = longformer_document.model_copy(
        update={"pages": altered_pages}
    )

    with pytest.raises(
        ValueError,
        match="Expected one row for Longformer-large; found 2",
    ):
        extract(altered_document)

def test_extracts_and_verifies_joint_f1_comparison(longformer_document):
    evidence = []

    for model in (
        "Longformer-large",
        "HGN-large ( Fang et al. , 2020 )",
    ):
        values = extract(longformer_document, model=model)
        evidence.extend(
            item for item in values if item.metric == "Joint F1"
        )

    claim = NumericalComparisonClaim(
        subject_model="Longformer-large",
        relation="less_than",
        object_model="HGN-large ( Fang et al. , 2020 )",
        dataset="HotpotQA",
        metric="Joint F1",
        evaluation_split="test set (distractor setting)",
        unit="F1",
    )

    result = verify_numerical_comparison(claim, evidence)

    assert result.outcome == "supported"
    assert result.subject_value == Decimal("73.2")
    assert result.object_value == Decimal("74.2")
    assert len(result.evidence_ids) == 2
    assert result.page_numbers == (9, 9)


def test_extraction_from_processing_result_uses_canonical_document_id(
    longformer_document,
):
    chunks = DocumentChunker().chunk_document(longformer_document)

    result = DocumentProcessingResult(
        document=longformer_document,
        quality_report=longformer_document.quality_report,
        chunks=[
            EmbeddedChunk(chunk=chunk, embedding=[1.0])
            for chunk in chunks
        ],
        embedding_model="test-embedding-model",
    )

    expected_document_id = ChromaVectorStore.create_document_id(result)

    values = extract_numerical_values_from_result(
        result=result,
        page_number=9,
        table_index=0,
        target_model="Longformer-large",
    )

    assert len(values) == 3
    assert all(
        item.document_id == expected_document_id
        for item in values
    )
    assert all(len(item.document_id) == 64 for item in values)
