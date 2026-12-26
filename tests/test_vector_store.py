import pytest

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
    PDFTableCell,
    PDFTableRow,
    PDFTableStructure,
)
from researchpilot.retrieval.chunking import DocumentChunker
from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.pipeline import DocumentProcessingPipeline
from researchpilot.retrieval.vector_store import ChromaVectorStore


class FakeEmbeddingModel:
    """Deterministic embeddings for tests; no model download required."""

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


def make_result(
    text="Attention mechanisms help models process context. " * 5,
):
    page = PageContent(
        page_number=1,
        text=text,
        character_count=len(text),
        has_text=bool(text.strip()),
        image_count=0,
    )

    extracted_count = int(page.has_text)
    status = "extracted" if extracted_count else "no_extractable_text"

    document = IngestedDocument(
        file_name="sample.pdf",
        source_path="/tmp/sample.pdf",
        page_count=1,
        extracted_page_count=extracted_count,
        extraction_status=status,
        metadata=DocumentMetadata(
            title="Sample Research Paper",
            author="Test Author",
        ),
        pages=[page],
    )

    embedding_service = EmbeddingService(
        model_name="fake-test-model",
        model=FakeEmbeddingModel(),
    )

    pipeline = DocumentProcessingPipeline(
        chunker=DocumentChunker(
            chunk_size=100,
            chunk_overlap=20,
        ),
        embedding_service=embedding_service,
    )

    return pipeline.process_document(document)


def test_add_document_stores_all_chunks(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result()

    document_id = store.add_document(result)

    assert len(document_id) == 64
    assert store.count() == len(result.chunks)


def test_search_returns_source_metadata(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result()

    document_id = store.add_document(result)

    retrieved = store.search(
        query_embedding=result.chunks[0].embedding,
        top_k=2,
    )

    assert len(retrieved) == 2

    first = retrieved[0]

    assert first.document_id == document_id
    assert first.chunk_id == (
        f"{document_id}:page-{first.page_number}:chunk-{first.chunk_index}"
    )
    assert first.document_name == "sample.pdf"
    assert first.page_number == 1
    assert first.text
    assert first.start_char >= 0
    assert first.end_char > first.start_char
    assert first.embedding_model == "fake-test-model"
    assert first.title == "Sample Research Paper"
    assert first.author == "Test Author"


def test_database_persists_after_reopening(tmp_path):
    database_path = tmp_path / "chroma"
    result = make_result()

    first_store = ChromaVectorStore(database_path)
    first_store.add_document(result)
    expected_count = first_store.count()

    second_store = ChromaVectorStore(database_path)

    assert second_store.count() == expected_count

    retrieved = second_store.search(
        query_embedding=result.chunks[0].embedding,
        top_k=1,
    )

    assert len(retrieved) == 1


def test_adding_same_document_twice_does_not_duplicate_chunks(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result()

    first_id = store.add_document(result)
    first_count = store.count()

    second_id = store.add_document(result)

    assert first_id == second_id
    assert store.count() == first_count


def test_delete_document_removes_its_chunks(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result()

    document_id = store.add_document(result)

    assert store.count() > 0

    store.delete_document(document_id)

    assert store.count() == 0


def test_document_id_is_independent_of_absolute_path(tmp_path):
    first = make_result()
    second = first.model_copy(
        update={
            "document": first.document.model_copy(
                update={"source_path": "/another/location/sample.pdf"}
            )
        }
    )

    assert (
        ChromaVectorStore.create_document_id(first)
        == ChromaVectorStore.create_document_id(second)
    )


def test_different_content_produces_different_document_ids():
    first = make_result("First research paper content.")
    second = make_result("A completely different research paper.")

    assert (
        ChromaVectorStore.create_document_id(first)
        != ChromaVectorStore.create_document_id(second)
    )


def test_empty_document_does_not_add_chunks(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result("")

    document_id = store.add_document(result)

    assert document_id
    assert store.count() == 0


def test_search_rejects_empty_embedding(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")

    with pytest.raises(ValueError, match="cannot be empty"):
        store.search([])


def test_search_rejects_non_finite_embedding(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")

    with pytest.raises(ValueError, match="finite"):
        store.search([1.0, float("nan")])


def test_search_rejects_invalid_top_k(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")

    with pytest.raises(ValueError, match="positive integer"):
        store.search([1.0, 2.0, 3.0], top_k=0)


def test_delete_rejects_empty_document_id(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")

    with pytest.raises(ValueError, match="cannot be empty"):
        store.delete_document("   ")

def test_search_restores_section_title(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result(
        "1 Introduction\n"
        "Attention mechanisms help models process context effectively."
    )

    store.add_document(result)

    retrieved = store.search(
        query_embedding=result.chunks[0].embedding,
        top_k=1,
    )

    assert len(retrieved) == 1
    assert retrieved[0].section_title == "1 Introduction"


def test_get_all_chunks_restores_section_title(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result(
        "1 Introduction\n"
        "Attention mechanisms help models process context effectively."
    )

    store.add_document(result)

    retrieved = store.get_all_chunks()

    assert len(retrieved) == 1
    assert retrieved[0].section_title == "1 Introduction"


def test_search_filters_to_selected_document(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")

    first = make_result("Paper Alpha discusses attention mechanisms. " * 5)
    second = make_result("Paper Beta discusses reinforcement learning. " * 5)

    first_id = store.add_document(first)
    second_id = store.add_document(second)

    results = store.search(
        query_embedding=first.chunks[0].embedding,
        top_k=20,
        document_ids=[first_id],
    )

    assert results
    assert all(chunk.document_id == first_id for chunk in results)
    assert all(chunk.document_id != second_id for chunk in results)


def test_search_supports_multiple_selected_documents(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")

    first = make_result("Paper Alpha discusses attention mechanisms. " * 5)
    second = make_result("Paper Beta discusses reinforcement learning. " * 5)
    third = make_result("Paper Gamma discusses computer vision. " * 5)

    first_id = store.add_document(first)
    second_id = store.add_document(second)
    third_id = store.add_document(third)

    results = store.search(
        query_embedding=first.chunks[0].embedding,
        top_k=50,
        document_ids=[first_id, second_id],
    )

    returned_ids = {chunk.document_id for chunk in results}

    assert returned_ids == {first_id, second_id}
    assert third_id not in returned_ids


def test_search_returns_empty_for_empty_document_selection(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result()
    store.add_document(result)

    assert store.search(
        query_embedding=result.chunks[0].embedding,
        document_ids=[],
    ) == []


def test_search_returns_empty_for_unknown_document_id(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result()
    store.add_document(result)

    results = store.search(
        query_embedding=result.chunks[0].embedding,
        document_ids=["unknown-document-id"],
    )

    assert results == []


def test_get_all_chunks_preserves_exact_chunk_records(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result(
        "1 Introduction\n"
        "Attention mechanisms help models process context effectively. " * 8
    )

    document_id = store.add_document(result)
    retrieved = store.get_all_chunks()

    expected = {
        (
            f"{document_id}:page-{item.chunk.page_number}"
            f":chunk-{item.chunk.chunk_index}"
        ): item.chunk
        for item in result.chunks
    }

    actual = {chunk.chunk_id: chunk for chunk in retrieved}

    assert set(actual) == set(expected)

    for chunk_id, original in expected.items():
        stored = actual[chunk_id]

        assert stored.document_id == document_id
        assert stored.document_name == "sample.pdf"
        assert stored.page_number == original.page_number
        assert stored.chunk_index == original.chunk_index
        assert stored.text == original.text
        assert stored.start_char == original.start_char
        assert stored.end_char == original.end_char
        assert stored.section_title == original.section_title
        assert stored.embedding_model == result.embedding_model

    store.close()


def test_explicit_collection_creation_creates_new_collection(tmp_path):
    store = ChromaVectorStore(
        tmp_path / "chroma",
        collection_name="new_collection",
        create_collection=True,
    )

    assert store.count() == 0
    store.close()


def test_explicit_collection_creation_refuses_existing_collection(tmp_path):
    database_path = tmp_path / "chroma"

    original = ChromaVectorStore(
        database_path,
        collection_name="protected_collection",
        create_collection=True,
    )
    original.close()

    with pytest.raises(Exception):
        ChromaVectorStore(
            database_path,
            collection_name="protected_collection",
            create_collection=True,
        )

    # Confirm the original collection remains accessible.
    existing = ChromaVectorStore(
        database_path,
        collection_name="protected_collection",
    )
    assert existing.count() == 0
    existing.close()


def test_default_constructor_opens_existing_collection(tmp_path):
    database_path = tmp_path / "chroma"

    first = ChromaVectorStore(
        database_path,
        collection_name="existing_collection",
    )
    first.close()

    second = ChromaVectorStore(
        database_path,
        collection_name="existing_collection",
    )
    assert second.count() == 0
    second.close()


def make_table_result(cell_value="Attention"):
    """Create a processed document containing a real table chunk."""
    base_result = make_result("")
    original_page = base_result.document.pages[0]

    table = PDFTableStructure(
        page_number=1,
        bbox=(10.0, 10.0, 150.0, 30.0),
        row_count=2,
        column_count=2,
        block_indices=[0],
        confidence=0.95,
        reasons=["Test table structure"],
        rows=[
            PDFTableRow(
                cells=[
                    PDFTableCell(
                        text="Metric",
                        bbox=(10.0, 10.0, 80.0, 20.0),
                        column_index=0,
                    ),
                    PDFTableCell(
                        text="Value",
                        bbox=(80.0, 10.0, 150.0, 20.0),
                        column_index=1,
                    ),
                ],
                center_y=15.0,
            ),
            PDFTableRow(
                cells=[
                    PDFTableCell(
                        text=cell_value,
                        bbox=(10.0, 20.0, 80.0, 30.0),
                        column_index=0,
                    ),
                    PDFTableCell(
                        text="0.95",
                        bbox=(80.0, 20.0, 150.0, 30.0),
                        column_index=1,
                    ),
                ],
                center_y=25.0,
            ),
        ],
        column_anchors=[45.0, 115.0],
    )

    page_with_table = original_page.model_copy(
        update={"tables": [table]}
    )
    document_with_table = base_result.document.model_copy(
        update={"pages": [page_with_table]}
    )

    pipeline = DocumentProcessingPipeline(
        chunker=DocumentChunker(
            chunk_size=100,
            chunk_overlap=20,
        ),
        embedding_service=EmbeddingService(
            model_name="fake-test-model",
            model=FakeEmbeddingModel(),
        ),
    )

    result = pipeline.process_document(document_with_table)

    if not any(item.chunk.content_type == "table" for item in result.chunks):
        raise AssertionError("The test fixture did not produce a table chunk.")

    return result


def test_table_metadata_survives_storage_search_and_get_all(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_table_result()

    document_id = store.add_document(result)
    expected = next(
        item.chunk
        for item in result.chunks
        if item.chunk.content_type == "table"
    )

    searched = store.search(
        query_embedding=next(
            item.embedding
            for item in result.chunks
            if item.chunk.content_type == "table"
        ),
        top_k=store.count(),
    )

    search_table = next(
        chunk for chunk in searched
        if chunk.content_type == "table"
    )
    all_table = next(
        chunk for chunk in store.get_all_chunks()
        if chunk.content_type == "table"
    )

    for actual in (search_table, all_table):
        assert actual.document_id == document_id
        assert actual.text == expected.text
        assert actual.table_id == expected.table_id
        assert actual.table_row_start == expected.table_row_start
        assert actual.table_row_end == expected.table_row_end
        assert actual.table_column_count == expected.table_column_count


def test_table_metadata_survives_database_reopening(tmp_path):
    database_path = tmp_path / "chroma"
    result = make_table_result()

    first_store = ChromaVectorStore(database_path)
    first_store.add_document(result)

    expected = next(
        item.chunk
        for item in result.chunks
        if item.chunk.content_type == "table"
    )
    first_store.close()

    reopened_store = ChromaVectorStore(database_path)
    retrieved = reopened_store.get_all_chunks()

    actual = next(
        chunk for chunk in retrieved
        if chunk.content_type == "table"
    )

    assert actual.table_id == expected.table_id
    assert actual.table_row_start == expected.table_row_start
    assert actual.table_row_end == expected.table_row_end
    assert actual.table_column_count == expected.table_column_count


def test_document_id_changes_when_table_structure_changes():
    first = make_table_result("Metric A")
    second = make_table_result("Metric B")

    assert first.document.pages[0].text == second.document.pages[0].text

    assert (
        ChromaVectorStore.create_document_id(first)
        != ChromaVectorStore.create_document_id(second)
    )
