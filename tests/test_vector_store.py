import pytest

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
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
