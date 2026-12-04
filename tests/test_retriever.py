import pytest

from researchpilot.ingestion.models import (
    DocumentMetadata,
    IngestedDocument,
    PageContent,
)
from researchpilot.retrieval.chunking import DocumentChunker
from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.pipeline import DocumentProcessingPipeline
from researchpilot.retrieval.retriever import ResearchRetriever
from researchpilot.retrieval.vector_store import ChromaVectorStore


class FakeEmbeddingModel:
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


def make_embedding_service(model_name="fake-test-model"):
    return EmbeddingService(
        model_name=model_name,
        model=FakeEmbeddingModel(),
    )


def make_result():
    text = "Self attention allows tokens to exchange contextual information. " * 8

    page = PageContent(
        page_number=1,
        text=text,
        character_count=len(text),
        has_text=True,
        image_count=0,
    )

    document = IngestedDocument(
        file_name="attention-paper.pdf",
        source_path="/tmp/attention-paper.pdf",
        page_count=1,
        extracted_page_count=1,
        extraction_status="extracted",
        metadata=DocumentMetadata(
            title="Understanding Self Attention",
            author="Test Author",
        ),
        pages=[page],
    )

    pipeline = DocumentProcessingPipeline(
        chunker=DocumentChunker(chunk_size=100, chunk_overlap=20),
        embedding_service=make_embedding_service(),
    )

    return pipeline.process_document(document)


def test_retriever_returns_evidence_for_question(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    result = make_result()
    store.add_document(result)

    retriever = ResearchRetriever(
        embedding_service=make_embedding_service(),
        vector_store=store,
    )

    evidence = retriever.retrieve(
        "How does self attention work?",
        top_k=3,
    )

    assert len(evidence) == 3
    assert all(item.document_name == "attention-paper.pdf" for item in evidence)
    assert all(item.page_number == 1 for item in evidence)
    assert all(item.text for item in evidence)


def test_retriever_rejects_empty_question(tmp_path):
    retriever = ResearchRetriever(
        make_embedding_service(),
        ChromaVectorStore(tmp_path / "chroma"),
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        retriever.retrieve("   ")


def test_retriever_rejects_non_string_question(tmp_path):
    retriever = ResearchRetriever(
        make_embedding_service(),
        ChromaVectorStore(tmp_path / "chroma"),
    )

    with pytest.raises(TypeError, match="Question must be a string"):
        retriever.retrieve(None)


def test_retriever_rejects_invalid_top_k(tmp_path):
    retriever = ResearchRetriever(
        make_embedding_service(),
        ChromaVectorStore(tmp_path / "chroma"),
    )

    with pytest.raises(ValueError, match="positive integer"):
        retriever.retrieve("Explain attention", top_k=0)


def test_retriever_returns_empty_for_empty_store(tmp_path):
    retriever = ResearchRetriever(
        make_embedding_service(),
        ChromaVectorStore(tmp_path / "chroma"),
    )

    assert retriever.retrieve("Explain attention") == []


def test_retriever_rejects_different_embedding_model(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    store.add_document(make_result())

    retriever = ResearchRetriever(
        embedding_service=make_embedding_service("another-model"),
        vector_store=store,
    )

    with pytest.raises(ValueError, match="embedding models must match"):
        retriever.retrieve("Explain attention")


def test_vector_store_rejects_mixed_embedding_models(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma")
    store.add_document(make_result())

    different_model_result = make_result().model_copy(
        update={"embedding_model": "another-model"}
    )

    with pytest.raises(ValueError, match="Cannot mix embedding models"):
        store.add_document(different_model_result)
