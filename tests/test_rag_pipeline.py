import pytest

from researchpilot.rag.context import ContextAssembler
from researchpilot.rag.mock_provider import MockResearchAnswerProvider
from researchpilot.rag.pipeline import ResearchAnswerPipeline
from researchpilot.retrieval.vector_store import RetrievedChunk


class FakeRetriever:
    """Return predefined chunks without accessing a vector database."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.received_question = None
        self.received_top_k = None
        self.received_document_ids = None

    def retrieve(self, question, top_k=5, document_ids=None):
        self.received_question = question
        self.received_top_k = top_k
        self.received_document_ids = document_ids

        if document_ids is None:
            return self.chunks[:top_k]

        selected_ids = set(document_ids)
        return [
            chunk for chunk in self.chunks
            if chunk.document_id in selected_ids
        ][:top_k]


def make_chunk():
    return RetrievedChunk(
        document_id="doc-1",
        chunk_id="chunk-1",
        document_name="attention-paper.pdf",
        page_number=3,
        chunk_index=0,
        text="Attention enables contextual information exchange.",
        start_char=0,
        end_char=52,
        embedding_model="test-model",
        section_title="Introduction",
    )


def make_pipeline(chunks):
    retriever = FakeRetriever(chunks)

    pipeline = ResearchAnswerPipeline(
        retriever=retriever,
        context_assembler=ContextAssembler(),
        provider=MockResearchAnswerProvider(),
    )

    return pipeline, retriever


def test_pipeline_generates_evidence_linked_answer():
    pipeline, retriever = make_pipeline([make_chunk()])

    result = pipeline.run(
        question="How does attention work?",
        top_k=3,
    )

    assert result.answer.question == "How does attention work?"
    assert result.answer.insufficient_evidence is False
    assert len(result.retrieved_chunks) == 1
    assert len(result.context.evidence) == 1
    assert result.answer.claims[0].citations[0].evidence_id == "E1"

    assert retriever.received_question == "How does attention work?"
    assert retriever.received_top_k == 3


def test_pipeline_handles_no_retrieved_evidence():
    pipeline, _ = make_pipeline([])

    result = pipeline.run("What does the paper conclude?")

    assert result.retrieved_chunks == []
    assert result.context.evidence == []
    assert result.answer.insufficient_evidence is True
    assert result.answer.claims == []


def test_pipeline_rejects_invalid_question():
    pipeline, _ = make_pipeline([make_chunk()])

    with pytest.raises(ValueError, match="Question cannot be empty"):
        pipeline.run("   ")


def test_pipeline_rejects_invalid_top_k():
    pipeline, _ = make_pipeline([make_chunk()])

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        pipeline.run("How does attention work?", top_k=0)


class InvalidCitationProvider:
    """Simulate a provider that returns a nonexistent evidence ID."""

    def generate(self, context):
        from researchpilot.rag.answer import (
            AnswerClaim,
            EvidenceCitation,
            ResearchAnswer,
        )

        return ResearchAnswer(
            question=context.question,
            summary="Invalid test answer.",
            claims=[
                AnswerClaim(
                    statement="This claim uses nonexistent evidence.",
                    claim_type="inferred_observation",
                    citations=[
                        EvidenceCitation(evidence_id="E99")
                    ],
                )
            ],
        )


def test_pipeline_rejects_invalid_provider_citation():
    retriever = FakeRetriever([make_chunk()])

    pipeline = ResearchAnswerPipeline(
        retriever=retriever,
        context_assembler=ContextAssembler(),
        provider=InvalidCitationProvider(),
    )

    with pytest.raises(ValueError, match="E99"):
        pipeline.run("How does attention work?")


def test_pipeline_logs_successful_execution(caplog):
    import logging

    pipeline, _ = make_pipeline([make_chunk()])

    with caplog.at_level(
        logging.INFO,
        logger="researchpilot.rag.pipeline",
    ):
        pipeline.run("How does attention work?")

    messages = [record.message for record in caplog.records]

    assert "rag_retrieval_completed" in messages
    assert "rag_context_assembled" in messages
    assert "rag_answer_generation_completed" in messages
    assert "rag_citation_validation_passed" in messages


def test_pipeline_resolves_citations_to_original_source():
    pipeline, _ = make_pipeline([make_chunk()])

    result = pipeline.run("How does attention work?")

    assert len(result.resolved_claims) == 1

    resolved_claim = result.resolved_claims[0]
    assert resolved_claim.claim_type == "reported_finding"
    assert len(resolved_claim.citations) == 1

    citation = resolved_claim.citations[0]
    assert citation.evidence_id == "E1"
    assert citation.document_id == "doc-1"
    assert citation.document_name == "attention-paper.pdf"
    assert citation.page_number == 3
    assert citation.section_title == "Introduction"
    assert citation.chunk_id == "chunk-1"
    assert citation.text == "Attention enables contextual information exchange."


def test_pipeline_forwards_selected_document_ids():
    pipeline, retriever = make_pipeline([make_chunk()])

    pipeline.run(
        "How does attention work?",
        document_ids=["doc-1"],
    )

    assert retriever.received_document_ids == ["doc-1"]


def test_pipeline_returns_insufficient_evidence_for_empty_selection():
    pipeline, retriever = make_pipeline([make_chunk()])

    result = pipeline.run(
        "How does attention work?",
        document_ids=[],
    )

    assert retriever.received_document_ids == []
    assert result.retrieved_chunks == []
    assert result.context.evidence == []
    assert result.answer.insufficient_evidence is True
    assert result.answer.claims == []


def test_pipeline_preserves_all_papers_when_selection_is_none():
    pipeline, retriever = make_pipeline([make_chunk()])

    result = pipeline.run("How does attention work?")

    assert retriever.received_document_ids is None
    assert len(result.retrieved_chunks) == 1
