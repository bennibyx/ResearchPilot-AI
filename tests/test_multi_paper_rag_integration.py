"""End-to-end tests for multi-paper hybrid RAG."""

from researchpilot.rag.context import ContextAssembler
from researchpilot.rag.mock_provider import MockResearchAnswerProvider
from researchpilot.rag.pipeline import ResearchAnswerPipeline
from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.hybrid_retriever import HybridRetriever
from researchpilot.retrieval.vector_store import RetrievedChunk


def make_chunk(chunk_id: str, document_id: str, text: str):
    return RetrievedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        document_name=f"{document_id}.pdf",
        page_number=1,
        chunk_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
        embedding_model="test-model",
    )


class FakeDenseRetriever:
    """Deterministic dense retriever for integration testing."""

    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question, top_k=5, document_ids=None):
        results = self.chunks

        if document_ids is not None:
            selected_ids = set(document_ids)
            results = [
                chunk
                for chunk in results
                if chunk.document_id in selected_ids
            ]

        return results[:top_k]


def test_selected_papers_flow_through_hybrid_rag_and_citations():
    chunks = [
        make_chunk(
            "chunk-a",
            "paper-a",
            "Attention uses query key and value representations "
            "to calculate contextual representations.",
        ),
        make_chunk(
            "chunk-b",
            "paper-b",
            "The attention mechanism computes relationships "
            "between queries and keys to combine values.",
        ),
        make_chunk(
            "chunk-c",
            "paper-c",
            "Attention uses query key and value representations "
            "for contextual information processing.",
        ),
    ]

    dense_retriever = FakeDenseRetriever(chunks)
    bm25_retriever = BM25Retriever(chunks)

    hybrid_retriever = HybridRetriever(
        dense_retriever,
        bm25_retriever,
    )

    pipeline = ResearchAnswerPipeline(
        retriever=hybrid_retriever,
        context_assembler=ContextAssembler(),
        provider=MockResearchAnswerProvider(),
    )

    selected_document_ids = ["paper-a", "paper-b"]

    result = pipeline.run(
        question="How does the attention mechanism work?",
        top_k=5,
        document_ids=selected_document_ids,
    )

    selected_ids = set(selected_document_ids)

    retrieved_document_ids = {
        chunk.document_id for chunk in result.retrieved_chunks
    }

    evidence_document_ids = {
        evidence.document_id for evidence in result.context.evidence
    }

    resolved_citation_document_ids = {
        citation.document_id
        for claim in result.resolved_claims
        for citation in claim.citations
    }

    assert retrieved_document_ids == selected_ids
    assert evidence_document_ids == selected_ids
    assert resolved_citation_document_ids
    assert resolved_citation_document_ids <= selected_ids

    assert result.answer.claims
    assert len(result.resolved_claims) == len(result.answer.claims)
