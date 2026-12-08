import pytest
from types import SimpleNamespace

from researchpilot.rag.answer import (
    AnswerClaim,
    EvidenceCitation,
    ResearchAnswer,
)
from researchpilot.rag.context import ContextAssembler
from researchpilot.rag.foundry_provider import FoundryResearchAnswerProvider
from researchpilot.rag.pipeline import ResearchAnswerPipeline
from researchpilot.retrieval.vector_store import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question, top_k=5, document_ids=None):
        chunks = self.chunks

        if document_ids is not None:
            chunks = [
                chunk
                for chunk in chunks
                if chunk.document_id in document_ids
            ]

        return chunks[:top_k]


class FakeResponses:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_parsed=self.answer)


class FakeClient:
    def __init__(self, answer):
        self.responses = FakeResponses(answer)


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


def make_answer():
    return ResearchAnswer(
        question="How does attention work?",
        summary="Attention enables contextual information exchange.",
        claims=[
            AnswerClaim(
                statement="Attention enables contextual information exchange.",
                claim_type="reported_finding",
                citations=[EvidenceCitation(evidence_id="E1")],
            )
        ],
    )


def test_foundry_provider_works_through_rag_pipeline():
    expected_answer = make_answer()
    client = FakeClient(expected_answer)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    pipeline = ResearchAnswerPipeline(
        retriever=FakeRetriever([make_chunk()]),
        context_assembler=ContextAssembler(),
        provider=provider,
    )

    result = pipeline.run("How does attention work?")

    assert result.answer == expected_answer
    assert len(result.retrieved_chunks) == 1
    assert len(result.context.evidence) == 1
    assert result.context.evidence[0].evidence_id == "E1"

    assert len(client.responses.calls) == 1
    assert client.responses.calls[0]["model"] == "test-deployment"


def test_foundry_pipeline_handles_empty_retrieval_without_model_call():
    client = FakeClient(None)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    pipeline = ResearchAnswerPipeline(
        retriever=FakeRetriever([]),
        context_assembler=ContextAssembler(),
        provider=provider,
    )

    result = pipeline.run("What does the paper conclude?")

    assert result.retrieved_chunks == []
    assert result.context.evidence == []
    assert result.answer.insufficient_evidence is True
    assert result.answer.claims == []
    assert client.responses.calls == []



def test_foundry_pipeline_rejects_unknown_citation():
    invalid_answer = ResearchAnswer(
        question="How does attention work?",
        summary="An unsupported claim.",
        claims=[
            AnswerClaim(
                statement="This claim cites nonexistent evidence.",
                claim_type="reported_finding",
                citations=[EvidenceCitation(evidence_id="E99")],
            )
        ],
    )

    client = FakeClient(invalid_answer)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
    )

    pipeline = ResearchAnswerPipeline(
        retriever=FakeRetriever([make_chunk()]),
        context_assembler=ContextAssembler(),
        provider=provider,
    )

    with pytest.raises(ValueError):
        pipeline.run("How does attention work?")


class FakeChatCompletions:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(parsed=self.answer)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class FakeChatClient:
    def __init__(self, answer):
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(
                completions=FakeChatCompletions(answer)
            )
        )


def test_chat_completions_provider_works_through_rag_pipeline():
    expected_answer = make_answer()
    client = FakeChatClient(expected_answer)

    provider = FoundryResearchAnswerProvider(
        client=client,
        model="test-deployment",
        api_mode="chat_completions",
    )

    pipeline = ResearchAnswerPipeline(
        retriever=FakeRetriever([make_chunk()]),
        context_assembler=ContextAssembler(),
        provider=provider,
    )

    result = pipeline.run("How does attention work?")

    assert result.answer == expected_answer
    assert len(result.retrieved_chunks) == 1
    assert len(result.context.evidence) == 1
    assert result.context.evidence[0].evidence_id == "E1"

    calls = client.beta.chat.completions.calls
    assert len(calls) == 1
    assert calls[0]["model"] == "test-deployment"
    assert calls[0]["response_format"] is ResearchAnswer
