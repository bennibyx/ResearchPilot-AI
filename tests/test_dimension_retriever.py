"""Tests for dimension-aware evidence retrieval."""

import pytest

from researchpilot.research.dimension_retriever import (
    DimensionAwareEvidenceRetriever,
)
from researchpilot.research.retrieval_plan import build_dimension_queries
from researchpilot.retrieval.vector_store import RetrievedChunk


DOCUMENT_IDS = ["paper-a", "paper-b"]


def make_chunk(document_id, chunk_id):
    return RetrievedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        document_name=f"{document_id}.pdf",
        page_number=1,
        chunk_index=0,
        text=f"Evidence passage {chunk_id}",
        start_char=0,
        end_char=len(f"Evidence passage {chunk_id}"),
        embedding_model="test-model",
    )


class FakeHybridRetriever:
    def __init__(self, result_factory=None):
        self.calls = []
        self.result_factory = result_factory

    def retrieve(self, question, top_k=5, document_ids=None):
        self.calls.append(
            {
                "question": question,
                "top_k": top_k,
                "document_ids": document_ids,
            }
        )

        if self.result_factory is None:
            return []

        return self.result_factory(question, document_ids)


def test_retrieves_every_dimension_for_every_paper():
    fake = FakeHybridRetriever()
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert len(fake.calls) == 14
    assert result.document_ids == tuple(DOCUMENT_IDS)

    for document_id in DOCUMENT_IDS:
        paper_calls = [
            call for call in fake.calls
            if call["document_ids"] == [document_id]
        ]
        assert len(paper_calls) == 7


def test_passes_configured_top_k_to_hybrid_retriever():
    fake = FakeHybridRetriever()
    retriever = DimensionAwareEvidenceRetriever(
        fake,
        top_k_per_dimension=4,
    )

    retriever.retrieve(DOCUMENT_IDS)

    assert all(call["top_k"] == 4 for call in fake.calls)


def test_retrieves_only_within_requested_paper_scope():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk(ids[0], f"{ids[0]}-chunk")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert all(
        candidate.chunk.document_id in DOCUMENT_IDS
        for candidate in result.candidates
    )
    assert all(
        len(call["document_ids"]) == 1
        for call in fake.calls
    )


def test_deduplicates_chunks_and_preserves_all_dimension_matches():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk(ids[0], f"{ids[0]}-shared")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert len(result.candidates) == 2

    expected_dimensions = {
        item.dimension for item in build_dimension_queries()
    }

    for candidate in result.candidates:
        assert {
            match.dimension for match in candidate.matches
        } == expected_dimensions


def test_preserves_retrieval_rank_for_each_dimension():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], f"{ids[0]}-first"),
            make_chunk(ids[0], f"{ids[0]}-second"),
        ]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    for candidate in result.candidates:
        assert candidate.matches

        expected_rank = (
            1 if candidate.chunk.chunk_id.endswith("-first") else 2
        )

        assert all(
            match.rank == expected_rank
            for match in candidate.matches
        )

    assert len(result.candidates) == 4


def test_interleaves_dimensions_before_repeating_each_dimension():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], f"{ids[0]}-{question[:20]}-1"),
            make_chunk(ids[0], f"{ids[0]}-{question[:20]}-2"),
        ]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    first_paper_candidates = [
        candidate
        for candidate in result.candidates
        if candidate.chunk.document_id == DOCUMENT_IDS[0]
    ]

    assert len(first_paper_candidates) == 14
    assert len({
        candidate.matches[0].dimension
        for candidate in first_paper_candidates[:7]
    }) == 7


@pytest.mark.parametrize(
    "document_ids, error",
    [
        ("paper-a", TypeError),
        ([], ValueError),
        (["paper-a"], ValueError),
        (["paper-a", "paper-a"], ValueError),
        (["paper-a", ""], ValueError),
        (["paper-a", 123], TypeError),
    ],
)
def test_validates_document_ids(document_ids, error):
    retriever = DimensionAwareEvidenceRetriever(FakeHybridRetriever())

    with pytest.raises(error):
        retriever.retrieve(document_ids)


def test_rejects_results_from_an_unrequested_document():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk("unexpected-paper", "chunk-1")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    with pytest.raises(ValueError, match="outside"):
        retriever.retrieve(DOCUMENT_IDS)


def test_rejects_duplicate_chunks_in_one_query():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], "duplicate"),
            make_chunk(ids[0], "duplicate"),
        ]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    with pytest.raises(ValueError, match="duplicate"):
        retriever.retrieve(DOCUMENT_IDS)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        DimensionAwareEvidenceRetriever(
            FakeHybridRetriever(),
            top_k_per_dimension=top_k,
        )


def test_chunks_property_returns_candidate_chunks():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk(ids[0], f"{ids[0]}-chunk")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert result.chunks == [
        candidate.chunk for candidate in result.candidates
    ]
