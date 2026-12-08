import pytest

from researchpilot.retrieval.fusion import reciprocal_rank_fusion
from researchpilot.retrieval.vector_store import RetrievedChunk


def make_chunk(
    chunk_id: str,
    page: int = 1,
    document_id: str = "test-document",
):
    return RetrievedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        document_name="test-paper.pdf",
        page_number=page,
        chunk_index=page - 1,
        text=f"Passage {chunk_id}",
        start_char=0,
        end_char=len(f"Passage {chunk_id}"),
        embedding_model="test-model",
        distance=None,
    )


def test_rrf_combines_two_rankings():
    a = make_chunk("a")
    b = make_chunk("b")
    c = make_chunk("c")

    results = reciprocal_rank_fusion(
        [[a, b], [b, c]],
        top_k=3,
    )

    assert [chunk.chunk_id for chunk in results] == ["b", "a", "c"]


def test_rrf_rewards_consistent_high_ranks():
    a = make_chunk("a")
    b = make_chunk("b")
    c = make_chunk("c")

    results = reciprocal_rank_fusion(
        [[a, b, c], [a, c, b]],
        top_k=3,
    )

    assert results[0].chunk_id == "a"


def test_rrf_deduplicates_chunks():
    a = make_chunk("a")
    b = make_chunk("b")

    results = reciprocal_rank_fusion(
        [[a, b], [a]],
        top_k=5,
    )

    assert [chunk.chunk_id for chunk in results].count("a") == 1


def test_rrf_respects_top_k():
    chunks = [make_chunk(str(i)) for i in range(5)]

    results = reciprocal_rank_fusion(
        [chunks],
        top_k=2,
    )

    assert len(results) == 2


def test_rrf_returns_empty_for_empty_rankings():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_rrf_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion([], top_k=top_k)


@pytest.mark.parametrize("rrf_k", [0, -1, True])
def test_rrf_rejects_invalid_rrf_k(rrf_k):
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion([], rrf_k=rrf_k)


def test_rrf_rejects_duplicate_ids_inside_one_ranking():
    a = make_chunk("a")

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        reciprocal_rank_fusion([[a, a]])


def test_rrf_keeps_same_chunk_id_from_different_documents():
    chunk_a = make_chunk("page-8:chunk-1", document_id="paper-a")
    chunk_b = make_chunk("page-8:chunk-1", document_id="paper-b")

    results = reciprocal_rank_fusion([[chunk_a, chunk_b]], top_k=2)

    assert len(results) == 2
    assert {chunk.document_id for chunk in results} == {"paper-a", "paper-b"}
