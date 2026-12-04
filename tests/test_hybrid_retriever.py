import pytest

from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.hybrid_retriever import HybridRetriever
from researchpilot.retrieval.vector_store import RetrievedChunk


def make_chunk(chunk_id: str, text: str, page: int = 1):
    return RetrievedChunk(
        document_id="test-document",
        chunk_id=chunk_id,
        document_name="test-paper.pdf",
        page_number=page,
        chunk_index=page - 1,
        text=text,
        start_char=0,
        end_char=len(text),
        embedding_model="test-model",
        distance=None,
    )


class FakeDenseRetriever:
    def __init__(self, results):
        self.results = results
        self.last_question = None
        self.last_top_k = None

    def retrieve(self, question: str, top_k: int = 5):
        self.last_question = question
        self.last_top_k = top_k
        return self.results[:top_k]


def make_hybrid():
    a = make_chunk("a", "Adam optimizer warmup")
    b = make_chunk("b", "Adam optimizer training warmup")
    c = make_chunk("c", "Attention heads and encoder")
    d = make_chunk("d", "Adam learning rate schedule")

    dense = FakeDenseRetriever([a, c, b, d])
    bm25 = BM25Retriever([a, b, c, d])

    return HybridRetriever(dense, bm25), dense


def test_hybrid_combines_dense_and_bm25_rankings():
    hybrid, _ = make_hybrid()

    results = hybrid.retrieve("Adam optimizer warmup", top_k=3)

    result_ids = [chunk.chunk_id for chunk in results]

    assert "a" in result_ids
    assert "b" in result_ids
    assert "d" in result_ids
    assert result_ids.index("b") < result_ids.index("d")


def test_hybrid_requests_expanded_candidate_pool():
    hybrid, dense = make_hybrid()

    hybrid.retrieve("Adam optimizer warmup", top_k=2)

    assert dense.last_top_k == 6


def test_hybrid_returns_requested_number_of_results():
    hybrid, _ = make_hybrid()

    results = hybrid.retrieve("Adam optimizer warmup", top_k=2)

    assert len(results) == 2


def test_hybrid_preserves_original_chunk_metadata():
    hybrid, _ = make_hybrid()

    results = hybrid.retrieve("Adam optimizer warmup", top_k=3)
    result_a = next(chunk for chunk in results if chunk.chunk_id == "a")

    assert result_a.document_id == "test-document"
    assert result_a.document_name == "test-paper.pdf"
    assert result_a.text == "Adam optimizer warmup"


def test_hybrid_rejects_invalid_question():
    hybrid, _ = make_hybrid()

    with pytest.raises(ValueError, match="cannot be empty"):
        hybrid.retrieve("   ")

    with pytest.raises(TypeError, match="must be a string"):
        hybrid.retrieve(None)


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_hybrid_rejects_invalid_top_k(top_k):
    hybrid, _ = make_hybrid()

    with pytest.raises(ValueError, match="top_k"):
        hybrid.retrieve("Adam optimizer", top_k=top_k)


@pytest.mark.parametrize("multiplier", [0, -1, True])
def test_hybrid_rejects_invalid_candidate_multiplier(multiplier):
    with pytest.raises(ValueError, match="candidate_multiplier"):
        HybridRetriever(
            FakeDenseRetriever([]),
            BM25Retriever([]),
            candidate_multiplier=multiplier,
        )


@pytest.mark.parametrize("rrf_k", [0, -1, True])
def test_hybrid_rejects_invalid_rrf_k(rrf_k):
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(
            FakeDenseRetriever([]),
            BM25Retriever([]),
            rrf_k=rrf_k,
        )
