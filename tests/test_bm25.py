import pytest

from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.vector_store import RetrievedChunk


def make_chunk(
    chunk_id: str,
    text: str,
    page: int = 1,
    document_id: str = "test-document",
):
    return RetrievedChunk(
        document_id=document_id,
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


def test_bm25_ranks_matching_passage_first():
    chunks = [
        make_chunk(
            "unrelated",
            "Attention heads exchange contextual information.",
        ),
        make_chunk(
            "matching",
            "The Adam optimizer uses warmup steps during training.",
        ),
    ]

    results = BM25Retriever(chunks).retrieve(
        "Adam optimizer warmup",
        top_k=2,
    )

    assert [chunk.chunk_id for chunk in results] == ["matching"]


def test_bm25_is_case_insensitive():
    chunks = [
        make_chunk("one", "TRANSFORMER attention mechanism")
    ]

    results = BM25Retriever(chunks).retrieve("transformer ATTENTION")

    assert [chunk.chunk_id for chunk in results] == ["one"]


def test_bm25_returns_empty_when_no_terms_match():
    retriever = BM25Retriever([
        make_chunk("one", "Attention mechanism")
    ])

    assert retriever.retrieve("quantum chemistry") == []


def test_bm25_respects_top_k():
    chunks = [
        make_chunk("one", "Adam optimizer warmup"),
        make_chunk("two", "Adam optimizer schedule"),
        make_chunk("three", "Adam optimizer training"),
    ]

    results = BM25Retriever(chunks).retrieve(
        "Adam optimizer",
        top_k=2,
    )

    assert len(results) == 2


def test_bm25_rejects_invalid_inputs():
    retriever = BM25Retriever([
        make_chunk("one", "Attention mechanism")
    ])

    with pytest.raises(ValueError, match="Question cannot be empty"):
        retriever.retrieve("   ")

    with pytest.raises(TypeError, match="Question must be a string"):
        retriever.retrieve(None)

    with pytest.raises(ValueError, match="positive integer"):
        retriever.retrieve("attention", top_k=0)


@pytest.mark.parametrize(
    "k1",
    [0, -1, float("inf"), float("nan")],
)
def test_bm25_rejects_invalid_k1(k1):
    with pytest.raises(ValueError, match="k1"):
        BM25Retriever([], k1=k1)


@pytest.mark.parametrize(
    "b",
    [-0.1, 1.1, float("inf"), float("nan")],
)
def test_bm25_rejects_invalid_b(b):
    with pytest.raises(ValueError, match="between 0 and 1"):
        BM25Retriever([], b=b)


def test_bm25_rejects_duplicate_chunk_ids():
    chunk = make_chunk("duplicate", "Attention mechanism")

    with pytest.raises(ValueError, match="unique"):
        BM25Retriever([chunk, chunk])


def test_bm25_handles_empty_collection():
    assert BM25Retriever([]).retrieve("attention") == []


def test_bm25_filters_to_selected_documents():
    chunks = [
        make_chunk(
            "paper-a",
            "Transformer attention mechanism",
            document_id="paper-a",
        ),
        make_chunk(
            "paper-b",
            "Adam optimizer warmup training",
            document_id="paper-b",
        ),
    ]

    results = BM25Retriever(chunks).retrieve(
        "Adam optimizer",
        document_ids=["paper-b"],
    )

    assert [chunk.chunk_id for chunk in results] == ["paper-b"]


def test_bm25_supports_multiple_selected_documents():
    chunks = [
        make_chunk("one", "Attention mechanism", document_id="paper-a"),
        make_chunk("two", "Attention heads", document_id="paper-b"),
        make_chunk("three", "Attention optimization", document_id="paper-c"),
    ]

    results = BM25Retriever(chunks).retrieve(
        "attention",
        document_ids=["paper-a", "paper-c"],
    )

    assert {chunk.document_id for chunk in results} == {
        "paper-a",
        "paper-c",
    }


def test_bm25_returns_empty_for_empty_document_selection():
    retriever = BM25Retriever([
        make_chunk("one", "Attention mechanism"),
    ])

    assert retriever.retrieve(
        "attention",
        document_ids=[],
    ) == []


def test_bm25_returns_empty_for_unknown_document_id():
    retriever = BM25Retriever([
        make_chunk("one", "Attention mechanism"),
    ])

    assert retriever.retrieve(
        "attention",
        document_ids=["unknown-paper"],
    ) == []


@pytest.mark.parametrize(
    ("document_ids", "error", "message"),
    [
        ("paper-a", TypeError, "sequence of strings"),
        ([123], TypeError, "Every document ID"),
        ([" "], ValueError, "cannot be empty"),
        (["paper-a", "paper-a"], ValueError, "unique"),
    ],
)
def test_bm25_rejects_invalid_document_selections(
    document_ids,
    error,
    message,
):
    retriever = BM25Retriever([
        make_chunk("one", "Attention mechanism"),
    ])

    with pytest.raises(error, match=message):
        retriever.retrieve(
            "attention",
            document_ids=document_ids,
        )
