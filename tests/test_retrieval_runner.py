from dataclasses import dataclass

import pytest

from researchpilot.evaluation.retrieval_runner import evaluate_dataset


@dataclass
class FakeRetrievedChunk:
    chunk_id: str
    page_number: int


class FakeRetriever:
    def __init__(self, rankings):
        self.rankings = rankings
        self.calls = 0

    def retrieve(self, question, top_k=5):
        ranking = self.rankings[self.calls]
        self.calls += 1
        return ranking[:top_k]


def make_chunk(chunk_id, page=1):
    return FakeRetrievedChunk(chunk_id, page)


def test_evaluate_dataset_calculates_metrics():
    retriever = FakeRetriever(
        [
            [
                make_chunk("a", 2),
                make_chunk("x", 3),
                make_chunk("b", 4),
            ],
            [
                make_chunk("y", 5),
                make_chunk("c", 6),
            ],
        ]
    )

    queries = [
        {
            "query_id": "q01",
            "question": "Question one?",
            "relevant_chunk_ids": ["a", "b"],
        },
        {
            "query_id": "q02",
            "question": "Question two?",
            "relevant_chunk_ids": ["c"],
        },
    ]

    result = evaluate_dataset(retriever, queries, top_k=5)

    assert result["query_count"] == 2
    assert result["top_k"] == 5

    assert result["metrics"]["recall_at_1"] == pytest.approx(0.25)
    assert result["metrics"]["recall_at_3"] == pytest.approx(1.0)
    assert result["metrics"]["recall_at_5"] == pytest.approx(1.0)

    assert result["metrics"]["mean_reciprocal_rank"] == pytest.approx(0.75)
    assert result["query_results"][0]["retrieved_pages"] == [2, 3, 4]


def test_evaluate_dataset_rejects_empty_queries():
    retriever = FakeRetriever([])

    with pytest.raises(ValueError, match="At least one"):
        evaluate_dataset(retriever, [])


def test_evaluate_dataset_rejects_invalid_top_k():
    retriever = FakeRetriever([])

    with pytest.raises(ValueError, match="positive integer"):
        evaluate_dataset(retriever, [], top_k=0)


def test_evaluate_dataset_rejects_empty_relevance_labels():
    retriever = FakeRetriever([])

    queries = [
        {
            "query_id": "q01",
            "question": "Question?",
            "relevant_chunk_ids": [],
        }
    ]

    with pytest.raises(ValueError, match="no relevant chunk IDs"):
        evaluate_dataset(retriever, queries)
