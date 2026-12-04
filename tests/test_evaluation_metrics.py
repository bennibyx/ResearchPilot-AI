import pytest

from researchpilot.evaluation.metrics import mean_reciprocal_rank, recall_at_k


def test_recall_at_k_counts_relevant_chunks_in_top_k():
    ranking = ["x", "a", "y", "b", "z"]
    relevant = {"a", "b", "c"}

    assert recall_at_k(ranking, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(ranking, relevant, 5) == pytest.approx(2 / 3)


def test_recall_at_k_returns_zero_when_no_relevant_chunk_is_retrieved():
    assert recall_at_k(["x", "y"], {"a"}, 2) == 0.0


def test_recall_at_k_handles_duplicate_results():
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, 2) == 0.5


def test_recall_at_k_accepts_k_larger_than_results():
    assert recall_at_k(["a"], {"a", "b"}, 10) == 0.5


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_recall_at_k_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(["a"], {"a"}, k)


def test_recall_at_k_rejects_empty_relevant_set():
    with pytest.raises(ValueError, match="cannot be empty"):
        recall_at_k(["a"], set(), 1)


def test_recall_at_k_rejects_invalid_chunk_ids():
    with pytest.raises(ValueError, match="non-empty string"):
        recall_at_k(["a"], {" "}, 1)


def test_mrr_averages_reciprocal_ranks():
    rankings = [["x", "a"], ["b", "x"], ["x", "y"]]
    relevant = [{"a"}, {"b"}, {"z"}]

    assert mean_reciprocal_rank(rankings, relevant) == pytest.approx(0.5)


def test_mrr_returns_one_when_first_results_are_relevant():
    assert mean_reciprocal_rank(
        [["a"], ["b"]], [{"a"}, {"b"}]
    ) == 1.0

def test_mrr_returns_zero_when_no_relevant_results_are_found():
    assert mean_reciprocal_rank([["x", "y"]], [{"a"}]) == 0.0


def test_mrr_rejects_mismatched_query_counts():
    with pytest.raises(ValueError, match="Each retrieved ranking"):
        mean_reciprocal_rank([["a"]], [])


def test_mrr_rejects_empty_query_collection():
    with pytest.raises(ValueError, match="At least one query"):
        mean_reciprocal_rank([], [])


def test_mrr_rejects_empty_relevant_set():
    with pytest.raises(ValueError, match="must be non-empty"):
        mean_reciprocal_rank([["a"]], [set()])
