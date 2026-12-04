"""Ranking metrics for evaluating research-passage retrieval."""

from collections.abc import Sequence


def _validate_ids(values: Sequence[str], name: str) -> None:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of chunk IDs, not a string")

    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} must contain non-empty string chunk IDs")


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Return the fraction of relevant chunks found in the top k results."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")

    _validate_ids(retrieved_ids, "retrieved_ids")
    _validate_ids(tuple(relevant_ids), "relevant_ids")

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")

    retrieved_top_k = set(retrieved_ids[:k])
    return len(retrieved_top_k & relevant_ids) / len(relevant_ids)


def mean_reciprocal_rank(
    retrieved_rankings: Sequence[Sequence[str]],
    relevant_id_sets: Sequence[set[str]],
) -> float:
    """Calculate mean reciprocal rank across multiple research questions."""
    if len(retrieved_rankings) != len(relevant_id_sets):
        raise ValueError("Each retrieved ranking must have a relevant ID set")

    if not retrieved_rankings:
        raise ValueError("At least one query is required")

    reciprocal_ranks = []

    for retrieved_ids, relevant_ids in zip(
        retrieved_rankings, relevant_id_sets, strict=True
    ):
        _validate_ids(retrieved_ids, "retrieved_ids")
        _validate_ids(tuple(relevant_ids), "relevant_ids")

        if not relevant_ids:
            raise ValueError("Each relevant ID set must be non-empty")

        first_relevant_rank = next(
            (
                rank
                for rank, chunk_id in enumerate(retrieved_ids, start=1)
                if chunk_id in relevant_ids
            ),
            None,
        )

        reciprocal_ranks.append(
            0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
        )

    return sum(reciprocal_ranks) / len(reciprocal_ranks)
