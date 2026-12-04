"""Rank fusion utilities for combining retrieval results."""

from collections.abc import Sequence

from researchpilot.retrieval.vector_store import RetrievedChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]],
    *,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combine ranked passage lists using Reciprocal Rank Fusion."""
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if type(rrf_k) is not int or rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer")

    scores: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}
    insertion_order: dict[str, int] = {}

    for ranking in rankings:
        seen: set[str] = set()

        for rank, chunk in enumerate(ranking, start=1):
            chunk_id = chunk.chunk_id

            if chunk_id in seen:
                raise ValueError(
                    f"Duplicate chunk ID in a ranking: {chunk_id}"
                )
            seen.add(chunk_id)

            if chunk_id not in scores:
                scores[chunk_id] = 0.0
                chunks[chunk_id] = chunk
                insertion_order[chunk_id] = len(insertion_order)

            scores[chunk_id] += 1.0 / (rrf_k + rank)

    ranked_ids = sorted(
        scores,
        key=lambda chunk_id: (
            -scores[chunk_id],
            insertion_order[chunk_id],
        ),
    )

    return [chunks[chunk_id] for chunk_id in ranked_ids[:top_k]]
