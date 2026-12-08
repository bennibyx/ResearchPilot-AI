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

    scores: dict[tuple[str, str], float] = {}
    chunks: dict[tuple[str, str], RetrievedChunk] = {}
    insertion_order: dict[tuple[str, str], int] = {}

    for ranking in rankings:
        seen: set[tuple[str, str]] = set()

        for rank, chunk in enumerate(ranking, start=1):
            chunk_key = (chunk.document_id, chunk.chunk_id)

            if chunk_key in seen:
                raise ValueError(
                    f"Duplicate chunk ID in a ranking: {chunk.chunk_id}"
                )
            seen.add(chunk_key)

            if chunk_key not in scores:
                scores[chunk_key] = 0.0
                chunks[chunk_key] = chunk
                insertion_order[chunk_key] = len(insertion_order)

            scores[chunk_key] += 1.0 / (rrf_k + rank)

    ranked_ids = sorted(
        scores,
        key=lambda chunk_key: (
            -scores[chunk_key],
            insertion_order[chunk_key],
        ),
    )

    return [chunks[chunk_key] for chunk_key in ranked_ids[:top_k]]
