"""Retrieval-query-diversity ordering of research candidates."""

from collections.abc import Sequence

from researchpilot.research.dimension_retriever import RetrievedCandidate
from researchpilot.research.models import REQUIRED_COMPARISON_DIMENSIONS


def prioritize_candidates(
    candidates: Sequence[RetrievedCandidate],
    document_ids: Sequence[str],
) -> list[RetrievedCandidate]:
    """Order candidates to diversify retrieval-query provenance per paper.

    Candidate matches record which dimension queries retrieved a passage.
    They do not establish that the passage semantically supports those
    dimensions. Semantic relevance must be assessed separately.

    Candidates are reordered, never modified or discarded.

    Selection priority:

    1. Number of currently unmatched required-dimension query labels.
    2. Best original retrieval rank.
    3. Original candidate order.
    """
    if len(document_ids) < 2:
        raise ValueError("At least two document IDs are required")

    if any(
        not isinstance(document_id, str) or not document_id.strip()
        for document_id in document_ids
    ):
        raise ValueError("Document IDs cannot be empty")

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Document IDs must be unique")

    selected_ids = set(document_ids)

    if any(
        candidate.chunk.document_id not in selected_ids
        for candidate in candidates
    ):
        raise ValueError("Every candidate must belong to a selected paper")

    ordered: list[RetrievedCandidate] = []

    # Process papers independently, preserving their requested order.
    for document_id in document_ids:
        remaining = [
            (index, candidate)
            for index, candidate in enumerate(candidates)
            if candidate.chunk.document_id == document_id
        ]

        seen_query_dimensions: set[str] = set()

        while remaining:
            def priority(item):
                original_index, candidate = item

                candidate_query_dimensions = {
                    match.dimension
                    for match in candidate.matches
                    if match.dimension in REQUIRED_COMPARISON_DIMENSIONS
                }

                new_query_dimensions = (
                    candidate_query_dimensions - seen_query_dimensions
                )

                best_rank = min(
                    (match.rank for match in candidate.matches),
                    default=float("inf"),
                )

                return (
                    -len(new_query_dimensions),
                    best_rank,
                    original_index,
                )

            selected = min(remaining, key=priority)
            remaining.remove(selected)

            candidate = selected[1]
            ordered.append(candidate)

            seen_query_dimensions.update(
                match.dimension
                for match in candidate.matches
                if match.dimension in REQUIRED_COMPARISON_DIMENSIONS
            )

    return ordered
