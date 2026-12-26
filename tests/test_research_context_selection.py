"""Tests for coverage-aware research context candidate ordering."""

import pytest

from researchpilot.research.context_selection import prioritize_candidates
from researchpilot.research.dimension_retriever import (
    DimensionRetrievalMatch,
    RetrievedCandidate,
)
from researchpilot.retrieval.vector_store import RetrievedChunk


def make_candidate(
    document_id,
    chunk_id,
    dimensions,
    rank=1,
):
    text = f"Evidence passage {chunk_id}"

    chunk = RetrievedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        document_name=f"{document_id}.pdf",
        page_number=1,
        chunk_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
        embedding_model="test-model",
        section_title="Experiments",
    )

    matches = tuple(
        DimensionRetrievalMatch(
            dimension=dimension,
            query=f"Query for {dimension}",
            rank=rank,
        )
        for dimension in dimensions
    )

    return RetrievedCandidate(
        chunk=chunk,
        matches=matches,
    )


DOCUMENT_IDS = ["paper-a", "paper-b"]


def test_prioritizes_uncovered_dimensions_within_each_paper():
    candidates = [
        make_candidate("paper-a", "a-results", ["results"]),
        make_candidate("paper-a", "a-method", ["methodology"]),
        make_candidate("paper-a", "a-dataset", ["dataset"]),
        make_candidate("paper-b", "b-results", ["results"]),
        make_candidate("paper-b", "b-method", ["methodology"]),
        make_candidate("paper-b", "b-dataset", ["dataset"]),
    ]

    result = prioritize_candidates(candidates, DOCUMENT_IDS)

    assert len(result) == len(candidates)

    for document_id in DOCUMENT_IDS:
        paper_candidates = [
            candidate
            for candidate in result
            if candidate.chunk.document_id == document_id
        ]

        first_dimensions = {
            candidate.matches[0].dimension
            for candidate in paper_candidates[:3]
        }

        assert first_dimensions == {
            "results",
            "methodology",
            "dataset",
        }


def test_prioritizes_candidate_covering_multiple_uncovered_dimensions():
    candidates = [
        make_candidate(
            "paper-a",
            "single-dimension",
            ["results"],
        ),
        make_candidate(
            "paper-a",
            "multi-dimension",
            ["methodology", "dataset"],
        ),
        make_candidate(
            "paper-b",
            "other-paper",
            ["results"],
        ),
    ]

    result = prioritize_candidates(candidates, DOCUMENT_IDS)

    paper_a_first = next(
        candidate
        for candidate in result
        if candidate.chunk.document_id == "paper-a"
    )

    assert paper_a_first.chunk.chunk_id == "multi-dimension"


def test_uses_retrieval_rank_to_break_equal_coverage_ties():
    candidates = [
        make_candidate(
            "paper-a",
            "lower-ranked",
            ["methodology"],
            rank=3,
        ),
        make_candidate(
            "paper-a",
            "higher-ranked",
            ["dataset"],
            rank=1,
        ),
        make_candidate(
            "paper-b",
            "other-paper",
            ["results"],
        ),
    ]

    result = prioritize_candidates(candidates, DOCUMENT_IDS)

    paper_a_first = next(
        candidate
        for candidate in result
        if candidate.chunk.document_id == "paper-a"
    )

    assert paper_a_first.chunk.chunk_id == "higher-ranked"


def test_preserves_all_candidates_and_original_metadata():
    candidates = [
        make_candidate("paper-a", "a1", ["results"], rank=2),
        make_candidate("paper-a", "a2", ["methodology"], rank=1),
        make_candidate("paper-b", "b1", ["dataset"], rank=3),
    ]

    result = prioritize_candidates(candidates, DOCUMENT_IDS)

    assert len(result) == len(candidates)
    assert {id(item) for item in result} == {
        id(item) for item in candidates
    }

    for candidate in result:
        assert candidate.chunk.chunk_id
        assert candidate.chunk.document_id in DOCUMENT_IDS
        assert candidate.matches
        assert all(match.rank > 0 for match in candidate.matches)


@pytest.mark.parametrize(
    "document_ids",
    [
        [],
        ["paper-a"],
        ["paper-a", "paper-a"],
    ],
)
def test_rejects_invalid_document_ids(document_ids):
    candidates = [
        make_candidate("paper-a", "a1", ["results"]),
        make_candidate("paper-b", "b1", ["results"]),
    ]

    with pytest.raises(ValueError):
        prioritize_candidates(candidates, document_ids)
