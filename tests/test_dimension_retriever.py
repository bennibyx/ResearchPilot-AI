"""Tests for dimension-aware evidence retrieval."""

import pytest

from researchpilot.research.dimension_retriever import (
    DimensionAwareEvidenceRetriever,
)
from researchpilot.research.retrieval_plan import build_dimension_queries
from researchpilot.retrieval.vector_store import RetrievedChunk


DOCUMENT_IDS = ["paper-a", "paper-b"]


def make_chunk(document_id, chunk_id, section_title=None, text=None, page_number=1):
    return RetrievedChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        document_name=f"{document_id}.pdf",
        page_number=page_number,
        chunk_index=0,
        text=text if text is not None else f"Evidence passage {chunk_id}",
        start_char=0,
        end_char=len(text if text is not None else f"Evidence passage {chunk_id}"),
        embedding_model="test-model",
        section_title=section_title,
    )


class FakeHybridRetriever:
    def __init__(self, result_factory=None):
        self.calls = []
        self.result_factory = result_factory

    def retrieve(self, question, top_k=5, document_ids=None):
        self.calls.append(
            {
                "question": question,
                "top_k": top_k,
                "document_ids": document_ids,
            }
        )

        if self.result_factory is None:
            return []

        return self.result_factory(question, document_ids)


def test_retrieves_every_dimension_for_every_paper():
    fake = FakeHybridRetriever()
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert len(fake.calls) == 14
    assert result.document_ids == tuple(DOCUMENT_IDS)

    for document_id in DOCUMENT_IDS:
        paper_calls = [
            call for call in fake.calls
            if call["document_ids"] == [document_id]
        ]
        assert len(paper_calls) == 7


def test_passes_configured_top_k_to_hybrid_retriever():
    fake = FakeHybridRetriever()
    retriever = DimensionAwareEvidenceRetriever(
        fake,
        top_k_per_dimension=4,
    )

    retriever.retrieve(DOCUMENT_IDS)

    assert all(call["top_k"] == 12 for call in fake.calls)


def test_retrieves_only_within_requested_paper_scope():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk(ids[0], f"{ids[0]}-chunk")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert all(
        candidate.chunk.document_id in DOCUMENT_IDS
        for candidate in result.candidates
    )
    assert all(
        len(call["document_ids"]) == 1
        for call in fake.calls
    )


def test_deduplicates_chunks_and_preserves_all_dimension_matches():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk(ids[0], f"{ids[0]}-shared")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert len(result.candidates) == 2

    expected_dimensions = {
        item.dimension for item in build_dimension_queries()
    }

    for candidate in result.candidates:
        assert {
            match.dimension for match in candidate.matches
        } == expected_dimensions


def test_preserves_retrieval_rank_for_each_dimension():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], f"{ids[0]}-first"),
            make_chunk(ids[0], f"{ids[0]}-second"),
        ]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    for candidate in result.candidates:
        assert candidate.matches

        expected_rank = (
            1 if candidate.chunk.chunk_id.endswith("-first") else 2
        )

        assert all(
            match.rank == expected_rank
            for match in candidate.matches
        )

    assert len(result.candidates) == 4


def test_interleaves_dimensions_before_repeating_each_dimension():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], f"{ids[0]}-{question[:20]}-1"),
            make_chunk(ids[0], f"{ids[0]}-{question[:20]}-2"),
        ]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    first_paper_candidates = [
        candidate
        for candidate in result.candidates
        if candidate.chunk.document_id == DOCUMENT_IDS[0]
    ]

    assert len(first_paper_candidates) == 14
    assert len({
        candidate.matches[0].dimension
        for candidate in first_paper_candidates[:7]
    }) == 7


@pytest.mark.parametrize(
    "document_ids, error",
    [
        ("paper-a", TypeError),
        ([], ValueError),
        (["paper-a"], ValueError),
        (["paper-a", "paper-a"], ValueError),
        (["paper-a", ""], ValueError),
        (["paper-a", 123], TypeError),
    ],
)
def test_validates_document_ids(document_ids, error):
    retriever = DimensionAwareEvidenceRetriever(FakeHybridRetriever())

    with pytest.raises(error):
        retriever.retrieve(document_ids)


def test_rejects_results_from_an_unrequested_document():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk("unexpected-paper", "chunk-1")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    with pytest.raises(ValueError, match="outside"):
        retriever.retrieve(DOCUMENT_IDS)


def test_rejects_duplicate_chunks_in_one_query():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], "duplicate"),
            make_chunk(ids[0], "duplicate"),
        ]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    with pytest.raises(ValueError, match="duplicate"):
        retriever.retrieve(DOCUMENT_IDS)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        DimensionAwareEvidenceRetriever(
            FakeHybridRetriever(),
            top_k_per_dimension=top_k,
        )


def test_chunks_property_returns_candidate_chunks():
    fake = FakeHybridRetriever(
        lambda question, ids: [make_chunk(ids[0], f"{ids[0]}-chunk")]
    )
    retriever = DimensionAwareEvidenceRetriever(fake)

    result = retriever.retrieve(DOCUMENT_IDS)

    assert result.chunks == [
        candidate.chunk for candidate in result.candidates
    ]


def test_excludes_related_work_and_acknowledgements():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], "related", "Related Work"),
            make_chunk(ids[0], "ack", "Acknowledgements"),
            make_chunk(ids[0], "method", "Methodology"),
        ]
    )

    retriever = DimensionAwareEvidenceRetriever(fake)
    result = retriever.retrieve(DOCUMENT_IDS)

    assert all(
        candidate.chunk.section_title
        not in {"Related Work", "Acknowledgements"}
        for candidate in result.candidates
    )


def test_retains_appendix_and_missing_section_metadata():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], "appendix", "Appendix D"),
            make_chunk(ids[0], "unknown", None),
        ]
    )

    retriever = DimensionAwareEvidenceRetriever(fake)
    result = retriever.retrieve(DOCUMENT_IDS)

    chunk_ids = {candidate.chunk.chunk_id for candidate in result.candidates}

    assert "appendix" in chunk_ids
    assert "unknown" in chunk_ids


def test_filters_before_selecting_top_k_and_preserves_original_rank():
    fake = FakeHybridRetriever(
        lambda question, ids: [
            make_chunk(ids[0], "related", "Related Work"),
            make_chunk(ids[0], "method-2", "Methodology"),
            make_chunk(ids[0], "method-3", "Experiments"),
            make_chunk(ids[0], "method-4", "Appendix A"),
        ]
    )

    retriever = DimensionAwareEvidenceRetriever(fake)
    result = retriever.retrieve(DOCUMENT_IDS)

    candidates = [
        candidate for candidate in result.candidates
        if candidate.chunk.document_id == DOCUMENT_IDS[0]
    ]

    assert len(candidates) == 3

    for candidate in candidates:
        assert all(match.rank in {2, 3, 4} for match in candidate.matches)


def test_requests_expanded_candidate_pool():
    fake = FakeHybridRetriever()
    retriever = DimensionAwareEvidenceRetriever(fake)
    retriever.retrieve(DOCUMENT_IDS)

    assert all(call["top_k"] == 9 for call in fake.calls)


def test_dimension_retriever_expands_pool_when_section_filter_underfills():
    class ExpandingFakeRetriever:
        def __init__(self):
            self.calls = []

        def retrieve(self, question, top_k=5, document_ids=None):
            self.calls.append(top_k)
            paper_id = document_ids[0]
            if top_k == 9:
                return [
                    make_chunk(paper_id, f"{paper_id}-related-{i}", "Related Work")
                    for i in range(7)
                ] + [
                    make_chunk(paper_id, f"{paper_id}-eligible-{i}", "Methodology")
                    for i in range(2)
                ]
            return [
                make_chunk(paper_id, f"{paper_id}-related-{i}", "Related Work")
                for i in range(7)
            ] + [
                make_chunk(paper_id, f"{paper_id}-eligible-{i}", "Methodology")
                for i in range(3)
            ]

    fake = ExpandingFakeRetriever()
    retriever = DimensionAwareEvidenceRetriever(fake)
    result = retriever.retrieve(DOCUMENT_IDS)

    assert fake.calls[:2] == [9, 18]
    assert all(
        len([
            candidate for candidate in result.candidates
            if candidate.chunk.document_id == document_id
            and any(match.dimension == "research_objective" for match in candidate.matches)
        ]) >= 3
        for document_id in DOCUMENT_IDS
    )


def test_dimension_retriever_rejects_invalid_max_candidate_multiplier():
    with pytest.raises(ValueError, match="max_candidate_multiplier"):
        DimensionAwareEvidenceRetriever(
            FakeHybridRetriever(),
            candidate_multiplier=4,
            max_candidate_multiplier=3,
        )


def test_excludes_obvious_title_page_copyright_and_author_metadata():
    chunk = make_chunk(
        "paper-a",
        "title-page",
        text=(
            "Google hereby grants permission to reproduce this paper. "
            "Attention Is All You Need. Ashish Vaswani. "
            "Google Brain. avaswani@google.com"
        ),
    )
    assert not DimensionAwareEvidenceRetriever._is_eligible_section(chunk)


def test_retains_first_page_abstract_with_research_content():
    chunk = make_chunk(
        "paper-a",
        "abstract",
        section_title="Abstract",
        text=(
            "Transformer-based models are unable to process long sequences. "
            "We introduce Longformer with an attention mechanism that "
            "scales linearly with sequence length."
        ),
    )
    assert DimensionAwareEvidenceRetriever._is_eligible_section(chunk)


def test_retains_unsectioned_first_page_without_metadata_signals():
    chunk = make_chunk(
        "paper-a",
        "unsectioned",
        text="We introduce a new method and evaluate it on several tasks.",
    )
    assert DimensionAwareEvidenceRetriever._is_eligible_section(chunk)


def test_excludes_author_contribution_metadata_mislabeled_as_abstract():
    chunk = make_chunk(
        "paper-a",
        "author-contributions",
        section_title="Abstract",
        text=(
            "Niki designed, implemented, tuned and evaluated countless "
            "model variants in our original codebase. "
            "Llion was responsible for our initial codebase. "
            "Work performed while at Google Brain. "
            "31st Conference on Neural Information Processing Systems."
        ),
    )
    assert not DimensionAwareEvidenceRetriever._is_eligible_section(chunk)

def test_retains_copyright_like_content_on_page_two():
    chunk = make_chunk(
        "paper-a",
        "page-two",
        text=(
            "Copyright information and author contact "
            "researcher@example.com"
        ),
        page_number=2,
    )

    assert DimensionAwareEvidenceRetriever._is_eligible_section(chunk)
