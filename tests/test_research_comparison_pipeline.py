"""Tests for the evidence-grounded paper comparison pipeline."""

import pytest

from researchpilot.rag.context import AssembledContext, EvidenceItem
from researchpilot.research.comparison import PaperComparisonPipeline
from researchpilot.research.models import (
    ComparisonObservationDraft,
    PaperComparisonDraft,
)


class FakeComparisonProvider:
    """Deterministic comparison provider for testing."""

    def __init__(self, draft):
        self.draft = draft
        self.calls = 0

    def generate(self, context, document_ids):
        self.calls += 1
        return self.draft


def make_evidence(evidence_id, document_id, chunk_id):
    return EvidenceItem(
        evidence_id=evidence_id,
        document_id=document_id,
        chunk_id=chunk_id,
        document_name=f"{document_id}.pdf",
        page_number=3,
        section_title="Methodology",
        text=f"Evidence from {document_id}.",
        start_char=0,
        end_char=30,
    )


def make_context():
    evidence = [
        make_evidence("E1", "paper-a", "chunk-a"),
        make_evidence("E2", "paper-b", "chunk-b"),
    ]

    return AssembledContext(
        question="Compare the methodologies.",
        evidence=evidence,
        context_text="[E1] Paper A\n[E2] Paper B",
        excluded_chunk_ids=[],
        context_char_count=30,
    )


def make_draft(
    document_ids=None,
    evidence_ids=None,
    comparison_scope="cross_paper",
):
    document_ids = document_ids or ["paper-a", "paper-b"]
    evidence_ids = evidence_ids or ["E1", "E2"]

    return PaperComparisonDraft(
        document_ids=document_ids,
        observations=[
            ComparisonObservationDraft(
                dimension="methodology",
                observation="The papers describe their methodologies.",
                observation_type="reported_fact",
                comparison_scope=comparison_scope,
                citations=[
                    {"evidence_id": evidence_id}
                    for evidence_id in evidence_ids
                ],
            )
        ],
    )


def test_pipeline_resolves_comparison_citations():
    provider = FakeComparisonProvider(make_draft())
    pipeline = PaperComparisonPipeline(provider)

    result = pipeline.run(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert len(result.observations) == 1

    observation = result.observations[0]
    citations = observation.citations

    assert observation.comparison_scope == "cross_paper"
    assert len(citations) == 2
    assert {citation.document_id for citation in citations} == {
        "paper-a",
        "paper-b",
    }
    assert all(citation.page_number == 3 for citation in citations)
    assert provider.calls == 1


def test_pipeline_accepts_single_paper_observation_with_multiple_citations():
    evidence = [
        make_evidence("E1", "paper-a", "chunk-a"),
        make_evidence("E2", "paper-a", "chunk-b"),
        make_evidence("E3", "paper-b", "chunk-c"),
    ]

    context = AssembledContext(
        question="Compare the methodologies.",
        evidence=evidence,
        context_text="Evidence from both papers.",
        excluded_chunk_ids=[],
        context_char_count=30,
    )

    draft = make_draft(
        evidence_ids=["E1", "E2"],
        comparison_scope="single_paper",
    )

    provider = FakeComparisonProvider(draft)
    result = PaperComparisonPipeline(provider).run(
        context,
        ["paper-a", "paper-b"],
    )

    observation = result.observations[0]

    assert observation.comparison_scope == "single_paper"
    assert len(observation.citations) == 2
    assert {
        citation.document_id for citation in observation.citations
    } == {"paper-a"}


def test_pipeline_rejects_cross_paper_scope_with_one_source_paper():
    evidence = [
        make_evidence("E1", "paper-a", "chunk-a"),
        make_evidence("E2", "paper-a", "chunk-b"),
        make_evidence("E3", "paper-b", "chunk-c"),
    ]

    context = AssembledContext(
        question="Compare the methodologies.",
        evidence=evidence,
        context_text="Evidence from both papers.",
        excluded_chunk_ids=[],
        context_char_count=30,
    )

    draft = make_draft(evidence_ids=["E1", "E2"])
    provider = FakeComparisonProvider(draft)

    with pytest.raises(ValueError, match="at least two papers"):
        PaperComparisonPipeline(provider).run(
            context,
            ["paper-a", "paper-b"],
        )


def test_pipeline_rejects_fewer_than_two_selected_papers():
    provider = FakeComparisonProvider(make_draft())
    pipeline = PaperComparisonPipeline(provider)

    with pytest.raises(ValueError, match="At least two"):
        pipeline.run(make_context(), ["paper-a"])


def test_pipeline_rejects_evidence_from_unselected_paper():
    provider = FakeComparisonProvider(make_draft())
    pipeline = PaperComparisonPipeline(provider)

    context = AssembledContext(
        question="Compare papers.",
        evidence=[
            make_evidence("E1", "paper-a", "chunk-a"),
            make_evidence("E2", "paper-c", "chunk-c"),
        ],
        context_text="Evidence",
        excluded_chunk_ids=[],
        context_char_count=8,
    )

    with pytest.raises(ValueError, match="unselected paper"):
        pipeline.run(context, ["paper-a", "paper-b"])

    assert provider.calls == 0


def test_pipeline_rejects_evidence_from_only_one_paper():
    provider = FakeComparisonProvider(make_draft())
    pipeline = PaperComparisonPipeline(provider)

    context = AssembledContext(
        question="Compare papers.",
        evidence=[
            make_evidence("E1", "paper-a", "chunk-a"),
        ],
        context_text="Evidence",
        excluded_chunk_ids=[],
        context_char_count=8,
    )

    with pytest.raises(ValueError, match="at least two papers"):
        pipeline.run(context, ["paper-a", "paper-b"])

    assert provider.calls == 0


def test_pipeline_rejects_unknown_citation():
    provider = FakeComparisonProvider(
        make_draft(evidence_ids=["E1", "E9"])
    )
    pipeline = PaperComparisonPipeline(provider)

    with pytest.raises(ValueError, match="unavailable evidence"):
        pipeline.run(make_context(), ["paper-a", "paper-b"])


def test_pipeline_rejects_mismatched_provider_document_ids():
    provider = FakeComparisonProvider(
        make_draft(document_ids=["paper-a", "paper-c"])
    )
    pipeline = PaperComparisonPipeline(provider)

    with pytest.raises(ValueError, match="do not match"):
        pipeline.run(make_context(), ["paper-a", "paper-b"])


def test_pipeline_rejects_duplicate_selected_document_ids():
    provider = FakeComparisonProvider(make_draft())
    pipeline = PaperComparisonPipeline(provider)

    with pytest.raises(ValueError, match="unique"):
        pipeline.run(make_context(), ["paper-a", "paper-a"])


def test_pipeline_rejects_duplicate_context_evidence_ids():
    provider = FakeComparisonProvider(make_draft())
    pipeline = PaperComparisonPipeline(provider)

    context = AssembledContext(
        question="Compare papers.",
        evidence=[
            make_evidence("E1", "paper-a", "chunk-a"),
            make_evidence("E1", "paper-b", "chunk-b"),
        ],
        context_text="Evidence",
        excluded_chunk_ids=[],
        context_char_count=8,
    )

    with pytest.raises(ValueError, match="Duplicate evidence ID"):
        pipeline.run(context, ["paper-a", "paper-b"])

    assert provider.calls == 0


def test_pipeline_rejects_invalid_provider_output_type():
    provider = FakeComparisonProvider({"document_ids": ["paper-a", "paper-b"]})

    with pytest.raises(TypeError, match="PaperComparisonDraft"):
        PaperComparisonPipeline(provider).run(
            make_context(),
            ["paper-a", "paper-b"],
        )


def test_pipeline_preserves_insufficient_evidence_dimensions():
    draft = PaperComparisonDraft(
        document_ids=["paper-a", "paper-b"],
        insufficient_evidence_dimensions=["results", "dataset"],
    )

    provider = FakeComparisonProvider(draft)
    pipeline = PaperComparisonPipeline(provider)

    result = pipeline.run(
        make_context(),
        ["paper-a", "paper-b"],
    )

    assert result.observations == []
    assert result.insufficient_evidence_dimensions == [
        "results",
        "dataset",
    ]
