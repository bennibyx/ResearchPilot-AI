"""Tests for deterministic research evidence auditing."""

import pytest

from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.research.evidence_audit import audit_comparison
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
)


def make_citation(
    *,
    section_title="Methodology",
    text="The model uses an attention mechanism.",
):
    return ResolvedCitation(
        evidence_id="E1",
        document_id="paper-a",
        document_name="paper-a.pdf",
        page_number=3,
        section_title=section_title,
        chunk_id="chunk-a",
        text=text,
    )


def make_comparison(
    *,
    dimension="methodology",
    citation=None,
):
    observation = ComparisonObservation(
        dimension=dimension,
        observation="The paper describes its research approach.",
        observation_type="reported_fact",
        comparison_scope="single_paper",
        citations=[citation or make_citation()],
    )

    return PaperComparison(
        document_ids=["paper-a", "paper-b"],
        observations=[observation],
    )


def test_audit_flags_reference_section_citation():
    comparison = make_comparison(
        citation=make_citation(
            section_title="References",
            text="A cited research paper.",
        )
    )

    report = audit_comparison(comparison)

    assert report.status == "review_required"
    assert report.finding_count == 1
    assert report.findings[0].flag_code == (
        "reference_section_citation"
    )


def test_audit_flags_empty_evidence_text():
    comparison = make_comparison(
        citation=make_citation(text="   ")
    )

    report = audit_comparison(comparison)

    assert report.status == "review_required"
    assert any(
        finding.flag_code == "empty_evidence_text"
        and finding.severity == "error"
        for finding in report.findings
    )


def test_audit_flags_limitations_without_explicit_signal():
    comparison = make_comparison(
        dimension="limitations",
        citation=make_citation(
            section_title="Experimental Results",
            text="The model was trained on eight GPUs.",
        ),
    )

    report = audit_comparison(comparison)

    assert any(
        finding.flag_code == "limitation_signal_not_found"
        for finding in report.findings
    )


def test_audit_accepts_explicit_limitation_language():
    comparison = make_comparison(
        dimension="limitations",
        citation=make_citation(
            section_title="Limitations",
            text="One limitation is the restricted training dataset.",
        ),
    )

    report = audit_comparison(comparison)

    assert report.finding_count == 0
    assert report.status == "no_heuristic_flags"


def test_no_flags_does_not_mean_semantic_support_verified():
    comparison = make_comparison()

    report = audit_comparison(comparison)

    assert report.status == "no_heuristic_flags"
    assert report.semantic_support == "not_verified"


def test_audit_rejects_wrong_input_type():
    with pytest.raises(TypeError, match="PaperComparison"):
        audit_comparison({"observations": []})


def test_audit_flags_numbered_reference_section_heading():
    comparison = make_comparison(
        citation=make_citation(
            section_title="10 References",
            text="A cited research paper.",
        )
    )

    report = audit_comparison(comparison)

    assert any(
        finding.flag_code == "reference_section_citation"
        for finding in report.findings
    )
