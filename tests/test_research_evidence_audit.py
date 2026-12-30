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


def test_audit_warns_when_observation_cites_conflicting_model_scales():
    large_model_citation = ResolvedCitation(
        evidence_id="E4",
        document_id="paper-a",
        document_name="paper-a.pdf",
        page_number=15,
        section_title="Experimental Setup",
        chunk_id="chunk-large",
        text=(
            "The Longformer-large model was trained using "
            "32GB V100 GPUs and submitted to the leaderboard."
        ),
    )
    small_model_citation = ResolvedCitation(
        evidence_id="E12",
        document_id="paper-a",
        document_name="paper-a.pdf",
        page_number=6,
        section_title="Ablation Study",
        chunk_id="chunk-small",
        text=(
            "Each configuration was trained for 150K steps "
            "with a small model on text8."
        ),
    )
    observation = ComparisonObservation(
        dimension="experimental_setup",
        observation=(
            "The experimental setup used 32GB V100 GPUs and "
            "trained for 150K steps."
        ),
        observation_type="reported_fact",
        comparison_scope="single_paper",
        citations=[large_model_citation, small_model_citation],
    )
    comparison = PaperComparison(
        document_ids=["paper-a", "paper-b"],
        observations=[observation],
    )

    report = audit_comparison(comparison)

    findings = [
        finding
        for finding in report.findings
        if finding.flag_code == "potential_cross_experiment_merge"
    ]
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].evidence_id == "E12"
    assert "E4" in findings[0].message
    assert report.status == "review_required"
    assert report.semantic_support == "not_verified"


def test_audit_does_not_flag_citations_with_matching_model_scale():
    citations = [
        ResolvedCitation(
            evidence_id="E1",
            document_id="paper-a",
            document_name="paper-a.pdf",
            page_number=3,
            section_title="Methodology",
            chunk_id="chunk-a",
            text="The Longformer-large model uses global attention.",
        ),
        ResolvedCitation(
            evidence_id="E2",
            document_id="paper-a",
            document_name="paper-a.pdf",
            page_number=4,
            section_title="Experimental Setup",
            chunk_id="chunk-b",
            text="The Longformer-large model was evaluated on the task.",
        ),
    ]
    observation = ComparisonObservation(
        dimension="experimental_setup",
        observation="The Longformer-large model was evaluated.",
        observation_type="reported_fact",
        comparison_scope="single_paper",
        citations=citations,
    )
    comparison = PaperComparison(
        document_ids=["paper-a", "paper-b"],
        observations=[observation],
    )

    report = audit_comparison(comparison)

    assert not any(
        finding.flag_code == "potential_cross_experiment_merge"
        for finding in report.findings
    )
