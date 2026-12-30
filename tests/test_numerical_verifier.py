from decimal import Decimal

import pytest

from researchpilot.evaluation.numerical.models import (
    NumericalComparisonClaim,
    NumericalEvidenceValue,
)
from researchpilot.evaluation.numerical.verifier import (
    verify_numerical_comparison,
)


def make_evidence(
    *,
    model="Longformer-base",
    value="75.0",
    document_id="paper-a",
    evidence_id="E1",
    dataset="WikiHop",
    metric="accuracy",
    evaluation_split="development",
    unit="score",
    row_index=None,
):
    return NumericalEvidenceValue(
        document_id=document_id,
        evidence_id=evidence_id,
        chunk_id=f"chunk-{evidence_id}",
        page_number=8,
        dataset=dataset,
        model=model,
        metric=metric,
        evaluation_split=evaluation_split,
        value=Decimal(value),
        unit=unit,
        table_id=f"{document_id}:page-8:table-0",
        table_bbox=(70.0, 60.0, 300.0, 180.0),
        cell_bbox=(200.0, 90.0, 240.0, 110.0),
        row_index=(
            row_index
            if row_index is not None
            else (1 if model == "Longformer-base" else 2)
        ),
        column_index=1,
        table_confidence=0.95,
        source_text=value,
        source_metric_label=metric,
        caption_text="Comparison results on the development set.",
    )


def make_claim(
    *,
    relation="greater_than",
    dataset="WikiHop",
    metric="accuracy",
    evaluation_split="development",
    unit="score",
):
    return NumericalComparisonClaim(
        subject_model="Longformer-base",
        relation=relation,
        object_model="RoBERTa-base",
        dataset=dataset,
        metric=metric,
        evaluation_split=evaluation_split,
        unit=unit,
    )


def test_supports_greater_than_across_two_papers():
    claim = make_claim()
    evidence = [
        make_evidence(),
        make_evidence(
            model="RoBERTa-base",
            value="72.4",
            document_id="paper-b",
            evidence_id="E2",
        ),
    ]

    result = verify_numerical_comparison(claim, evidence)

    assert result.outcome == "supported"
    assert result.subject_value == Decimal("75.0")
    assert result.object_value == Decimal("72.4")
    assert result.evidence_ids == ("E1", "E2")
    assert result.document_ids == ("paper-a", "paper-b")
    assert result.page_numbers == (8, 8)


def test_contradicts_greater_than_when_subject_is_lower():
    claim = make_claim()
    evidence = [
        make_evidence(value="72.0"),
        make_evidence(
            model="RoBERTa-base",
            value="75.0",
            evidence_id="E2",
        ),
    ]

    result = verify_numerical_comparison(claim, evidence)

    assert result.outcome == "contradicted"


def test_equal_values_contradict_strict_greater_than():
    claim = make_claim()
    evidence = [
        make_evidence(value="75.0"),
        make_evidence(
            model="RoBERTa-base",
            value="75.0",
            evidence_id="E2",
        ),
    ]

    result = verify_numerical_comparison(claim, evidence)

    assert result.outcome == "contradicted"


def test_supports_less_than():
    claim = make_claim(relation="less_than")
    evidence = [
        make_evidence(value="70.0"),
        make_evidence(
            model="RoBERTa-base",
            value="75.0",
            evidence_id="E2",
        ),
    ]

    result = verify_numerical_comparison(claim, evidence)

    assert result.outcome == "supported"


def test_supports_equality():
    claim = make_claim(relation="equal_to")
    evidence = [
        make_evidence(value="75.0"),
        make_evidence(
            model="RoBERTa-base",
            value="75.0",
            evidence_id="E2",
        ),
    ]

    result = verify_numerical_comparison(claim, evidence)

    assert result.outcome == "supported"


def test_returns_insufficient_when_model_evidence_is_missing():
    result = verify_numerical_comparison(
        make_claim(),
        [make_evidence()],
    )

    assert result.outcome == "insufficient_evidence"


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset", "TriviaQA"),
        ("metric", "F1"),
        ("evaluation_split", "test"),
        ("unit", "percentage"),
    ],
)
def test_detects_context_mismatch(field, value):
    evidence = [
        make_evidence(),
        make_evidence(
            model="RoBERTa-base",
            value="72.4",
            evidence_id="E2",
        ),
    ]

    claim = make_claim(**{field: value})

    result = verify_numerical_comparison(claim, evidence)

    assert result.outcome == "context_mismatch"


def test_rejects_ambiguous_values_for_same_model():
    evidence = [
        make_evidence(value="75.0", evidence_id="E1"),
        make_evidence(value="76.0", evidence_id="E3"),
        make_evidence(
            model="RoBERTa-base",
            value="72.4",
            evidence_id="E2",
        ),
    ]

    result = verify_numerical_comparison(make_claim(), evidence)

    assert result.outcome == "insufficient_evidence"


def test_rejects_invalid_claim_type():
    with pytest.raises(TypeError):
        verify_numerical_comparison("invalid", [])


def test_rejects_invalid_evidence_container():
    with pytest.raises(TypeError):
        verify_numerical_comparison(make_claim(), "invalid")


def test_rejects_invalid_evidence_item():
    with pytest.raises(TypeError):
        verify_numerical_comparison(make_claim(), ["invalid"])

def test_rejects_comparison_using_same_source_cell():
    subject = make_evidence(
        model="Longformer-base",
        value="75.0",
        document_id="paper-a",
        evidence_id="E1",
    )

    object_value = subject.model_copy(
        update={
            "model": "RoBERTa-base",
            "value": Decimal("72.4"),
            "source_text": "72.4",
        }
    )

    result = verify_numerical_comparison(
        make_claim(),
        [subject, object_value],
    )

    assert result.outcome == "insufficient_evidence"

def test_rejects_duplicate_evidence_ids_for_different_source_cells():
    evidence = [
        make_evidence(
            model="Longformer-base",
            value="75.0",
            evidence_id="E1",
        ),
        make_evidence(
            model="RoBERTa-base",
            value="72.4",
            evidence_id="E1",
        ),
    ]

    result = verify_numerical_comparison(make_claim(), evidence)

    assert result.outcome == "insufficient_evidence"

def test_rejects_duplicate_source_cells_in_evidence_bundle():
    evidence = [
        make_evidence(),
        make_evidence(
            model="RoBERTa-base",
            value="72.4",
            document_id="paper-b",
            evidence_id="E2",
        ),
        make_evidence(
            model="Unrelated-model",
            value="80.0",
            evidence_id="E3",
            row_index=1,
        ),
    ]

    result = verify_numerical_comparison(make_claim(), evidence)

    assert result.outcome == "insufficient_evidence"

def test_verification_result_provenance_is_immutable():
    result = verify_numerical_comparison(
        make_claim(),
        [
            make_evidence(),
            make_evidence(
                model="RoBERTa-base",
                value="72.4",
                document_id="paper-b",
                evidence_id="E2",
            ),
        ],
    )

    assert isinstance(result.evidence_ids, tuple)
    assert isinstance(result.document_ids, tuple)
    assert isinstance(result.page_numbers, tuple)

    with pytest.raises(AttributeError):
        result.evidence_ids.append("E3")

def test_accepts_cell_bbox_inside_table_bbox():
    evidence = make_evidence()
    assert evidence.cell_bbox == (200.0, 90.0, 240.0, 110.0)


def test_accepts_cell_bbox_within_one_point_tolerance():
    data = make_evidence().model_dump()
    data["cell_bbox"] = (69.5, 59.5, 300.5, 180.5)

    evidence = NumericalEvidenceValue(**data)

    assert evidence.cell_bbox == (69.5, 59.5, 300.5, 180.5)


def test_rejects_cell_bbox_outside_table_bbox():
    data = make_evidence().model_dump()
    data["cell_bbox"] = (68.0, 90.0, 240.0, 110.0)

    with pytest.raises(ValueError, match="within table bounding box"):
        NumericalEvidenceValue(**data)
