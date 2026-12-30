"""Deterministic verification of structured numerical research claims."""

from researchpilot.evaluation.numerical.models import (
    NumericalComparisonClaim,
    NumericalEvidenceValue,
    NumericalVerificationResult,
)


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _matching_context(
    evidence: NumericalEvidenceValue,
    claim: NumericalComparisonClaim,
) -> bool:
    return (
        _normalize(evidence.dataset) == _normalize(claim.dataset)
        and _normalize(evidence.metric) == _normalize(claim.metric)
        and _normalize(evidence.evaluation_split)
        == _normalize(claim.evaluation_split)
        and _normalize(evidence.unit) == _normalize(claim.unit)
    )


def _result(
    outcome: str,
    explanation: str,
    subject: NumericalEvidenceValue | None = None,
    object_value: NumericalEvidenceValue | None = None,
) -> NumericalVerificationResult:
    items = [
        item for item in (subject, object_value)
        if item is not None
    ]

    return NumericalVerificationResult(
        outcome=outcome,
        explanation=explanation,
        subject_value=subject.value if subject else None,
        object_value=object_value.value if object_value else None,
        evidence_ids=[item.evidence_id for item in items],
        document_ids=[item.document_id for item in items],
        page_numbers=[item.page_number for item in items],
    )


def verify_numerical_comparison(
    claim: NumericalComparisonClaim,
    evidence: list[NumericalEvidenceValue],
) -> NumericalVerificationResult:
    """Verify structured numerical claims against source-linked values."""

    if not isinstance(claim, NumericalComparisonClaim):
        raise TypeError("claim must be a NumericalComparisonClaim")

    if not isinstance(evidence, list):
        raise TypeError("evidence must be a list")

    if any(
        not isinstance(item, NumericalEvidenceValue)
        for item in evidence
    ):
        raise TypeError(
            "Every evidence item must be a NumericalEvidenceValue"
        )

    source_cells = [
        (
            item.document_id,
            item.table_id,
            item.row_index,
            item.column_index,
        )
        for item in evidence
    ]
    if len(source_cells) != len(set(source_cells)):
        return _result(
            "insufficient_evidence",
            "The evidence bundle contains duplicate references to a "
            "physical source table cell.",
        )

    evidence_ids = [item.evidence_id for item in evidence]
    if len(evidence_ids) != len(set(evidence_ids)):
        return _result(
            "insufficient_evidence",
            "The evidence bundle contains duplicate evidence IDs.",
        )

    subject_all = [
        item for item in evidence
        if _normalize(item.model) == _normalize(claim.subject_model)
    ]
    object_all = [
        item for item in evidence
        if _normalize(item.model) == _normalize(claim.object_model)
    ]

    if not subject_all or not object_all:
        return _result(
            "insufficient_evidence",
            "Evidence for one or both requested models is missing.",
        )

    subject = [
        item for item in subject_all
        if _matching_context(item, claim)
    ]
    object_values = [
        item for item in object_all
        if _matching_context(item, claim)
    ]

    if not subject or not object_values:
        return _result(
            "context_mismatch",
            "Evidence exists for the requested models, but the dataset, "
            "metric, evaluation split or unit does not match the claim.",
        )

    if len(subject) != 1 or len(object_values) != 1:
        return _result(
            "insufficient_evidence",
            "Multiple matching values exist for at least one model. "
            "The comparison is ambiguous.",
        )

    subject_item = subject[0]
    object_item = object_values[0]

    if subject_item.evidence_id == object_item.evidence_id:
        return _result(
            "insufficient_evidence",
            "Both model values share the same evidence ID. "
            "Distinct evidence references are required for comparison.",
        )

    subject_cell = (
        subject_item.document_id,
        subject_item.table_id,
        subject_item.row_index,
        subject_item.column_index,
    )
    object_cell = (
        object_item.document_id,
        object_item.table_id,
        object_item.row_index,
        object_item.column_index,
    )

    if subject_cell == object_cell:
        return _result(
            "insufficient_evidence",
            "Both model values refer to the same source table cell. "
            "Independent source cells are required for comparison.",
        )

    left = subject_item.value
    right = object_item.value

    if claim.relation == "greater_than":
        supported = left > right
    elif claim.relation == "less_than":
        supported = left < right
    else:
        supported = left == right

    return _result(
        "supported" if supported else "contradicted",
        (
            f"{claim.subject_model} has value {left}; "
            f"{claim.object_model} has value {right}. "
            f"The requested relation is "
            f"{'satisfied' if supported else 'not satisfied'}."
        ),
        subject_item,
        object_item,
    )
