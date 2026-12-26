"""Build and persist human-reviewed comparison evaluation reports."""

import json

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from researchpilot.evaluation.comparison_metrics import (
    ComparisonEvaluationMetrics,
    evaluate_comparison_files,
)


METRIC_DEFINITIONS = {
    "review_coverage": (
        "Reviewed observations divided by total observations."
    ),
    "supported_rate": (
        "Fully supported verdicts divided by evaluable verdicts. "
        "Partially supported and insufficient-evidence verdicts "
        "are excluded from this denominator."
    ),
    "partially_supported_rate": (
        "Partially supported verdicts divided by evaluable verdicts."
    ),
    "unsupported_rate": (
        "Unsupported verdicts divided by evaluable verdicts."
    ),
    "insufficient_evidence_rate": (
        "Insufficient-evidence verdicts divided by all reviewed verdicts."
    ),
}


class ComparisonEvaluationReport(BaseModel):
    """Reproducible report of human-reviewed comparison evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_version: Literal["1.0"] = "1.0"
    comparison_source: str
    review_source: str
    complete_review_required: bool
    metrics: ComparisonEvaluationMetrics
    metric_definitions: dict[str, str]


def build_comparison_evaluation_report(
    comparison_path: str | Path,
    review_path: str | Path,
    *,
    require_complete: bool = False,
) -> ComparisonEvaluationReport:
    """Build a report after validating comparison and review provenance."""

    if type(require_complete) is not bool:
        raise TypeError("require_complete must be a boolean")

    comparison_path = Path(comparison_path)
    review_path = Path(review_path)

    metrics = evaluate_comparison_files(
        comparison_path,
        review_path,
        require_complete=require_complete,
    )

    return ComparisonEvaluationReport(
        comparison_source=comparison_path.as_posix(),
        review_source=review_path.as_posix(),
        complete_review_required=require_complete,
        metrics=metrics,
        metric_definitions=METRIC_DEFINITIONS,
    )


def save_comparison_evaluation_report(
    path: str | Path,
    report: ComparisonEvaluationReport,
) -> Path:
    """Save a validated evaluation report without overwriting existing data."""

    if not isinstance(report, ComparisonEvaluationReport):
        raise TypeError(
            "report must be a ComparisonEvaluationReport"
        )

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serialized = (
        json.dumps(
            report.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )

    with output_path.open("x", encoding="utf-8") as file:
        file.write(serialized)

    return output_path
