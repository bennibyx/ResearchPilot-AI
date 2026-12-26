"""Persistence helpers for comparison reports and human evidence reviews."""

import json
from pathlib import Path

from researchpilot.research.evidence_review import EvidenceReviewReport
from researchpilot.research.models import PaperComparison


def load_comparison_report(
    path: str | Path,
) -> PaperComparison:
    """Load and validate the comparison section of a saved JSON report."""

    report_path = Path(path)

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Comparison report not found: {report_path}"
        )

    with report_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Comparison report must contain a JSON object")

    comparison_data = data.get("comparison")

    if not isinstance(comparison_data, dict):
        raise ValueError(
            "Report must contain a valid comparison object"
        )

    return PaperComparison.model_validate(comparison_data)


def save_evidence_review_report(
    path: str | Path,
    report: EvidenceReviewReport,
) -> Path:
    """Save a human review report without overwriting an existing file."""

    if not isinstance(report, EvidenceReviewReport):
        raise TypeError(
            "report must be an EvidenceReviewReport"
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
