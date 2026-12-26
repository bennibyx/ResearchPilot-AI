"""Persistence helpers for semantic verification reports."""

from pathlib import Path

from researchpilot.research.semantic_verification import (
    SemanticVerificationReport,
)


def load_semantic_verification_report(
    path: str | Path,
) -> SemanticVerificationReport:
    """Load and validate a saved semantic verification report."""

    report_path = Path(path)

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Semantic verification report not found: {report_path}"
        )

    return SemanticVerificationReport.model_validate_json(
        report_path.read_text(encoding="utf-8")
    )


def save_semantic_verification_report(
    path: str | Path,
    report: SemanticVerificationReport,
) -> Path:
    """Save a semantic verification report without overwriting existing files."""

    if not isinstance(report, SemanticVerificationReport):
        raise TypeError(
            "report must be a SemanticVerificationReport"
        )

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serialized = (
        report.model_dump_json(indent=2)
        + "\n"
    )

    with output_path.open("x", encoding="utf-8") as file:
        file.write(serialized)

    return output_path
