"""Build and persist AI–human semantic agreement evaluation reports."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from researchpilot.evaluation.comparison_runner import (
    load_comparison_evaluation_dataset,
)
from researchpilot.evaluation.semantic_agreement import (
    build_semantic_agreement_dataset,
)
from researchpilot.evaluation.semantic_agreement_metrics import (
    SemanticAgreementMetrics,
    evaluate_semantic_agreement,
)
from researchpilot.research.evidence_review_io import (
    load_comparison_report,
)
from researchpilot.research.semantic_verification_io import (
    load_semantic_verification_report,
)


SEMANTIC_AGREEMENT_METRIC_DEFINITIONS = {
    "agreement_rate": (
        "Exact AI–human verdict matches divided by all compared observations. "
        "Unreviewed observations are excluded."
    ),
    "agreement_count": (
        "Number of observations for which the AI and human verdicts match."
    ),
    "disagreement_count": (
        "Number of observations for which the AI and human verdicts differ."
    ),
    "confusion_matrix": (
        "Human verdicts form rows and semantic verifier verdicts form columns. "
        "Each cell counts observations with that verdict combination."
    ),
    "human_verdict_counts": (
        "Distribution of human verdicts among compared observations."
    ),
    "semantic_verdict_counts": (
        "Distribution of semantic verifier verdicts among compared observations."
    ),
    "verification_error_observations": (
        "Number of observations whose semantic verification ended with an execution error. "
        "These are excluded from agreement metrics and may also be unreviewed."
    ),
}


class SemanticAgreementReport(BaseModel):
    """Reproducible report comparing semantic verifier and human verdicts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_version: Literal["1.0"] = "1.0"

    comparison_source: str = Field(min_length=1)
    review_source: str = Field(min_length=1)
    semantic_verification_source: str = Field(min_length=1)

    complete_review_required: bool

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)

    metrics: SemanticAgreementMetrics
    metric_definitions: dict[str, str]


def build_semantic_agreement_report(
    comparison_path: str | Path,
    review_path: str | Path,
    semantic_verification_path: str | Path,
    *,
    require_complete: bool = False,
) -> SemanticAgreementReport:
    """Build an agreement report after validating all source provenance."""

    if type(require_complete) is not bool:
        raise TypeError("require_complete must be a boolean")

    comparison_path = Path(comparison_path)
    review_path = Path(review_path)
    semantic_verification_path = Path(semantic_verification_path)

    comparison = load_comparison_report(comparison_path)

    human_dataset = load_comparison_evaluation_dataset(
        comparison_path,
        review_path,
        require_complete=require_complete,
    )

    semantic_report = load_semantic_verification_report(
        semantic_verification_path
    )

    agreement_dataset = build_semantic_agreement_dataset(
        comparison,
        human_dataset,
        semantic_report,
    )

    metrics = evaluate_semantic_agreement(agreement_dataset)

    return SemanticAgreementReport(
        comparison_source=comparison_path.as_posix(),
        review_source=review_path.as_posix(),
        semantic_verification_source=semantic_verification_path.as_posix(),
        complete_review_required=require_complete,
        provider=agreement_dataset.provider,
        model=agreement_dataset.model,
        metrics=metrics,
        metric_definitions=SEMANTIC_AGREEMENT_METRIC_DEFINITIONS,
    )


def save_semantic_agreement_report(
    path: str | Path,
    report: SemanticAgreementReport,
) -> Path:
    """Save an agreement report without overwriting an existing file."""

    if not isinstance(report, SemanticAgreementReport):
        raise TypeError(
            "report must be a SemanticAgreementReport"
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
