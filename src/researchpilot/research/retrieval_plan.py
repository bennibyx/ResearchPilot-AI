"""Dimension-specific retrieval queries for scientific paper comparison."""

from dataclasses import dataclass

from researchpilot.research.models import (
    REQUIRED_COMPARISON_DIMENSIONS,
    ComparisonDimension,
)


@dataclass(frozen=True)
class DimensionQuery:
    """A retrieval query associated with one comparison dimension."""

    dimension: ComparisonDimension
    query: str


DIMENSION_QUERY_TEMPLATES: dict[str, str] = {
    "research_objective": (
        "What research problem, motivation, aim, or contribution do "
        "the authors explicitly state in the abstract and introduction? "
        "Find the paper's own research objective, not its experimental results."
    ),
    "methodology": (
        "What proposed model, architecture, algorithm, or scientific "
        "method do the authors introduce? Find the central mechanism "
        "and how the proposed approach works."
    ),
    "dataset": (
        "Which datasets and benchmarks do the authors actually use "
        "in their experiments? Identify training, validation, development, "
        "and test datasets and the task associated with each."
    ),
    "experimental_setup": (
        "How do the authors conduct their experiments? Find training "
        "procedures, model configurations, hyperparameters, hardware, "
        "data splits, and evaluation protocols."
    ),
    "evaluation_metric": (
        "Which evaluation metrics do the authors define or use? "
        "Find metric definitions and associate each metric with its "
        "specific task or dataset."
    ),
    "results": (
        "What experimental results do the authors report? Find measured "
        "values and their associated task, dataset, split, model "
        "configuration, and evaluation metric."
    ),
    "limitations": (
        "What limitations, weaknesses, caveats, constraints, or "
        "computational costs do the authors explicitly acknowledge? "
        "Distinguish author-stated limitations from future work and "
        "unrelated implementation details."
    ),
}


def build_dimension_queries() -> list[DimensionQuery]:
    """Return one focused retrieval query for every required dimension."""

    if (
        set(DIMENSION_QUERY_TEMPLATES) != REQUIRED_COMPARISON_DIMENSIONS
        or any(
            not isinstance(query, str) or not query.strip()
            for query in DIMENSION_QUERY_TEMPLATES.values()
        )
    ):
        raise RuntimeError(
            "Retrieval query templates must match the required "
            "comparison dimensions exactly and contain non-empty queries."
        )

    return [
        DimensionQuery(
            dimension=dimension,
            query=DIMENSION_QUERY_TEMPLATES[dimension],
        )
        for dimension in sorted(REQUIRED_COMPARISON_DIMENSIONS)
    ]
