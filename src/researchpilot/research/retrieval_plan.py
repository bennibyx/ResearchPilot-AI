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
        "Identify the specific research problem, scientific motivation, "
        "research gap, objective, and contributions that the authors state "
        "in the abstract and introduction. Retrieve passages explaining "
        "why the research was undertaken and what the paper aims to solve "
        "or contribute. Prefer the abstract and introduction. Do not treat "
        "the title, author affiliations, copyright notices, acknowledgements, "
        "bibliography, cited prior work, or experimental results as evidence "
        "of the authors' own research objective."
    ),

    "methodology": (
        "Identify the method proposed or adopted by the authors in this paper. "
        "Retrieve passages describing the model architecture, algorithm, "
        "theoretical formulation, components, mechanisms, and how the "
        "approach works. Prefer methodology, model, architecture, and "
        "approach sections. Distinguish the paper's own method from methods "
        "merely mentioned in related work or references. Do not substitute "
        "experimental settings, dataset descriptions, results, or general "
        "background for a description of the actual method."
    ),

    "dataset": (
        "Identify the exact datasets and benchmarks actually used by the "
        "authors in their experiments. Retrieve passages naming each dataset, "
        "its purpose, task, data split, training or evaluation role, and "
        "relevant dataset statistics when explicitly reported. Prefer "
        "experimental setup, datasets, evaluation, and appendix sections. "
        "Distinguish datasets used in this paper from datasets mentioned "
        "only in related work, citations, examples, or background. Never "
        "infer a dataset from a cited paper or an unrelated benchmark."
    ),

    "experimental_setup": (
        "Identify how the authors actually conducted their experiments. "
        "Retrieve explicit details about training procedures, model "
        "configurations, hyperparameters, optimization, hardware, "
        "preprocessing, data splits, baselines, and evaluation protocols. "
        "Prefer experimental setup, implementation details, training, "
        "and appendix sections. Preserve exact reported configurations "
        "and numerical values. Do not confuse proposed methodology with "
        "the settings used to evaluate it, and do not infer missing settings."
    ),

    "evaluation_metric": (
        "Identify the evaluation metrics actually used or formally defined "
        "by the authors. Retrieve metric names, definitions, formulas, "
        "interpretations, and the specific task, dataset, or split to which "
        "each metric applies. Prefer evaluation methodology and experimental "
        "sections. Distinguish evaluation metrics from datasets, loss "
        "functions, optimization objectives, and reported result values. "
        "Do not treat metrics mentioned only in related work or references "
        "as metrics used in this paper."
    ),

    "results": (
        "Identify the experimental findings and quantitative or qualitative "
        "results reported by the authors. Retrieve tables, figures, "
        "comparisons with baselines, ablation findings, and explicit "
        "interpretations of experimental outcomes. Preserve exact numerical "
        "values and their associated metric, dataset, task, split, and model "
        "configuration. Prefer results, experiments, evaluation, and "
        "ablation sections. Do not mistake expected performance, background "
        "claims, or results from cited studies for results produced by "
        "this paper."
    ),

    "limitations": (
        "Identify limitations, weaknesses, assumptions, constraints, "
        "failure cases, computational costs, and unresolved problems "
        "explicitly acknowledged by the authors about their own work. "
        "Prefer discussion, limitations, conclusion, and future-work "
        "sections. Distinguish explicit author acknowledgements from "
        "limitations inferred by a reviewer. Do not mistake generic "
        "future directions, unrelated implementation details, limitations "
        "of cited prior work, or bibliography content for author-stated "
        "limitations. If no explicit limitation is found, do not invent one."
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
