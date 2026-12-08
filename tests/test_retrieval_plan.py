"""Tests for dimension-specific research retrieval queries."""

from dataclasses import FrozenInstanceError

import pytest

from researchpilot.research.models import REQUIRED_COMPARISON_DIMENSIONS
from researchpilot.research.retrieval_plan import (
    DIMENSION_QUERY_TEMPLATES,
    DimensionQuery,
    build_dimension_queries,
)


def test_build_dimension_queries_returns_all_required_dimensions():
    queries = build_dimension_queries()

    assert len(queries) == len(REQUIRED_COMPARISON_DIMENSIONS)
    assert {item.dimension for item in queries} == (
        REQUIRED_COMPARISON_DIMENSIONS
    )


def test_every_dimension_has_one_nonempty_query():
    queries = build_dimension_queries()

    assert all(isinstance(item, DimensionQuery) for item in queries)
    assert all(item.query.strip() for item in queries)


def test_query_dimensions_are_unique():
    queries = build_dimension_queries()
    dimensions = [item.dimension for item in queries]

    assert len(dimensions) == len(set(dimensions))


def test_query_templates_match_required_dimensions():
    assert set(DIMENSION_QUERY_TEMPLATES) == (
        REQUIRED_COMPARISON_DIMENSIONS
    )


def test_query_plan_is_deterministic():
    first = build_dimension_queries()
    second = build_dimension_queries()

    assert first == second


def test_dimension_query_is_immutable():
    query = DimensionQuery(
        dimension="methodology",
        query="Find the proposed architecture.",
    )

    with pytest.raises(FrozenInstanceError):
        query.query = "Changed query"


def test_missing_query_template_is_rejected(monkeypatch):
    monkeypatch.setitem(
        DIMENSION_QUERY_TEMPLATES,
        "methodology",
        None,
    )

    with pytest.raises(RuntimeError, match="must match"):
        build_dimension_queries()
