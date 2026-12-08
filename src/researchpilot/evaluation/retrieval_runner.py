"""Evaluate research-passage retrieval against a labelled benchmark."""

from collections.abc import Sequence
from statistics import mean, median
from time import perf_counter
from typing import Protocol

from researchpilot.evaluation.metrics import (
    mean_reciprocal_rank,
    recall_at_k,
)


class RetrieverProtocol(Protocol):
    """Minimal interface required by the evaluation runner."""

    def retrieve(self, question: str, top_k: int = 5, document_ids: Sequence[str] | None = None) -> list:
        ...


def evaluate_dataset(
    retriever: RetrieverProtocol,
    queries: Sequence[dict],
    top_k: int = 5,
    document_ids: Sequence[str] | None = None,
) -> dict:
    """Evaluate retrieval rankings against manually labelled relevant chunks."""

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if document_ids is not None and (
        not document_ids
        or any(not isinstance(item, str) or not item.strip() for item in document_ids)
        or len(document_ids) != len(set(document_ids))
    ):
        raise ValueError("document_ids must contain unique, non-empty strings")
    if not queries:
        raise ValueError("At least one benchmark query is required")

    rankings: list[list[str]] = []
    relevant_sets: list[set[str]] = []
    query_results: list[dict] = []
    latencies: list[float] = []

    for query in queries:
        query_id = query.get("query_id", query.get("id"))
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("Each query must have a non-empty id or query_id")
        question = query["question"]
        relevant_ids = set(query["relevant_chunk_ids"])

        if not relevant_ids:
            raise ValueError(f"{query_id} has no relevant chunk IDs")

        started = perf_counter()
        if document_ids is None:
            retrieved = retriever.retrieve(question, top_k=top_k)
        else:
            retrieved = retriever.retrieve(
                question, top_k=top_k, document_ids=document_ids
            )
        latency_ms = (perf_counter() - started) * 1000

        retrieved_ids = [item.chunk_id for item in retrieved]
        rankings.append(retrieved_ids)
        relevant_sets.append(relevant_ids)
        latencies.append(latency_ms)

        query_results.append(
            {
                "query_id": query_id,
                "question": question,
                "relevant_chunk_count": len(relevant_ids),
                "retrieved_chunk_ids": retrieved_ids,
                "retrieved_pages": [
                    item.page_number for item in retrieved
                ],
                "recall_at_1": recall_at_k(
                    retrieved_ids, relevant_ids, 1
                ),
                "recall_at_3": recall_at_k(
                    retrieved_ids, relevant_ids, 3
                ),
                "recall_at_5": recall_at_k(
                    retrieved_ids, relevant_ids, 5
                ),
                "latency_ms": round(latency_ms, 3),
            }
        )

    return {
        "query_count": len(queries),
        "top_k": top_k,
        "metrics": {
            "recall_at_1": mean(
                result["recall_at_1"] for result in query_results
            ),
            "recall_at_3": mean(
                result["recall_at_3"] for result in query_results
            ),
            "recall_at_5": mean(
                result["recall_at_5"] for result in query_results
            ),
            "mean_reciprocal_rank": mean_reciprocal_rank(
                rankings, relevant_sets
            ),
            "average_query_latency_ms": mean(latencies),
            "median_query_latency_ms": median(latencies),
        },
        "query_results": query_results,
    }
