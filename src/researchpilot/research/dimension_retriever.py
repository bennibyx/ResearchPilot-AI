"""Dimension-aware retrieval for multi-paper research comparison."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from researchpilot.research.models import ComparisonDimension
from researchpilot.research.retrieval_plan import build_dimension_queries
from researchpilot.retrieval.vector_store import RetrievedChunk
from researchpilot.retrieval.section_metadata import (
    is_excluded_dimension_section,
)


class HybridRetrieverProtocol(Protocol):
    """Interface required from the hybrid retriever."""

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        ...


@dataclass(frozen=True)
class DimensionRetrievalMatch:
    """Record that a query retrieved a particular passage."""

    dimension: ComparisonDimension
    query: str
    rank: int


@dataclass(frozen=True)
class RetrievedCandidate:
    """A unique passage and all dimensions that retrieved it."""

    chunk: RetrievedChunk
    matches: tuple[DimensionRetrievalMatch, ...]


@dataclass(frozen=True)
class DimensionAwareRetrievalResult:
    """Ordered retrieval candidates with their provenance."""

    document_ids: tuple[str, ...]
    candidates: tuple[RetrievedCandidate, ...]

    @property
    def chunks(self) -> list[RetrievedChunk]:
        """Return candidates in their intended context-selection order."""
        return [candidate.chunk for candidate in self.candidates]


class DimensionAwareEvidenceRetriever:
    """Retrieve and fairly interleave evidence across papers and dimensions."""

    def __init__(
        self,
        hybrid_retriever: HybridRetrieverProtocol,
        *,
        top_k_per_dimension: int = 3,
        candidate_multiplier: int = 3,
        max_candidate_multiplier: int = 6,
    ) -> None:
        if type(top_k_per_dimension) is not int or top_k_per_dimension <= 0:
            raise ValueError(
                "top_k_per_dimension must be a positive integer"
            )

        if type(candidate_multiplier) is not int or candidate_multiplier <= 0:
            raise ValueError(
                "candidate_multiplier must be a positive integer"
            )

        if (
            type(max_candidate_multiplier) is not int
            or max_candidate_multiplier < candidate_multiplier
        ):
            raise ValueError(
                "max_candidate_multiplier must be an integer greater than "
                "or equal to candidate_multiplier"
            )

        self.hybrid_retriever = hybrid_retriever
        self.top_k_per_dimension = top_k_per_dimension
        self.candidate_multiplier = candidate_multiplier
        self.max_candidate_multiplier = max_candidate_multiplier

    @staticmethod
    def _is_title_page_metadata(chunk: RetrievedChunk) -> bool:
        """Detect obvious copyright and author metadata on a title page."""
        if chunk.page_number != 1:
            return False

        passage = chunk.text.casefold()
        has_copyright = (
            "hereby grants permission" in passage
            or "all rights reserved" in passage
            or "copyright" in passage
        )
        has_email = bool(
            re.search(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", passage)
        )
        has_author_contribution_metadata = (
            "work performed while at" in passage
            and (
                "designed, implemented" in passage
                or "responsible for our initial codebase" in passage
            )
        )
        return (
            (has_copyright and has_email)
            or has_author_contribution_metadata
        )

    @classmethod
    def _is_eligible_section(cls, chunk: RetrievedChunk) -> bool:
        """Exclude unsuitable sections and obvious title-page metadata."""
        return (
            not is_excluded_dimension_section(chunk.section_title)
            and not cls._is_title_page_metadata(chunk)
        )

    @staticmethod
    def _validate_document_ids(
        document_ids: Sequence[str],
    ) -> tuple[str, ...]:
        if isinstance(document_ids, (str, bytes)) or not isinstance(
            document_ids, Sequence
        ):
            raise TypeError("document_ids must be a sequence of strings")

        if len(document_ids) < 2:
            raise ValueError("At least two document IDs are required")

        if any(not isinstance(item, str) for item in document_ids):
            raise TypeError("Every document ID must be a string")

        if any(not item.strip() for item in document_ids):
            raise ValueError("Document IDs cannot be empty")

        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Document IDs must be unique")

        return tuple(document_ids)

    def retrieve(
        self,
        document_ids: Sequence[str],
    ) -> DimensionAwareRetrievalResult:
        """Retrieve dimension-specific candidates from each selected paper."""
        selected_ids = self._validate_document_ids(document_ids)
        dimension_queries = build_dimension_queries()

        candidates_by_identity: dict[
            tuple[str, str],
            dict[str, object],
        ] = {}

        paper_dimension_orders: dict[
            str,
            dict[ComparisonDimension, list[tuple[str, str]]],
        ] = {}

        candidate_pool_size = (
            self.top_k_per_dimension * self.candidate_multiplier
        )

        for document_id in selected_ids:
            dimension_orders: dict[
                ComparisonDimension,
                list[tuple[str, str]],
            ] = {}

            for dimension_query in dimension_queries:
                requested_count = candidate_pool_size
                max_candidate_count = (
                    self.top_k_per_dimension * self.max_candidate_multiplier
                )

                while True:
                    results = self.hybrid_retriever.retrieve(
                        dimension_query.query,
                        top_k=requested_count,
                        document_ids=[document_id],
                    )

                    eligible_count = sum(
                        1 for chunk in results
                        if isinstance(chunk, RetrievedChunk)
                        and chunk.document_id == document_id
                        and self._is_eligible_section(chunk)
                    )

                    # A short result list means the retriever has exhausted
                    # its available candidates for this query.
                    exhausted = len(results) < requested_count
                    if (
                        eligible_count >= self.top_k_per_dimension
                        or exhausted
                        or requested_count >= max_candidate_count
                    ):
                        break

                    requested_count = min(
                        requested_count * 2,
                        max_candidate_count,
                    )

                seen_in_query: set[tuple[str, str]] = set()
                ordered_identities: list[tuple[str, str]] = []
                selected_eligible_count = 0

                for rank, chunk in enumerate(results, start=1):
                    if not isinstance(chunk, RetrievedChunk):
                        raise TypeError(
                            "Hybrid retriever must return RetrievedChunk objects"
                        )

                    if chunk.document_id != document_id:
                        raise ValueError(
                            "Hybrid retriever returned a passage outside "
                            "the requested document scope"
                        )

                    identity = (chunk.document_id, chunk.chunk_id)

                    if identity in seen_in_query:
                        raise ValueError(
                            "Hybrid retriever returned a duplicate chunk "
                            "within one dimension query"
                        )

                    seen_in_query.add(identity)

                    if not self._is_eligible_section(chunk):
                        continue

                    if selected_eligible_count >= self.top_k_per_dimension:
                        continue

                    selected_eligible_count += 1
                    ordered_identities.append(identity)

                    candidate = candidates_by_identity.get(identity)

                    if candidate is None:
                        candidate = {
                            "chunk": chunk,
                            "matches": [],
                        }
                        candidates_by_identity[identity] = candidate

                    candidate["matches"].append(
                        DimensionRetrievalMatch(
                            dimension=dimension_query.dimension,
                            query=dimension_query.query,
                            rank=rank,
                        )
                    )

                dimension_orders[dimension_query.dimension] = (
                    ordered_identities
                )

            paper_dimension_orders[document_id] = dimension_orders

        ordered_identities: list[tuple[str, str]] = []
        globally_seen: set[tuple[str, str]] = set()

        # Interleave dimensions within each paper. The ContextAssembler
        # subsequently balances the ordered candidates across papers.
        for document_id in selected_ids:
            dimension_orders = paper_dimension_orders[document_id]
            dimension_lists = list(dimension_orders.values())
            offsets = [0] * len(dimension_lists)

            while True:
                added = False

                for index, identities in enumerate(dimension_lists):
                    if offsets[index] >= len(identities):
                        continue

                    identity = identities[offsets[index]]
                    offsets[index] += 1
                    added = True

                    if identity not in globally_seen:
                        globally_seen.add(identity)
                        ordered_identities.append(identity)

                if not added:
                    break

        final_candidates = tuple(
            RetrievedCandidate(
                chunk=candidates_by_identity[identity]["chunk"],
                matches=tuple(
                    candidates_by_identity[identity]["matches"]
                ),
            )
            for identity in ordered_identities
        )

        return DimensionAwareRetrievalResult(
            document_ids=selected_ids,
            candidates=final_candidates,
        )
