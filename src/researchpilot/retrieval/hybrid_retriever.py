"""Hybrid retrieval combining dense search and BM25 with RRF."""

from collections.abc import Sequence
from typing import Protocol

from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.fusion import reciprocal_rank_fusion
from researchpilot.retrieval.section_metadata import is_reference_section
from researchpilot.retrieval.vector_store import RetrievedChunk


class DenseRetrieverProtocol(Protocol):
    """Interface required from the dense retriever."""

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        ...


class HybridRetriever:
    """Combine dense and lexical retrieval using Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: DenseRetrieverProtocol,
        bm25_retriever: BM25Retriever,
        *,
        candidate_multiplier: int = 3,
        rrf_k: int = 60,
        exclude_reference_sections: bool = True,
        max_candidate_multiplier: int = 12,
    ) -> None:
        if type(candidate_multiplier) is not int or candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be a positive integer")

        if type(rrf_k) is not int or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.candidate_multiplier = candidate_multiplier
        self.rrf_k = rrf_k

        if type(exclude_reference_sections) is not bool:
            raise TypeError("exclude_reference_sections must be a boolean")

        if (
            type(max_candidate_multiplier) is not int
            or max_candidate_multiplier < candidate_multiplier
        ):
            raise ValueError(
                "max_candidate_multiplier must be an integer "
                "greater than or equal to candidate_multiplier"
            )

        self.exclude_reference_sections = exclude_reference_sections
        self.max_candidate_multiplier = max_candidate_multiplier

    @staticmethod
    def _is_reference_section(chunk: RetrievedChunk) -> bool:
        """Identify bibliography sections using normalized section titles."""
        return is_reference_section(chunk.section_title)

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve candidates from both systems within the selected papers."""
        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        candidate_k = top_k * self.candidate_multiplier
        max_candidate_k = top_k * self.max_candidate_multiplier

        while True:
            dense_raw = self.dense_retriever.retrieve(
                question,
                top_k=candidate_k,
                document_ids=document_ids,
            )
            bm25_raw = self.bm25_retriever.retrieve(
                question,
                top_k=candidate_k,
                document_ids=document_ids,
            )

            dense_exhausted = len(dense_raw) < candidate_k
            bm25_exhausted = len(bm25_raw) < candidate_k

            dense_results = dense_raw
            bm25_results = bm25_raw

            if self.exclude_reference_sections:
                dense_results = [
                    chunk for chunk in dense_results
                    if not self._is_reference_section(chunk)
                ]
                bm25_results = [
                    chunk for chunk in bm25_results
                    if not self._is_reference_section(chunk)
                ]

            eligible_ids = {
                (chunk.document_id, chunk.chunk_id)
                for chunk in dense_results + bm25_results
            }

            if len(eligible_ids) >= top_k:
                break

            # Both retrievers returned fewer results than requested:
            # neither has more candidates available for this query.
            if dense_exhausted and bm25_exhausted:
                break

            if candidate_k >= max_candidate_k:
                break

            candidate_k = min(candidate_k * 2, max_candidate_k)

        return reciprocal_rank_fusion(
            [dense_results, bm25_results],
            top_k=top_k,
            rrf_k=self.rrf_k,
        )
