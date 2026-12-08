"""Hybrid retrieval combining dense search and BM25 with RRF."""

from collections.abc import Sequence
from typing import Protocol

from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.fusion import reciprocal_rank_fusion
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
    ) -> None:
        if type(candidate_multiplier) is not int or candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be a positive integer")

        if type(rrf_k) is not int or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.candidate_multiplier = candidate_multiplier
        self.rrf_k = rrf_k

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

        dense_results = self.dense_retriever.retrieve(
            question,
            top_k=candidate_k,
            document_ids=document_ids,
        )
        bm25_results = self.bm25_retriever.retrieve(
            question,
            top_k=candidate_k,
            document_ids=document_ids,
        )

        return reciprocal_rank_fusion(
            [dense_results, bm25_results],
            top_k=top_k,
            rrf_k=self.rrf_k,
        )
