"""End-to-end retrieval and evidence-grounded answer generation."""

import logging

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from researchpilot.rag.answer import ResearchAnswer
from researchpilot.rag.citation_resolver import (
    CitationResolver,
    ResolvedClaim,
)
from researchpilot.rag.citation_validation import CitationValidator
from researchpilot.rag.context import AssembledContext, ContextAssembler
from researchpilot.rag.provider import ResearchAnswerProvider
from researchpilot.retrieval.vector_store import RetrievedChunk


logger = logging.getLogger(__name__)


class RetrieverProtocol(Protocol):
    """Interface required by the RAG pipeline."""

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        ...


@dataclass(frozen=True)
class ResearchAnswerResult:
    """Answer together with its original and resolved evidence."""

    retrieved_chunks: list[RetrievedChunk]
    context: AssembledContext
    answer: ResearchAnswer
    resolved_claims: list[ResolvedClaim]


class ResearchAnswerPipeline:
    """Coordinate retrieval, context assembly, generation and validation."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        context_assembler: ContextAssembler,
        provider: ResearchAnswerProvider,
    ) -> None:
        self.retriever = retriever
        self.context_assembler = context_assembler
        self.provider = provider

    def run(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Sequence[str] | None = None,
    ) -> ResearchAnswerResult:
        """Generate an answer and resolve its evidence citations."""

        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        retrieved_chunks = self.retriever.retrieve(
            question=question,
            top_k=top_k,
            document_ids=document_ids,
        )

        logger.info(
            "rag_retrieval_completed",
            extra={"retrieved_chunk_count": len(retrieved_chunks)},
        )

        context = self.context_assembler.assemble(
            question=question,
            chunks=retrieved_chunks,
        )

        logger.info(
            "rag_context_assembled",
            extra={
                "evidence_count": len(context.evidence),
                "excluded_chunk_count": len(context.excluded_chunk_ids),
                "context_char_count": context.context_char_count,
            },
        )

        try:
            answer = self.provider.generate(context)
        except Exception:
            logger.exception("rag_answer_generation_failed")
            raise

        logger.info(
            "rag_answer_generation_completed",
            extra={
                "claim_count": len(answer.claims),
                "insufficient_evidence": answer.insufficient_evidence,
            },
        )

        try:
            CitationValidator.validate(
                answer=answer,
                context=context,
            )

            resolved_claims = CitationResolver.resolve(
                answer=answer,
                context=context,
            )

        except (TypeError, ValueError):
            logger.exception("rag_citation_validation_failed")
            raise

        logger.info("rag_citation_validation_passed")
        logger.info("rag_citation_resolution_completed")

        return ResearchAnswerResult(
            retrieved_chunks=retrieved_chunks,
            context=context,
            answer=answer,
            resolved_claims=resolved_claims,
        )
