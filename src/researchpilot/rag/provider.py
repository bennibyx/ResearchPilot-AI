"""Provider-independent interface for RAG answer generation."""

from typing import Protocol

from researchpilot.rag.answer import ResearchAnswer
from researchpilot.rag.context import AssembledContext


class ResearchAnswerProvider(Protocol):
    """Contract that every research-answer LLM provider must follow."""

    def generate(
        self,
        context: AssembledContext,
    ) -> ResearchAnswer:
        """Generate a structured answer from assembled research evidence."""
        ...
