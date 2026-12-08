"""Provider-independent interface for paper comparison generation."""

from typing import Protocol

from researchpilot.rag.context import AssembledContext
from researchpilot.research.models import PaperComparisonDraft


class PaperComparisonProvider(Protocol):
    """Contract for providers that generate structured paper comparisons."""

    def generate(
        self,
        context: AssembledContext,
        document_ids: list[str],
    ) -> PaperComparisonDraft:
        """Generate a comparison draft using only supplied evidence."""
        ...
