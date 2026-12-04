"""Validation of answer citations against assembled research evidence."""

from researchpilot.rag.answer import ResearchAnswer
from researchpilot.rag.context import AssembledContext


class CitationValidator:
    """Ensure answer citations reference evidence in the supplied context."""

    @staticmethod
    def validate(
        answer: ResearchAnswer,
        context: AssembledContext,
    ) -> None:
        """Raise ValueError if any answer citation is not in the context."""

        if not isinstance(answer, ResearchAnswer):
            raise TypeError("Answer must be a ResearchAnswer")

        if not isinstance(context, AssembledContext):
            raise TypeError("Context must be an AssembledContext")

        available_ids = [
            item.evidence_id for item in context.evidence
        ]

        if len(available_ids) != len(set(available_ids)):
            raise ValueError(
                "Context contains duplicate evidence IDs"
            )

        available_set = set(available_ids)

        cited_ids = {
            citation.evidence_id
            for claim in answer.claims
            for citation in claim.citations
        }

        unknown_ids = sorted(cited_ids - available_set)

        if unknown_ids:
            raise ValueError(
                "Answer contains citations not present in context: "
                + ", ".join(unknown_ids)
            )
