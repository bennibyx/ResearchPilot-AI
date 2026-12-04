"""Mock answer provider for deterministic RAG testing."""

from researchpilot.rag.answer import (
    AnswerClaim,
    EvidenceCitation,
    ResearchAnswer,
)
from researchpilot.rag.context import AssembledContext


class MockResearchAnswerProvider:
    """Generate deterministic answers using assembled evidence."""

    def generate(self, context: AssembledContext) -> ResearchAnswer:
        if not isinstance(context, AssembledContext):
            raise TypeError("Context must be an AssembledContext")

        if not context.evidence:
            return ResearchAnswer(
                question=context.question,
                summary="The available evidence is insufficient to answer this question.",
                insufficient_evidence=True,
            )

        first_evidence = context.evidence[0]

        return ResearchAnswer(
            question=context.question,
            summary="Mock answer generated from retrieved research evidence.",
            claims=[
                AnswerClaim(
                    statement=(
                        f"The retrieved evidence states: {first_evidence.text}"
                    ),
                    claim_type="reported_finding",
                    citations=[
                        EvidenceCitation(
                            evidence_id=first_evidence.evidence_id
                        )
                    ],
                )
            ],
        )
