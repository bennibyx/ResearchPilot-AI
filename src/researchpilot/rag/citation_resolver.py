"""Resolve answer citations to their original research evidence."""

from dataclasses import dataclass

from researchpilot.rag.answer import ResearchAnswer
from researchpilot.rag.context import AssembledContext, EvidenceItem


@dataclass(frozen=True)
class ResolvedCitation:
    """A citation linked to its original source passage."""

    evidence_id: str
    document_id: str
    document_name: str
    page_number: int
    section_title: str | None
    chunk_id: str
    text: str


@dataclass(frozen=True)
class ResolvedClaim:
    """An answer claim together with its resolved source citations."""

    statement: str
    claim_type: str
    citations: tuple[ResolvedCitation, ...]


class CitationResolver:
    """Resolve generated citation IDs against trusted assembled evidence."""

    @staticmethod
    def resolve(
        answer: ResearchAnswer,
        context: AssembledContext,
    ) -> list[ResolvedClaim]:
        """Return claims with citations mapped to original evidence."""

        if not isinstance(answer, ResearchAnswer):
            raise TypeError("Answer must be a ResearchAnswer")

        if not isinstance(context, AssembledContext):
            raise TypeError("Context must be an AssembledContext")

        evidence_by_id: dict[str, EvidenceItem] = {}

        for item in context.evidence:
            if item.evidence_id in evidence_by_id:
                raise ValueError(
                    f"Duplicate evidence ID in context: {item.evidence_id}"
                )
            evidence_by_id[item.evidence_id] = item

        resolved_claims = []

        for claim in answer.claims:
            resolved_citations = []

            for citation in claim.citations:
                evidence = evidence_by_id.get(citation.evidence_id)

                if evidence is None:
                    raise ValueError(
                        "Citation references evidence not present in context: "
                        f"{citation.evidence_id}"
                    )

                resolved_citations.append(
                    ResolvedCitation(
                        evidence_id=evidence.evidence_id,
                        document_id=evidence.document_id,
                        document_name=evidence.document_name,
                        page_number=evidence.page_number,
                        section_title=evidence.section_title,
                        chunk_id=evidence.chunk_id,
                        text=evidence.text,
                    )
                )

            resolved_claims.append(
                ResolvedClaim(
                    statement=claim.statement,
                    claim_type=claim.claim_type,
                    citations=tuple(resolved_citations),
                )
            )

        return resolved_claims
