"""Evidence-grounded multi-paper comparison pipeline."""

from researchpilot.rag.context import AssembledContext
from researchpilot.rag.citation_resolver import ResolvedCitation
from researchpilot.research.models import (
    ComparisonObservation,
    PaperComparison,
    PaperComparisonDraft,
)
from researchpilot.research.provider import PaperComparisonProvider


class PaperComparisonPipeline:
    """Generate and validate evidence-linked comparisons of research papers."""

    def __init__(self, provider: PaperComparisonProvider) -> None:
        if provider is None:
            raise ValueError("A comparison provider is required")
        self.provider = provider

    def run(
        self,
        context: AssembledContext,
        document_ids: list[str],
        dimension_evidence: dict[str, dict[str, list[str]]] | None = None,
    ) -> PaperComparison:
        """Generate a comparison and resolve its citations."""
        if not isinstance(context, AssembledContext):
            raise TypeError("Context must be an AssembledContext")

        if not isinstance(document_ids, list):
            raise TypeError("Document IDs must be a list")

        if len(document_ids) < 2:
            raise ValueError("At least two papers must be selected")

        if any(
            not isinstance(document_id, str) or not document_id.strip()
            for document_id in document_ids
        ):
            raise ValueError("Document IDs must be non-empty strings")

        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Document IDs must be unique")

        selected_ids = set(document_ids)
        evidence_by_id = {}

        for item in context.evidence:
            if item.evidence_id in evidence_by_id:
                raise ValueError(
                    f"Duplicate evidence ID: {item.evidence_id}"
                )

            if item.document_id not in selected_ids:
                raise ValueError(
                    "Context contains evidence from an unselected paper: "
                    f"{item.document_id}"
                )

            evidence_by_id[item.evidence_id] = item

        represented_documents = {
            item.document_id for item in context.evidence
        }

        if len(represented_documents) < 2:
            raise ValueError(
                "Comparison requires evidence from at least two papers"
            )

        if dimension_evidence is None:
            draft = self.provider.generate(context, document_ids)
        else:
            from researchpilot.research.models import (
                REQUIRED_COMPARISON_DIMENSIONS,
            )

            if not isinstance(dimension_evidence, dict):
                raise TypeError("Dimension evidence must be a dictionary")

            if set(dimension_evidence) != selected_ids:
                raise ValueError(
                    "Dimension evidence must cover exactly the selected papers"
                )

            for document_id, dimensions in dimension_evidence.items():
                if not isinstance(dimensions, dict):
                    raise TypeError(
                        "Dimension evidence for each paper must be a dictionary"
                    )

                unknown_dimensions = (
                    set(dimensions) - REQUIRED_COMPARISON_DIMENSIONS
                )
                if unknown_dimensions:
                    raise ValueError(
                        f"Unknown comparison dimensions: {unknown_dimensions}"
                    )

                for dimension, evidence_ids in dimensions.items():
                    if not isinstance(evidence_ids, list):
                        raise TypeError(
                            "Evidence IDs for each dimension must be a list"
                        )

                    if any(
                        not isinstance(evidence_id, str)
                        or not evidence_id.strip()
                        for evidence_id in evidence_ids
                    ):
                        raise ValueError(
                            "Evidence IDs must be non-empty strings"
                        )

                    if len(evidence_ids) != len(set(evidence_ids)):
                        raise ValueError(
                            f"Duplicate evidence IDs for {dimension}"
                        )

                    for evidence_id in evidence_ids:
                        evidence = evidence_by_id.get(evidence_id)
                        if evidence is None:
                            raise ValueError(
                                f"Dimension guidance references unavailable "
                                f"evidence: {evidence_id}"
                            )
                        if evidence.document_id != document_id:
                            raise ValueError(
                                f"Evidence {evidence_id} does not belong to "
                                f"paper {document_id}"
                            )

            guided_generate = getattr(
                self.provider,
                "generate_with_retrieval_guidance",
                None,
            )
            if not callable(guided_generate):
                raise TypeError(
                    "Provider does not support retrieval guidance"
                )

            draft = guided_generate(
                context,
                document_ids,
                dimension_evidence,
            )

        if not isinstance(draft, PaperComparisonDraft):
            raise TypeError(
                "Provider must return a PaperComparisonDraft"
            )

        if draft.document_ids != document_ids:
            raise ValueError(
                "Provider returned document IDs that do not match "
                "the selected papers"
            )

        observations = []

        for observation in draft.observations:
            resolved_citations = []

            for citation in observation.citations:
                evidence = evidence_by_id.get(citation.evidence_id)

                if evidence is None:
                    raise ValueError(
                        "Comparison references unavailable evidence: "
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

            observations.append(
                ComparisonObservation(
                    dimension=observation.dimension,
                    observation=observation.observation,
                    observation_type=observation.observation_type,
                    comparison_scope=observation.comparison_scope,
                    citations=resolved_citations,
                )
            )

        return PaperComparison(
            document_ids=document_ids,
            observations=observations,
            insufficient_evidence_dimensions=(
                draft.insufficient_evidence_dimensions
            ),
            incompletely_covered_dimensions=(
                draft.incompletely_covered_dimensions
            ),
            paper_coverage=draft.paper_coverage,
            numeric_rejections=draft.numeric_rejections,
            extraction_rejections=draft.extraction_rejections,
        )
