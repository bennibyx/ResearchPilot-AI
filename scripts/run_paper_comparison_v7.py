"""Run an evidence-grounded, dimension-aware multi-paper comparison."""

import json

from datetime import datetime, timezone
from pathlib import Path

from researchpilot.retrieval.vector_store import ChromaVectorStore
from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.retriever import ResearchRetriever
from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.hybrid_retriever import HybridRetriever
from researchpilot.rag.context import ContextAssembler
from researchpilot.research.comparison import PaperComparisonPipeline
from researchpilot.research.evidence_audit import audit_comparison
from researchpilot.research.ollama_semantic_verifier import (
    OllamaSemanticVerifier,
)
from researchpilot.research.semantic_orchestrator import (
    verify_comparison_semantics,
)
from researchpilot.research.review_status import (
    derive_comparison_review_status,
)
from researchpilot.research.models import REQUIRED_COMPARISON_DIMENSIONS
from researchpilot.research.dimension_retriever import (
    DimensionAwareEvidenceRetriever,
)

from researchpilot.research.context_selection import (
    prioritize_candidates,
)
from researchpilot.research.ollama_provider import (
    OllamaPaperComparisonProvider,
)


COLLECTION = "attention_is_all_you_need_v5"
STORE_PATH = Path("data/evaluation/chroma")

DOCUMENTS = {
    "attention_is_all_you_need.pdf":
        "24aaf060562a1649c7dca6070c3780a1c808ea8b4c63e984d33b55628faacda2",
    "longformer.pdf":
        "31c702cf3c1e14ff82e3b4a093812d26622ce067e4a8a61aa99d5cdb2c29d0d3",
}

QUESTION = (
    "Compare the research objectives, methodologies, datasets, "
    "experimental setups, evaluation metrics, results, and limitations "
    "of the Transformer and Longformer papers. Attribute every claim "
    "to the correct source paper. Distinguish direct author-reported "
    "facts from your own inferences. Do not invent missing details."
)

TOP_K_PER_DIMENSION = 3
MAX_CONTEXT_CHARS = 12000

REPORT_PATH = Path(
    "data/evaluation/reports/"
    "attention_is_all_you_need_v7_diagnostic_v1.json"
)


def main():
    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT_PATH}"
        )

    store = ChromaVectorStore(
        persist_directory=STORE_PATH,
        collection_name=COLLECTION,
    )

    try:
        print("Loading stored research chunks...")
        all_chunks = store.get_all_chunks()

        actual_documents = {chunk.document_id for chunk in all_chunks}
        expected_documents = set(DOCUMENTS.values())

        if actual_documents != expected_documents:
            raise RuntimeError(
                "Stored document IDs do not match the expected papers. "
                f"Found: {actual_documents}"
            )

        print(f"Verified {len(all_chunks)} chunks across two papers.")

        embedding_service = EmbeddingService()

        dense_retriever = ResearchRetriever(
            embedding_service=embedding_service,
            vector_store=store,
        )

        bm25_retriever = BM25Retriever(all_chunks)

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
        )

        dimension_retriever = DimensionAwareEvidenceRetriever(
            hybrid_retriever,
            top_k_per_dimension=TOP_K_PER_DIMENSION,
        )

        selected_document_ids = list(DOCUMENTS.values())

        print("\nRunning dimension-aware retrieval...")
        print(
            f"Queries per paper: "
            f"{7}"
        )

        retrieval_result = dimension_retriever.retrieve(
            selected_document_ids
        )

        if not retrieval_result.candidates:
            raise RuntimeError("No evidence candidates were retrieved.")

        ordered_candidates = prioritize_candidates(
            retrieval_result.candidates,
            selected_document_ids,
        )
        retrieved_chunks = [
            candidate.chunk for candidate in ordered_candidates
        ]
        selection_ranks = {
            (candidate.chunk.document_id, candidate.chunk.chunk_id): rank
            for rank, candidate in enumerate(ordered_candidates, start=1)
        }

        document_names = {
            document_id: paper_name
            for paper_name, document_id in DOCUMENTS.items()
        }

        retrieval_details = {
            paper_name: []
            for paper_name in DOCUMENTS
        }

        for candidate_rank, candidate in enumerate(
            retrieval_result.candidates,
            start=1,
        ):
            chunk = candidate.chunk
            paper_name = document_names[chunk.document_id]

            retrieval_details[paper_name].append(
                {
                    "candidate_rank": candidate_rank,
                    "selection_rank": selection_ranks[(
                        chunk.document_id,
                        chunk.chunk_id,
                    )],
                    "document_id": chunk.document_id,
                    "document_name": chunk.document_name,
                    "chunk_id": chunk.chunk_id,
                    "page_number": chunk.page_number,
                    "section_title": chunk.section_title,
                    "text": chunk.text,
                    "distance": chunk.distance,
                    "dimension_matches": [
                        {
                            "dimension": match.dimension,
                            "query": match.query,
                            "rank": match.rank,
                        }
                        for match in candidate.matches
                    ],
                    "included_in_context": False,
                    "evidence_id": None,
                }
            )

        for paper_name, passages in retrieval_details.items():
            if not passages:
                raise RuntimeError(
                    f"No evidence retrieved for {paper_name}"
                )

            print(
                f"  {paper_name}: {len(passages)} unique passages"
            )

        print(
            "\nTotal unique retrieval candidates:",
            len(retrieved_chunks),
        )

        assembler = ContextAssembler(
            max_context_chars=MAX_CONTEXT_CHARS,
            balance_documents=True,
        )

        context = assembler.assemble(
            QUESTION,
            retrieved_chunks,
        )

        selected_evidence = {
            (item.document_id, item.chunk_id): item
            for item in context.evidence
        }

        for passages in retrieval_details.values():
            for passage in passages:
                evidence = selected_evidence.get(
                    (passage["document_id"], passage["chunk_id"])
                )

                if evidence is not None:
                    passage["included_in_context"] = True
                    passage["evidence_id"] = evidence.evidence_id

        # Build model guidance only from evidence retained in the context.
        dimension_evidence = {
            document_id: {
                dimension: []
                for dimension in sorted(REQUIRED_COMPARISON_DIMENSIONS)
            }
            for document_id in selected_document_ids
        }

        for candidate in retrieval_result.candidates:
            chunk = candidate.chunk
            evidence = selected_evidence.get(
                (chunk.document_id, chunk.chunk_id)
            )

            if evidence is None:
                continue

            for match in candidate.matches:
                evidence_ids = dimension_evidence[
                    chunk.document_id
                ][match.dimension]

                if evidence.evidence_id not in evidence_ids:
                    evidence_ids.append(evidence.evidence_id)

        represented_documents = {
            item.document_id for item in context.evidence
        }

        if represented_documents != expected_documents:
            raise RuntimeError(
                "Assembled context does not represent both selected papers."
            )

        if not context.evidence:
            raise RuntimeError("Context assembler selected no evidence.")

        print("\nEvidence passages assembled:", len(context.evidence))
        print(
            "Context size:",
            context.context_char_count,
            "characters",
        )

        print("\nEvidence selection by paper and dimension:")

        for paper_name, passages in retrieval_details.items():
            included = sum(
                passage["included_in_context"]
                for passage in passages
            )
            print(
                f"  {paper_name}: "
                f"{included}/{len(passages)} passages included"
            )

        print("\nConnecting to local Ollama...")

        provider = OllamaPaperComparisonProvider.from_environment()
        pipeline = PaperComparisonPipeline(provider)

        print("\n--- V6 SELECTED EVIDENCE AUDIT ---")

        for item in context.evidence:
            print(f"\nEvidence ID: {item.evidence_id}")
            print(f"Document ID: {item.document_id}")
            print(f"Page: {item.page_number}")
            print(f"Section: {item.section_title}")
            print("Text:")
            print(item.text)
            print("-" * 70)

        print(f"Generating comparison with model: {provider.model}")

        comparison = pipeline.run(
            context=context,
            document_ids=selected_document_ids,
            dimension_evidence=dimension_evidence,
        )

        print("\n--- PRE-VERIFICATION DIAGNOSTICS ---")

        for index, observation in enumerate(
            comparison.observations,
            start=1,
        ):
            print(f"\nObservation {index}:")
            print("Dimension:", observation.dimension)
            print("Claim:", observation.observation)

            for citation in observation.citations:
                print(
                    f"\nEvidence {citation.evidence_id}:",
                    f"Document={citation.document_name}",
                    f"Page={citation.page_number}",
                    f"Chunk={citation.chunk_id}",
                )
                print("Passage:", citation.text)

        # Verify every observation against its cited evidence.
        print("\nRunning semantic evidence verification...")
        semantic_verifier = OllamaSemanticVerifier.from_environment()
        semantic_report = verify_comparison_semantics(
            comparison,
            semantic_verifier,
            provider="ollama",
            model=semantic_verifier.model,
        )

        semantic_outcomes = {}
        for verification in semantic_report.verifications:
            outcome = verification.outcome
            semantic_outcomes[outcome] = (
                semantic_outcomes.get(outcome, 0) + 1
            )

        print("Semantic verification outcomes:", semantic_outcomes)

        evidence_audit = audit_comparison(comparison)
        print("\nEvidence audit status:", evidence_audit.status)
        print("Evidence audit findings:", evidence_audit.finding_count)

        final_review = derive_comparison_review_status(
            semantic_report,
            evidence_audit,
        )
        print("Final review status:", final_review.status)

        report = {
            "experiment_name": "multi_paper_comparison_scope_v7_diagnostic_v1",
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "collection_name": COLLECTION,
            "collection_chunk_count": len(all_chunks),
            "embedding_model": embedding_service.model_name,
            "provider": "ollama",
            "model": provider.model,
            "question": QUESTION,
            "retrieval_configuration": {
                "strategy": "dimension_aware_hybrid",
                "context_selection": "coverage_aware_greedy",
                "fusion_identity": "(document_id, chunk_id)",
                "dimensions_per_paper": 7,
                "top_k_per_dimension": TOP_K_PER_DIMENSION,
                "unique_candidate_count": len(retrieved_chunks),
            },
            "retrieved_passages": retrieval_details,
            "context": {
                "max_context_chars": MAX_CONTEXT_CHARS,
                "evidence_count": len(context.evidence),
                "character_count": context.context_char_count,
                "excluded_chunk_ids": context.excluded_chunk_ids,
            },
            "comparison": comparison.model_dump(mode="json"),
            "semantic_verification": semantic_report.model_dump(
                mode="json"
            ),
            "evidence_audit": evidence_audit.model_dump(mode="json"),
            "final_review": final_review.model_dump(mode="json"),
            "validation_notes": {
                "citation_resolution": "completed",
                "scope_validation": "completed",
                "retrieval_provenance": "recorded",
                "semantic_support": (
                    "model_assisted_verification_completed"
                    "_human_review_required"
                ),
                "evidence_audit": (
                    "heuristic_checks_completed_manual_review_required"
                ),
            },
        }

        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

        REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        print("\n--- COMPARISON RESULTS ---")
        print("Observations:", len(comparison.observations))
        print(
            "Insufficient-evidence dimensions:",
            comparison.insufficient_evidence_dimensions,
        )
        print(
            "Incompletely-covered dimensions:",
            comparison.incompletely_covered_dimensions,
        )

        print("\nPer-paper evidence coverage:")

        for coverage in comparison.paper_coverage:
            print(
                f"  {coverage.document_id}: "
                f"insufficient={coverage.insufficient_evidence_dimensions}"
            )

        for index, observation in enumerate(
            comparison.observations,
            start=1,
        ):
            print(f"\n{index}. {observation.dimension}")
            print("Scope:", observation.comparison_scope)
            print("Type:", observation.observation_type)
            print("Observation:", observation.observation)

            for citation in observation.citations:
                print(
                    f"  [{citation.evidence_id}] "
                    f"{citation.document_name}, "
                    f"page {citation.page_number}"
                )

        print("\nReport saved:", REPORT_PATH)

    finally:
        store.close()


if __name__ == "__main__":
    main()
