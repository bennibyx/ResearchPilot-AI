from collections import Counter
from pathlib import Path

from researchpilot.retrieval.vector_store import ChromaVectorStore
from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.retriever import ResearchRetriever
from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.hybrid_retriever import HybridRetriever
from researchpilot.research.dimension_retriever import (
    DimensionAwareEvidenceRetriever,
)


COLLECTION = "attention_is_all_you_need_v4"
STORE_PATH = Path("data/evaluation/chroma")

DOCUMENTS = {
    "attention_is_all_you_need.pdf":
        "93ec7fe745d3a092c154c1c67f82eb3174f897bb4f167b0e6d8a3fb6575093f5",
    "longformer.pdf":
        "4ab3177a0ca1555149edf8b12be04485dbc294ab1baa0386f7a6776fa671da08",
}

TOP_K_PER_DIMENSION = 3


def main():
    store = ChromaVectorStore(
        persist_directory=STORE_PATH,
        collection_name=COLLECTION,
    )

    try:
        print(f"Collection: {COLLECTION}")

        all_chunks = store.get_all_chunks()

        actual_documents = {
            chunk.document_id for chunk in all_chunks
        }

        expected_documents = set(DOCUMENTS.values())

        if actual_documents != expected_documents:
            raise RuntimeError(
                "Document ID mismatch.\n"
                f"Expected: {expected_documents}\n"
                f"Found: {actual_documents}"
            )

        print(f"Verified {len(all_chunks)} chunks.")
        print("Both expected papers are present.")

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

        result = dimension_retriever.retrieve(
            list(DOCUMENTS.values())
        )

        document_names = {
            document_id: name
            for name, document_id in DOCUMENTS.items()
        }

        dimension_counts = Counter()
        paper_counts = Counter()
        bibliography_leaks = []

        print("\n" + "=" * 80)
        print("RETRIEVED EVIDENCE CANDIDATES")
        print("=" * 80)

        for index, candidate in enumerate(result.candidates, start=1):
            chunk = candidate.chunk
            paper = document_names[chunk.document_id]

            dimensions = []

            for match in candidate.matches:
                dimension = getattr(
                    match.dimension,
                    "value",
                    str(match.dimension),
                )

                dimensions.append(
                    f"{dimension} (rank {match.rank})"
                )

                dimension_counts[(paper, dimension)] += 1

            paper_counts[paper] += 1

            is_reference = HybridRetriever._is_reference_section(
                chunk
            )

            if is_reference:
                bibliography_leaks.append(chunk)

            print(f"\n[{index}] {paper}")
            print(f"Page: {chunk.page_number}")
            print(f"Chunk: {chunk.chunk_id}")
            print(f"Section: {chunk.section_title or '<missing>'}")
            print(f"Dimensions: {', '.join(dimensions)}")

            if is_reference:
                print("WARNING: BIBLIOGRAPHY PASSAGE SURVIVED FILTERING")

            print("\nPassage:")
            print(chunk.text[:650].replace("\n", " "))
            print("-" * 80)

        print("\n" + "=" * 80)
        print("RETRIEVAL SUMMARY")
        print("=" * 80)

        print("Total unique candidates:", len(result.candidates))

        for paper in DOCUMENTS:
            print(f"\n{paper}: {paper_counts[paper]} unique candidates")

            for dimension in sorted({
                dimension
                for candidate in result.candidates
                if document_names[candidate.chunk.document_id] == paper
                for dimension in [
                    getattr(match.dimension, "value", str(match.dimension))
                    for match in candidate.matches
                ]
            }):
                print(
                    f"  {dimension}: "
                    f"{dimension_counts[(paper, dimension)]} matches"
                )

        print("\nBibliography leaks:", len(bibliography_leaks))

        if bibliography_leaks:
            print("WARNING: Inspect these passages before proceeding.")
        else:
            print("No bibliography passages survived filtering.")

    finally:
        store.client.close()


if __name__ == "__main__":
    main()
