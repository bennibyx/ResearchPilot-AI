"""Re-index research papers into a new, versioned ChromaDB collection."""

from collections import Counter
from pathlib import Path

import chromadb

from researchpilot.retrieval.pipeline import DocumentProcessingPipeline
from researchpilot.retrieval.vector_store import ChromaVectorStore


STORE_PATH = Path("data/evaluation/chroma")
COLLECTION = "attention_is_all_you_need_v3"

EXPECTED_DOCUMENTS = {
    "attention_is_all_you_need.pdf":
        "93ec7fe745d3a092c154c1c67f82eb3174f897bb4f167b0e6d8a3fb6575093f5",
    "longformer.pdf":
        "4ab3177a0ca1555149edf8b12be04485dbc294ab1baa0386f7a6776fa671da08",
}

PAPER_DIRECTORY = Path("data/sample_papers")


def main() -> None:
    STORE_PATH.mkdir(parents=True, exist_ok=True)

    # Refuse to overwrite an existing collection.
    client = chromadb.PersistentClient(path=str(STORE_PATH))
    try:
        existing = {item.name for item in client.list_collections()}
        if COLLECTION in existing:
            raise RuntimeError(
                f"Collection {COLLECTION!r} already exists. "
                "Refusing to overwrite it."
            )
    finally:
        client.close()

    # Process both papers before creating the new collection.
    pipeline = DocumentProcessingPipeline()
    processed = []

    for filename, expected_id in EXPECTED_DOCUMENTS.items():
        pdf_path = PAPER_DIRECTORY / filename
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Missing PDF: {pdf_path}")

        print(f"\nProcessing: {filename}")
        result = pipeline.process_pdf(pdf_path)

        document_id = ChromaVectorStore.create_document_id(result)
        if document_id != expected_id:
            raise RuntimeError(
                f"Document ID mismatch for {filename}: {document_id}"
            )

        if not result.chunks:
            raise RuntimeError(f"No chunks generated for {filename}")

        print(f"  Pages: {result.document.page_count}")
        print(f"  Chunks: {len(result.chunks)}")
        print(f"  Embedding model: {result.embedding_model}")
        print(f"  Document ID verified: {document_id}")

        processed.append(result)

    models = {result.embedding_model for result in processed}
    if len(models) != 1:
        raise RuntimeError("The papers were processed with different models.")

    store = None
    try:
        store = ChromaVectorStore(
            persist_directory=STORE_PATH,
            collection_name=COLLECTION,
        )

        for result in processed:
            store.add_document(result)

        stored_chunks = store.get_all_chunks()
        actual_counts = Counter(
            chunk.document_id for chunk in stored_chunks
        )
        expected_counts = {
            ChromaVectorStore.create_document_id(result): len(result.chunks)
            for result in processed
        }

        if dict(actual_counts) != expected_counts:
            raise RuntimeError(
                "Stored chunk counts do not match processed counts. "
                f"Expected: {expected_counts}; actual: {dict(actual_counts)}"
            )

        if store.count() != sum(expected_counts.values()):
            raise RuntimeError("Final collection count verification failed.")

        if store.embedding_model not in models:
            raise RuntimeError("Stored embedding model verification failed.")

        print("\n========== INDEXING VERIFIED ==========")
        print(f"Collection: {COLLECTION}")
        print(f"Storage: {STORE_PATH}")
        print(f"Total chunks: {store.count()}")
        print(f"Embedding model: {store.embedding_model}")

        for filename, document_id in EXPECTED_DOCUMENTS.items():
            print(f"{filename}: {actual_counts[document_id]} chunks")

    except Exception:
        # Only remove the new collection created by this script.
        if store is not None:
            store.client.delete_collection(name=COLLECTION)
        raise
    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
