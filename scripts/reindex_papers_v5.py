"""Build and verify a new table-aware ChromaDB collection."""

from collections import Counter
from pathlib import Path

import chromadb

from researchpilot.retrieval.pipeline import DocumentProcessingPipeline
from researchpilot.retrieval.vector_store import (
    ChromaVectorStore,
    RetrievedChunk,
)

STORE_PATH = Path("data/evaluation/chroma")
COLLECTION = "attention_is_all_you_need_v5"
PAPER_DIRECTORY = Path("data/sample_papers")

PAPER_FILENAMES = (
    "attention_is_all_you_need.pdf",
    "longformer.pdf",
)


def expected_records(results):
    """Build exact expected records from freshly processed PDFs."""
    expected = {}

    for result in results:
        document_id = ChromaVectorStore.create_document_id(result)

        for item in result.chunks:
            chunk = item.chunk
            chunk_id = (
                f"{document_id}:page-{chunk.page_number}"
                f":chunk-{chunk.chunk_index}"
            )

            expected[chunk_id] = RetrievedChunk(
                document_id=document_id,
                chunk_id=chunk_id,
                document_name=result.document.file_name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                embedding_model=result.embedding_model,
                distance=None,
                title=result.document.metadata.title,
                author=result.document.metadata.author,
                section_title=chunk.section_title,
                content_type=chunk.content_type,
                table_id=chunk.table_id,
                table_row_start=chunk.table_row_start,
                table_row_end=chunk.table_row_end,
                table_column_count=chunk.table_column_count,
            )

    return expected


def main() -> None:
    STORE_PATH.mkdir(parents=True, exist_ok=True)

    # Never overwrite an existing collection.
    client = chromadb.PersistentClient(path=str(STORE_PATH))
    try:
        existing = {
            item.name for item in client.list_collections()
        }
        if COLLECTION in existing:
            raise RuntimeError(
                f"{COLLECTION!r} already exists. "
                "Refusing to overwrite it."
            )
    finally:
        client.close()

    # Process and validate both PDFs before creating the collection.
    pipeline = DocumentProcessingPipeline()
    processed = []

    for filename in PAPER_FILENAMES:
        pdf_path = PAPER_DIRECTORY / filename

        if not pdf_path.is_file():
            raise FileNotFoundError(f"Missing PDF: {pdf_path}")

        print(f"\nProcessing: {filename}")
        result = pipeline.process_pdf(pdf_path)

        if not result.chunks:
            raise RuntimeError(f"No chunks generated for {filename}")

        table_chunks = [
            item.chunk
            for item in result.chunks
            if item.chunk.content_type == "table"
        ]

        if not table_chunks:
            raise RuntimeError(
                f"No table chunks generated for {filename}. "
                "Refusing to build an incomplete table-aware index."
            )

        document_id = ChromaVectorStore.create_document_id(result)

        print(f"Pages: {result.document.page_count}")
        print(f"Total chunks: {len(result.chunks)}")
        print(f"Table chunks: {len(table_chunks)}")
        print(f"Embedding model: {result.embedding_model}")
        print(f"Calculated document ID: {document_id}")

        processed.append(result)

    models = {result.embedding_model for result in processed}
    if len(models) != 1:
        raise RuntimeError(
            "The papers were processed with different embedding models."
        )

    expected = expected_records(processed)
    expected_counts = Counter(
        record.document_id for record in expected.values()
    )

    store = None
    collection_created = False

    try:
        # Explicit creation: never silently open an existing collection.
        store = ChromaVectorStore(
            persist_directory=STORE_PATH,
            collection_name=COLLECTION,
            create_collection=True,
        )
        collection_created = True

        for result in processed:
            store.add_document(result)

        actual_records = {
            record.chunk_id: record
            for record in store.get_all_chunks()
        }

        expected_ids = set(expected)
        actual_ids = set(actual_records)

        missing_ids = expected_ids - actual_ids
        unexpected_ids = actual_ids - expected_ids

        if missing_ids or unexpected_ids:
            raise RuntimeError(
                "Chunk ID verification failed. "
                f"Missing: {len(missing_ids)}; "
                f"unexpected: {len(unexpected_ids)}."
            )

        mismatches = [
            chunk_id
            for chunk_id, expected_record in expected.items()
            if actual_records[chunk_id] != expected_record
        ]

        if mismatches:
            raise RuntimeError(
                "Exact chunk-record verification failed for "
                f"{len(mismatches)} chunks. "
                f"First mismatches: {mismatches[:5]}"
            )

        actual_counts = Counter(
            record.document_id for record in actual_records.values()
        )

        if actual_counts != expected_counts:
            raise RuntimeError(
                "Per-document chunk counts do not match."
            )

        if store.count() != len(expected):
            raise RuntimeError("Final collection count mismatch.")

        if store.embedding_model not in models:
            raise RuntimeError("Embedding model verification failed.")

        table_records = [
            record
            for record in actual_records.values()
            if record.content_type == "table"
        ]

        if not table_records:
            raise RuntimeError("No table chunks persisted in the collection.")

        print("\n========== V5 INDEXING VERIFIED ==========")
        print(f"Collection: {COLLECTION}")
        print(f"Storage: {STORE_PATH}")
        print(f"Total chunks: {store.count()}")
        print(f"Table chunks: {len(table_records)}")
        print(f"Embedding model: {store.embedding_model}")

        for result in processed:
            document_id = ChromaVectorStore.create_document_id(result)
            filename = result.document.file_name
            print(
                f"{filename}: "
                f"{actual_counts[document_id]} chunks"
            )

        print("Exact chunk text and metadata: VERIFIED")
        print("Table metadata persistence: VERIFIED")

    except Exception:
        # Only clean up a collection created by this execution.
        if collection_created and store is not None:
            try:
                store.client.delete_collection(name=COLLECTION)
                print("Removed incomplete v5 collection.")
            except Exception as cleanup_error:
                print(
                    "WARNING: Could not clean up the new collection:",
                    cleanup_error,
                )
        raise

    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
