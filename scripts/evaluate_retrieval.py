"""Run the Attention Is All You Need retrieval benchmark."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from researchpilot.evaluation.retrieval_runner import evaluate_dataset
from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.retriever import ResearchRetriever
from researchpilot.retrieval.vector_store import ChromaVectorStore


DEFAULT_DATASET = Path(
    "data/evaluation/attention_is_all_you_need.json"
)

DEFAULT_REPORT = Path(
    "data/evaluation/reports/attention_is_all_you_need_v1.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ResearchPilot semantic retrieval."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )
    args = parser.parse_args()

    if args.top_k < 5:
        parser.error("top-k must be at least 5 for Recall@5 evaluation.")

    with args.dataset.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    model_name = dataset["embedding_model"]
    document_id = dataset["document_id"]
    store_config = dataset["vector_store"]

    embedding_service = EmbeddingService(model_name=model_name)

    vector_store = ChromaVectorStore(
        persist_directory=store_config["persist_directory"],
        collection_name=store_config["collection_name"],
    )

    if vector_store.count() == 0:
        raise RuntimeError("The benchmark ChromaDB collection is empty.")

    expected_chunk_count = dataset.get("expected_chunk_count")

    if (
        expected_chunk_count is not None
        and vector_store.count() != expected_chunk_count
    ):
        raise RuntimeError(
            "Unexpected collection size: "
            f"expected {expected_chunk_count} chunks, "
            f"found {vector_store.count()}."
        )

    if vector_store.embedding_model != model_name:
        raise RuntimeError(
            "Benchmark and collection embedding models do not match."
        )

    for query in dataset["queries"]:
        for chunk_id in query["relevant_chunk_ids"]:
            if not chunk_id.startswith(f"{document_id}:"):
                raise RuntimeError(
                    f"Gold label references another document: {chunk_id}"
                )

    retriever = ResearchRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    print("Warming up the embedding model...")
    warmup_started = datetime.now(timezone.utc)
    retriever.retrieve("What is the Transformer architecture?", top_k=1)
    warmup_finished = datetime.now(timezone.utc)

    warmup_duration_ms = (
        warmup_finished - warmup_started
    ).total_seconds() * 1000

    print("Running benchmark queries...")
    results = evaluate_dataset(
        retriever=retriever,
        queries=dataset["queries"],
        top_k=args.top_k,
    )

    report = {
        "dataset_name": dataset["dataset_name"],
        "paper_title": dataset["paper_title"],
        "document_id": document_id,
        "embedding_model": model_name,
        "collection_name": store_config["collection_name"],
        "collection_chunk_count": vector_store.count(),
        "warmup_duration_ms": round(warmup_duration_ms, 3),
        "warmup_excluded_from_query_latency": True,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        **results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n===== RETRIEVAL EVALUATION =====")
    print(f"Dataset: {dataset['dataset_name']}")
    print(f"Queries: {results['query_count']}")
    print(f"Chunks indexed: {vector_store.count()}")
    print(f"Embedding model: {model_name}")
    print("\nMetrics:")

    for name, value in results["metrics"].items():
        print(f"  {name}: {value:.4f}")

    print(f"\nWarm-up duration: {warmup_duration_ms:.2f} ms")
    print("Warm-up is excluded from query latency.")
    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
