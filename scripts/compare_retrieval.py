"""Compare dense, BM25, and hybrid retrieval on one labelled dataset."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from researchpilot.evaluation.retrieval_runner import evaluate_dataset
from researchpilot.retrieval.bm25 import BM25Retriever
from researchpilot.retrieval.embeddings import EmbeddingService
from researchpilot.retrieval.hybrid_retriever import HybridRetriever
from researchpilot.retrieval.retriever import ResearchRetriever
from researchpilot.retrieval.vector_store import ChromaVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare dense, BM25, and hybrid retrieval."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/attention_is_all_you_need_v2.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/evaluation/reports/"
            "attention_is_all_you_need_v2_comparison.json"
        ),
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.top_k < 5:
        parser.error("top-k must be at least 5 for Recall@5 evaluation.")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    store_config = dataset["vector_store"]
    model_name = dataset["embedding_model"]

    store = ChromaVectorStore(
        persist_directory=store_config["persist_directory"],
        collection_name=store_config["collection_name"],
    )

    expected_count = dataset.get("expected_chunk_count")
    collection_count = store.count()

    if collection_count == 0:
        raise RuntimeError("The benchmark ChromaDB collection is empty.")

    if store.embedding_model != model_name:
        raise RuntimeError("Dataset and collection embedding models differ.")

    chunks = store.get_all_chunks()
    benchmark_chunks = [
        chunk for chunk in chunks
        if chunk.document_id == dataset["document_id"]
    ]
    benchmark_count = len(benchmark_chunks)

    if expected_count is not None and benchmark_count != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} chunks for the benchmark document, "
            f"found {benchmark_count}."
        )

    chunk_ids = {chunk.chunk_id for chunk in benchmark_chunks}
    for query in dataset["queries"]:
        for relevant_id in query["relevant_chunk_ids"]:
            if relevant_id not in chunk_ids:
                raise RuntimeError(
                    f"Gold label references a missing chunk: {relevant_id}"
                )

    print(f"Dataset: {dataset['dataset_name']}")
    print(f"Collection: {store_config['collection_name']}")
    print(f"Collection chunks: {collection_count}")
    print(f"Benchmark document chunks: {benchmark_count}")
    print(f"Queries: {len(dataset['queries'])}")
    print(f"Embedding model: {model_name}")

    # Build the three retrieval configurations.
    embedding_service = EmbeddingService(model_name=model_name)
    dense = ResearchRetriever(
        embedding_service=embedding_service,
        vector_store=store,
    )

    bm25_started = perf_counter()
    bm25 = BM25Retriever(benchmark_chunks)
    bm25_build_ms = (perf_counter() - bm25_started) * 1000

    hybrid = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
    )

    # Warm up the embedding model before measuring query latency.
    print("\nWarming up dense embedding model...")
    warmup_started = perf_counter()
    dense.retrieve("What is the Transformer architecture?", top_k=1)
    embedding_warmup_ms = (perf_counter() - warmup_started) * 1000

    configurations = {
        "dense": dense,
        "bm25": bm25,
        "hybrid": hybrid,
    }

    results = {}

    for name, retriever in configurations.items():
        print(f"\nEvaluating {name} retrieval...")
        results[name] = evaluate_dataset(
            retriever=retriever,
            queries=dataset["queries"],
            top_k=args.top_k,
            document_ids=[dataset["document_id"]],
        )

        print("Metrics:")
        for metric, value in results[name]["metrics"].items():
            print(f"  {metric}: {value:.4f}")

    report = {
        "dataset_name": dataset["dataset_name"],
        "paper_title": dataset["paper_title"],
        "document_id": dataset["document_id"],
        "embedding_model": model_name,
        "collection_name": store_config["collection_name"],
        "collection_chunk_count": collection_count,
        "benchmark_document_chunk_count": benchmark_count,
        "query_count": len(dataset["queries"]),
        "top_k": args.top_k,
        "hybrid_candidate_multiplier": 3,
        "hybrid_fusion": "reciprocal_rank_fusion",
        "embedding_warmup_ms": round(embedding_warmup_ms, 3),
        "embedding_warmup_excluded_from_query_latency": True,
        "bm25_build_ms": round(bm25_build_ms, 3),
        "bm25_build_excluded_from_query_latency": True,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "configurations": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n===== RETRIEVAL COMPARISON =====")
    print(f"{'Configuration':<15} {'R@1':>8} {'R@3':>8} {'R@5':>8} {'MRR':>8}")
    for name, result in results.items():
        metrics = result["metrics"]
        print(
            f"{name:<15}"
            f"{metrics['recall_at_1']:>8.4f}"
            f"{metrics['recall_at_3']:>8.4f}"
            f"{metrics['recall_at_5']:>8.4f}"
            f"{metrics['mean_reciprocal_rank']:>8.4f}"
        )

    print(f"\nEmbedding warm-up: {embedding_warmup_ms:.2f} ms (excluded)")
    print(f"BM25 index build: {bm25_build_ms:.2f} ms (excluded)")
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
