# ResearchPilot AI — Evaluation

## 1. Objective

Evaluate whether ResearchPilot retrieves relevant scientific evidence and eventually generates accurate, complete and properly supported research answers.

All reported metrics must come from repeatable experiments. Never invent or estimate evaluation scores.

## 2. Current retrieval evaluation dataset

The first implemented retrieval benchmark uses:

| Property | Value |
|---|---|
| Dataset | `attention_is_all_you_need_retrieval_v2` |
| Source paper | Attention Is All You Need |
| Dataset file | `data/evaluation/attention_is_all_you_need_v2.json` |
| Number of queries | 10 |
| Relevant chunk identifiers | 28 |
| Indexed chunks | 55 |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector collection | `attention_is_all_you_need_v2` |

The dataset contains research questions and manually assigned relevant chunk identifiers.

This is a preliminary, single-paper benchmark. It is not representative of retrieval performance across the wider scientific literature.

## 3. Retrieval metrics

### Recall@K

Measures the proportion of relevant passages retrieved within the top K results.

Recall@K = Relevant passages retrieved in top K / Total relevant passages

### Mean Reciprocal Rank (MRR)

Measures the ranking position of the first relevant result.

MRR is the mean reciprocal rank of the first relevant result across evaluation queries.

### Query latency

Measures retrieval query execution time in milliseconds.

The reported latency excludes dense embedding model warm-up and BM25 index construction.

## 4. Retrieval configurations

Three retrieval approaches are evaluated using the same dataset:

- **Dense retrieval:** semantic similarity using vector embeddings.
- **BM25:** lexical retrieval using term-frequency and inverse-document-frequency scoring.
- **Hybrid retrieval:** combines dense and BM25 rankings using Reciprocal Rank Fusion (RRF).

## 5. Measured results

**Report file:** `data/evaluation/reports/phase5_retrieval_baseline_20261205.json`

**Run date:** 2026-12-05

The report records the `attention_is_all_you_need_v2` collection, containing 152 chunks at evaluation time. The benchmark target paper contributes 55 chunks.


| Metric | Dense | BM25 | Hybrid |
|---|---:|---:|---:|
| Recall@1 | 0.2783 | 0.1867 | 0.2117 |
| Recall@3 | 0.4733 | 0.4317 | 0.5233 |
| Recall@5 | 0.5883 | 0.7550 | 0.6717 |
| MRR | 0.6333 | 0.6567 | 0.6867 |
| Average latency (ms) | 11.0611 | 0.5607 | 9.4527 |
| Median latency (ms) | 10.1576 | 0.4841 | 9.5701 |

### Observations

- Dense retrieval achieved the highest Recall@1.
- BM25 achieved the highest Recall@5 and lowest average query latency.
- Hybrid retrieval achieved the highest Recall@3 and MRR.
- No configuration performed best on every metric. Hybrid retrieval is promising for this dataset, but broader evaluation is needed.

Dense model warm-up is excluded from reported query latency.

BM25 index construction is excluded from reported query latency.

### Limitations

- Only one scientific paper was evaluated.
- The dataset contains only 10 queries.
- Relevant chunk labels are limited to this paper and dataset version.
- Results may change with different papers, query distributions, chunking configurations and embedding models.
- These results do not establish general retrieval quality or answer-generation quality.
- Citation precision, answer faithfulness and answer completeness have not yet been evaluated.

Do not generalize these preliminary measurements to larger research collections.

## 6. Reproducing the experiment

From the project root, run:

    uv run --group dev python scripts/compare_retrieval.py

The script evaluates dense, BM25 and hybrid retrieval and writes the comparison report to:

    data/evaluation/reports/attention_is_all_you_need_v2_comparison.json

The experiment uses the versioned evaluation dataset and its existing vector collection.

## 7. Evaluation infrastructure

Implemented:

- Versioned retrieval evaluation dataset.
- Recall@K calculation.
- Mean Reciprocal Rank calculation.
- Retrieval evaluation runner.
- Dense retrieval evaluation.
- BM25 retrieval evaluation.
- Hybrid retrieval evaluation using RRF.
- Query latency measurement.
- JSON result reporting.
- Automated tests for evaluation and retrieval components.

Not yet evaluated:

- Citation precision.
- Answer faithfulness.
- Answer completeness.
- End-to-end model response latency.
- Token usage and cost per query.
- Multi-paper retrieval generalization.

## 8. Future experiments

Planned experiments:

- Multiple research papers and larger query datasets.
- Different chunk sizes and overlap settings.
- Alternative embedding models.
- Hybrid retrieval parameter tuning.
- Retrieval with and without reranking.
- Citation quality and answer faithfulness evaluation.
- Retrieval performance under larger document collections.

Change one major variable at a time where practical and preserve dataset versions for fair comparisons.

## 9. Reporting requirements

For every experiment, record:

- Experiment identifier and date.
- Code version or Git commit.
- Dataset version.
- Retrieval configuration.
- Measured metrics.
- Relevant observations.
- Known limitations.

Never report scores until the experiment has actually run.
