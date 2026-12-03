# ResearchPilot AI — Evaluation Plan

## 1. Objective

Evaluate whether ResearchPilot retrieves relevant scientific evidence and generates accurate, complete and properly supported research answers.

Evaluation results must come from repeatable experiments. Scores must never be invented or estimated.

## 2. Evaluation dataset

Create a versioned dataset containing:

- Research questions.
- Relevant paper identifiers.
- Relevant passage or chunk identifiers.
- Expected supporting page numbers.
- Expected answer elements.
- Reference answers where appropriate.

Each evaluation example should be reviewed to ensure its expected evidence is correct.

## 3. Retrieval evaluation

### Recall@K

Measures whether relevant passages appear within the top K retrieved results.

Recall@K = Relevant passages retrieved in top K / Total relevant passages

### Mean Reciprocal Rank (MRR)

Measures how highly the first relevant result appears.

MRR = Mean of reciprocal ranks of the first relevant result for each query.

Evaluate multiple retrieval configurations using the same dataset.

## 4. Answer evaluation

### Citation precision

Measures whether cited passages actually support the claims they are attached to.

### Faithfulness

Measures whether generated claims are supported by retrieved evidence.

### Answer completeness

Measures whether the response addresses the important expected elements of the question.

Use human-reviewed examples alongside automated evaluation where appropriate.

## 5. Operational evaluation

Record:

- End-to-end query latency.
- Retrieval latency.
- Model response latency.
- Token usage where available.
- Cost per query where provider pricing and usage data are available.
- Tool execution failures.
- Document processing failures.

## 6. Experiments

Compare configurations systematically:

- Different chunk sizes and overlap settings.
- Different embedding models.
- Semantic retrieval versus hybrid retrieval.
- Retrieval with and without reranking.
- Different top-K values.

Change one major variable at a time where practical.

Use the same evaluation dataset for fair comparisons.

## 7. Result reporting

For every experiment, record:

- Experiment identifier.
- Date.
- Code version or Git commit.
- Dataset version.
- Configuration.
- Measured metrics.
- Relevant observations.
- Known limitations.

Do not report scores until the experiment has actually run.

## 8. Current status

Evaluation infrastructure and dataset are not yet implemented.

No retrieval, citation-quality or answer-quality scores are currently available.

The first evaluation dataset will be created after the retrieval pipeline is implemented.
