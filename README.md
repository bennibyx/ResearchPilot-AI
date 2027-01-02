# ResearchPilot AI

**Evidence-grounded scientific research intelligence platform.**

ResearchPilot AI is an AI engineering project designed to help researchers retrieve, understand, summarize, and compare scientific literature using traceable evidence from original research papers.

The goal is to go beyond basic PDF question answering by combining document processing, hybrid retrieval, evidence-grounded generation, multi-paper analysis, semantic verification, and measurable evaluation.

## Project Status

**Current focus: Phase 5 — Multi-paper Research Intelligence**

| Area | Status |
|---|---|
| Python project foundation | Implemented |
| PDF ingestion and processing | Implemented |
| Embeddings and vector storage | Implemented |
| Dense and BM25 retrieval | Implemented |
| Hybrid retrieval with RRF | Implemented |
| Evidence-grounded RAG pipeline | Implemented |
| Retrieval evaluation | Implemented |
| Multi-paper comparison workflow | Implemented |
| Dimension-aware research retrieval | Implemented |
| PDF table structure detection | Implemented; complex layouts under development |
| Table-aware document chunking | Implemented |
| Semantic verification and evidence attribution | Implemented |
| Research context selection | Implemented |
| NLI evaluation infrastructure | Implemented |
| Evidence-grounded paper summarization | Implemented |
| Research gap exploration | Planned |
| Experiment planning | Planned |
| FastAPI and Streamlit application | Planned |

## Implemented Capabilities

### Document Ingestion

- PDF text extraction using PyMuPDF.
- Page-level text and source metadata preservation.
- PDF metadata extraction and validation.
- Extraction quality reporting.
- Detection of embedded images and potentially scanned pages.
- Password-protected PDF rejection.
- Configurable file-size and page-count limits.
- Text-native PDF table structure detection.
- Reconstructed table rows, column anchors, and cell mappings.
- Preservation of section labels and table headers.

### Processing and Retrieval

- Metadata-aware and section-aware chunking.
- Configurable chunk size and overlap.
- Table-aware chunking with repeated table headers.
- Sentence Transformer embeddings.
- Persistent ChromaDB vector storage.
- Dense semantic retrieval.
- BM25 keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Document-scoped retrieval and evidence context assembly.
- Dimension-aware research retrieval.
- Context selection and candidate prioritization experiments.

### Research Intelligence

- Evidence-grounded RAG pipeline.
- Source-aware evidence records.
- Multi-paper comparison workflow.
- Dimension-based research information retrieval.
- Structured extraction of paper-specific information.
- Evidence validation and coverage tracking.
- Local Ollama model-provider integration.
- Semantic verification of research comparison outputs.
- Evidence attribution and source-role classification.
- Conservative handling of insufficient or uncertain evidence.
- Semantic acceptance and comparison review-status workflows.
- Evidence-grounded paper summarization.
- NLI benchmark and evaluation infrastructure.
- Structured comparison and evaluation reporting.

Research comparisons distinguish source-supported information from incomplete evidence. Missing or uncertain evidence should not be presented as an established research finding.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Dependency management | uv |
| PDF processing | PyMuPDF |
| Data validation | Pydantic |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Keyword retrieval | BM25 |
| Model runtime | Ollama |
| Testing | Pytest |
| Optional model integration | Microsoft Foundry |

The model-provider and embedding layers are designed to remain modular.

## Architecture

The current processing flow:

1. PDF validation and ingestion.
2. Text extraction with page metadata.
3. PDF layout and table structure detection.
4. Metadata-aware and table-aware chunking.
5. Embedding generation.
6. Persistent vector storage.
7. Dense and keyword retrieval.
8. Hybrid ranking using RRF.
9. Dimension-aware candidate retrieval and context selection.
10. Evidence context assembly.
11. Evidence-grounded generation and paper summarization.
12. Structured multi-paper research comparison.
13. Semantic verification and evidence attribution.
14. Evaluation and reporting.

See [Architecture](docs/ARCHITECTURE.md) for the detailed design.

## Evaluation

### Retrieval Benchmark

**Experiment:** `phase5_retrieval_baseline_20261205`

**Run date:** December 5, 2026

The preliminary benchmark uses:

- One target scientific paper: *Attention Is All You Need*.
- 10 evaluation queries.
- 28 manually assigned relevant chunk identifiers.
- 55 chunks belonging to the benchmark paper.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.

### Measured Retrieval Results

| Metric | Dense | BM25 | Hybrid |
|---|---:|---:|---:|
| Recall@1 | 0.2783 | 0.1867 | 0.2117 |
| Recall@3 | 0.4733 | 0.4317 | 0.5233 |
| Recall@5 | 0.5883 | 0.7550 | 0.6717 |
| MRR | 0.6333 | 0.6567 | 0.6867 |
| Average latency (ms) | 11.0611 | 0.5607 | 9.4527 |

### Observations

- BM25 achieved the highest Recall@5.
- Hybrid retrieval achieved the highest Recall@3 and MRR.
- Dense retrieval did not perform best across all ranking metrics.
- Hybrid retrieval is promising, but does not outperform every alternative on every metric.

These results are preliminary. They do not establish general retrieval performance across scientific literature.

Additional Phase 5 evaluation work includes:

- Dimension relevance evaluation.
- Research context selection experiments.
- NLI benchmark and runner infrastructure.
- Semantic verification and evidence attribution.
- Paper-summary evaluation.
- Multi-paper comparison diagnostics.

Experimental results should be interpreted according to their individual datasets, evaluation methodology, and limitations.

See [Evaluation](docs/EVALUATION.md) for methodology, limitations, and experiment details.

## Automated Testing

**Latest verified full-suite result: January 2, 2027**

<details>
<summary>Full test suite — 977 passed</summary>

- Test framework: Pytest.
- Tests passed: 977.
- Tests failed: 0.

The complete available test suite completed successfully.

Run the suite locally:

```bash
uv run --group dev python -m pytest -q
```

</details>

## Current Limitations and Planned Work

- OCR for scanned documents.
- More robust reconstruction of complex scientific tables.
- Advanced figure extraction.
- Retrieval reranking experiments.
- Larger multi-paper retrieval benchmarks.
- Broader NLI evaluation and calibration.
- Citation precision evaluation.
- Answer faithfulness and completeness evaluation.
- Research gap exploration and hypothesis generation.
- Experiment and baseline planning.
- Reproducibility assessment.
- Agent execution tracing and observability.
- Complete FastAPI backend and Streamlit frontend.
- Deployment and continuous integration.

## Local Development

### Requirements

- Python 3.12+
- uv
- Git
- Ollama for local model inference workflows.

### Installation

```bash
uv sync --group dev
```

### Run Tests

```bash
uv run --group dev python -m pytest -q
```

Keep API keys and other secrets in environment variables. Never commit `.env` files or credentials.

## Research Integrity

ResearchPilot AI follows these principles:

- Link paper-specific factual claims to supporting source passages and page references wherever possible.
- Distinguish author-reported findings from inferred observations and proposed hypotheses.
- Mark insufficient evidence rather than inventing answers.
- Never fabricate citations, evaluation scores, metrics, or experimental findings.
- Treat uploaded research documents as untrusted input.
- Distinguish a paper's own contributions from prior work and background material when attributing evidence.

## Documentation

- [Project scope](docs/PROJECT_SCOPE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Technical decisions](docs/DECISIONS.md)
- [Development roadmap](docs/ROADMAP.md)
- [Evaluation methodology and results](docs/EVALUATION.md)
- [Security plan](docs/SECURITY.md)

---

## Licence

ResearchPilot AI is proprietary software. All rights reserved.

The source code is publicly available for viewing. Public availability does not grant permission to copy, modify, redistribute, or commercially exploit the project.

For licensing or commercial-use enquiries, contact the copyright owner.

*ResearchPilot AI is an actively developed engineering project. Features and evaluation results are updated as implementation and verification progress.*# ResearchPilot AI

**Evidence-grounded scientific research intelligence platform.**

ResearchPilot AI is an AI engineering project designed to help researchers retrieve, understand, summarize, and compare scientific literature using traceable evidence from original research papers.

The goal is to go beyond basic PDF question answering by combining document processing, hybrid retrieval, evidence-grounded generation, multi-paper analysis, semantic verification, and measurable evaluation.

## Project Status

**Current focus: Phase 5 — Multi-paper Research Intelligence**

| Area | Status |
|---|---|
| Python project foundation | Implemented |
| PDF ingestion and processing | Implemented |
| Embeddings and vector storage | Implemented |
| Dense and BM25 retrieval | Implemented |
| Hybrid retrieval with RRF | Implemented |
| Evidence-grounded RAG pipeline | Implemented |
| Retrieval evaluation | Implemented |
| Multi-paper comparison workflow | Implemented |
| Dimension-aware research retrieval | Implemented |
| PDF table structure detection | Implemented; complex layouts under development |
| Table-aware document chunking | Implemented |
| Semantic verification and evidence attribution | Implemented |
| Research context selection | Implemented |
| NLI evaluation infrastructure | Implemented |
| Evidence-grounded paper summarization | Implemented |
| Research gap exploration | Planned |
| Experiment planning | Planned |
| FastAPI and Streamlit application | Planned |

## Implemented Capabilities

### Document Ingestion

- PDF text extraction using PyMuPDF.
- Page-level text and source metadata preservation.
- PDF metadata extraction and validation.
- Extraction quality reporting.
- Detection of embedded images and potentially scanned pages.
- Password-protected PDF rejection.
- Configurable file-size and page-count limits.
- Text-native PDF table structure detection.
- Reconstructed table rows, column anchors, and cell mappings.
- Preservation of section labels and table headers.

### Processing and Retrieval

- Metadata-aware and section-aware chunking.
- Configurable chunk size and overlap.
- Table-aware chunking with repeated table headers.
- Sentence Transformer embeddings.
- Persistent ChromaDB vector storage.
- Dense semantic retrieval.
- BM25 keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Document-scoped retrieval and evidence context assembly.
- Dimension-aware research retrieval.
- Context selection and candidate prioritization experiments.

### Research Intelligence

- Evidence-grounded RAG pipeline.
- Source-aware evidence records.
- Multi-paper comparison workflow.
- Dimension-based research information retrieval.
- Structured extraction of paper-specific information.
- Evidence validation and coverage tracking.
- Local Ollama model-provider integration.
- Semantic verification of research comparison outputs.
- Evidence attribution and source-role classification.
- Conservative handling of insufficient or uncertain evidence.
- Semantic acceptance and comparison review-status workflows.
- Evidence-grounded paper summarization.
- NLI benchmark and evaluation infrastructure.
- Structured comparison and evaluation reporting.

Research comparisons distinguish source-supported information from incomplete evidence. Missing or uncertain evidence should not be presented as an established research finding.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Dependency management | uv |
| PDF processing | PyMuPDF |
| Data validation | Pydantic |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Keyword retrieval | BM25 |
| Model runtime | Ollama |
| Testing | Pytest |
| Optional model integration | Microsoft Foundry |

The model-provider and embedding layers are designed to remain modular.

## Architecture

The current processing flow:

1. PDF validation and ingestion.
2. Text extraction with page metadata.
3. PDF layout and table structure detection.
4. Metadata-aware and table-aware chunking.
5. Embedding generation.
6. Persistent vector storage.
7. Dense and keyword retrieval.
8. Hybrid ranking using RRF.
9. Dimension-aware candidate retrieval and context selection.
10. Evidence context assembly.
11. Evidence-grounded generation and paper summarization.
12. Structured multi-paper research comparison.
13. Semantic verification and evidence attribution.
14. Evaluation and reporting.

See [Architecture](docs/ARCHITECTURE.md) for the detailed design.

## Evaluation

### Retrieval Benchmark

**Experiment:** `phase5_retrieval_baseline_20261205`

**Run date:** December 5, 2026

The preliminary benchmark uses:

- One target scientific paper: *Attention Is All You Need*.
- 10 evaluation queries.
- 28 manually assigned relevant chunk identifiers.
- 55 chunks belonging to the benchmark paper.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.

### Measured Retrieval Results

| Metric | Dense | BM25 | Hybrid |
|---|---:|---:|---:|
| Recall@1 | 0.2783 | 0.1867 | 0.2117 |
| Recall@3 | 0.4733 | 0.4317 | 0.5233 |
| Recall@5 | 0.5883 | 0.7550 | 0.6717 |
| MRR | 0.6333 | 0.6567 | 0.6867 |
| Average latency (ms) | 11.0611 | 0.5607 | 9.4527 |

### Observations

- BM25 achieved the highest Recall@5.
- Hybrid retrieval achieved the highest Recall@3 and MRR.
- Dense retrieval did not perform best across all ranking metrics.
- Hybrid retrieval is promising, but does not outperform every alternative on every metric.

These results are preliminary. They do not establish general retrieval performance across scientific literature.

Additional Phase 5 evaluation work includes:

- Dimension relevance evaluation.
- Research context selection experiments.
- NLI benchmark and runner infrastructure.
- Semantic verification and evidence attribution.
- Paper-summary evaluation.
- Multi-paper comparison diagnostics.

Experimental results should be interpreted according to their individual datasets, evaluation methodology, and limitations.

See [Evaluation](docs/EVALUATION.md) for methodology, limitations, and experiment details.

## Automated Testing

**Latest verified full-suite result: January 2, 2027**

<details>
<summary>Full test suite — 977 passed</summary>

- Test framework: Pytest.
- Tests passed: 977.
- Tests failed: 0.

The complete available test suite completed successfully.

Run the suite locally:

```bash
uv run --group dev python -m pytest -q
```

</details>

## Current Limitations and Planned Work

- OCR for scanned documents.
- More robust reconstruction of complex scientific tables.
- Advanced figure extraction.
- Retrieval reranking experiments.
- Larger multi-paper retrieval benchmarks.
- Broader NLI evaluation and calibration.
- Citation precision evaluation.
- Answer faithfulness and completeness evaluation.
- Research gap exploration and hypothesis generation.
- Experiment and baseline planning.
- Reproducibility assessment.
- Agent execution tracing and observability.
- Complete FastAPI backend and Streamlit frontend.
- Deployment and continuous integration.

## Local Development

### Requirements

- Python 3.12+
- uv
- Git
- Ollama for local model inference workflows.

### Installation

```bash
uv sync --group dev
```

### Run Tests

```bash
uv run --group dev python -m pytest -q
```

Keep API keys and other secrets in environment variables. Never commit `.env` files or credentials.

## Research Integrity

ResearchPilot AI follows these principles:

- Link paper-specific factual claims to supporting source passages and page references wherever possible.
- Distinguish author-reported findings from inferred observations and proposed hypotheses.
- Mark insufficient evidence rather than inventing answers.
- Never fabricate citations, evaluation scores, metrics, or experimental findings.
- Treat uploaded research documents as untrusted input.
- Distinguish a paper's own contributions from prior work and background material when attributing evidence.

## Documentation

- [Project scope](docs/PROJECT_SCOPE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Technical decisions](docs/DECISIONS.md)
- [Development roadmap](docs/ROADMAP.md)
- [Evaluation methodology and results](docs/EVALUATION.md)
- [Security plan](docs/SECURITY.md)

---

## Licence

ResearchPilot AI is proprietary software. All rights reserved.

The source code is publicly available for viewing. Public availability does not grant permission to copy, modify, redistribute, or commercially exploit the project.

For licensing or commercial-use enquiries, contact the copyright owner.

*ResearchPilot AI is an actively developed engineering project. Features and evaluation results are updated as implementation and verification progress.*

