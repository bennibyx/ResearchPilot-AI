# ResearchPilot AI

**Evidence-grounded scientific research intelligence platform.**

ResearchPilot AI is an AI engineering project designed to help researchers retrieve, understand, and compare scientific literature using traceable evidence from original research papers.

The goal is to go beyond basic PDF question answering by combining document processing, hybrid retrieval, evidence-grounded generation, multi-paper analysis, and measurable evaluation.

## Project status

**Current focus: Phase 5 — Multi-paper research intelligence**

| Area | Status |
|---|---|
| Python project foundation | Implemented |
| PDF ingestion and processing | Implemented |
| Embeddings and vector storage | Implemented |
| Dense and BM25 retrieval | Implemented |
| Hybrid retrieval with RRF | Implemented |
| Evidence-grounded RAG pipeline | Implemented |
| Retrieval evaluation | Implemented |
| Multi-paper comparison prototype | Implemented |
| Research gap exploration | Planned |
| Experiment planning | Planned |
| FastAPI and Streamlit application | Planned |

## Implemented capabilities

### Document ingestion
- PDF text extraction using PyMuPDF.
- Page-level text and source metadata preservation.
- PDF metadata extraction and validation.
- Extraction quality reporting.
- Detection of embedded images and potentially scanned pages.
- Password-protected PDF rejection.
- Configurable file-size and page-count limits.

### Processing and retrieval
- Metadata-aware and section-aware chunking.
- Configurable chunk size and overlap.
- Sentence Transformer embeddings.
- Persistent ChromaDB vector storage.
- Dense semantic retrieval.
- BM25 keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Document-scoped retrieval and evidence context assembly.

### Research intelligence
- Evidence-grounded RAG pipeline.
- Source-aware evidence records.
- Multi-paper comparison workflow.
- Dimension-based research information retrieval.
- Structured extraction of paper-specific information.
- Evidence validation and coverage tracking.
- Local Ollama model-provider integration.

Research comparisons distinguish source-supported information from incomplete evidence. Missing evidence should not be presented as an established research finding.

## Technology stack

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
3. Metadata-aware chunking.
4. Embedding generation.
5. Persistent vector storage.
6. Dense and keyword retrieval.
7. Hybrid ranking using RRF.
8. Evidence context assembly.
9. Evidence-grounded answer generation.
10. Structured multi-paper research comparison.
11. Evaluation and reporting.

See [Architecture](docs/ARCHITECTURE.md) for the detailed design.

## Evaluation

### Latest retrieval benchmark

**Experiment:** `phase5_retrieval_baseline_20261205`

**Run date:** December 5, 2026

The preliminary benchmark uses:
- One target scientific paper: *Attention Is All You Need*.
- 10 evaluation queries.
- 28 manually assigned relevant chunk identifiers.
- 55 chunks belonging to the benchmark paper.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.

### Measured retrieval results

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

See [Evaluation](docs/EVALUATION.md) for methodology, limitations, and experiment details.

## Automated testing

<details>
<summary>Latest verified test result — December 8, 2026</summary>

**389 tests passed**

- Test framework: Pytest
- Warnings: 5 PyMuPDF/SWIG deprecation warnings
- Full regression suite completed successfully.

Run the suite locally:

```bash
uv run --group dev python -m pytest -q
```

</details>

## Current limitations and planned work

- OCR for scanned documents.
- Advanced table and figure extraction.
- Retrieval reranking experiments.
- Larger multi-paper retrieval benchmarks.
- Citation precision evaluation.
- Answer faithfulness and completeness evaluation.
- Research gap exploration and hypothesis generation.
- Experiment and baseline planning.
- Reproducibility assessment.
- Agent execution tracing and observability.
- Complete FastAPI backend and Streamlit frontend.
- Deployment and continuous integration.

## Local development

Requirements:
- Python 3.12+
- uv
- Git
- Ollama for local model inference workflows.

Install dependencies:

```bash
uv sync --group dev
```

Run tests:

```bash
uv run --group dev python -m pytest -q
```

Keep API keys and other secrets in environment variables. Never commit `.env` files or credentials.

## Research integrity

ResearchPilot AI follows these principles:

- Link paper-specific factual claims to supporting source passages and page references wherever possible.
- Distinguish author-reported findings from inferred observations and proposed hypotheses.
- Mark insufficient evidence rather than inventing answers.
- Never fabricate citations, evaluation scores, metrics, or experimental findings.
- Treat uploaded research documents as untrusted input.

## Documentation

- [Project scope](docs/PROJECT_SCOPE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Technical decisions](docs/DECISIONS.md)
- [Development roadmap](docs/ROADMAP.md)
- [Evaluation methodology and results](docs/EVALUATION.md)
- [Security plan](docs/SECURITY.md)

---

*ResearchPilot AI is an actively developed engineering project. Features and evaluation results are updated as implementation and verification progress.*
