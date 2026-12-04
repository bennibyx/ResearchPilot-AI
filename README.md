# ResearchPilot AI

**Evidence-grounded scientific research intelligence platform.**

ResearchPilot AI aims to help researchers understand, retrieve, compare and investigate scientific literature using traceable evidence from original research papers.

## Project vision

Go beyond basic PDF question answering through document ingestion, retrieval-augmented generation, controlled AI agent tools, multi-paper analysis and measurable evaluation.

## Planned capabilities

- Scientific PDF ingestion and metadata extraction
- Page-level evidence preservation
- Section-aware document chunking
- Dense semantic retrieval
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- Evidence-grounded research question answering
- Multi-paper comparison
- Author-reported limitation extraction
- Clearly labelled research hypotheses
- Experiment and baseline suggestions
- Reproducibility assessment
- Agent execution tracing
- Retrieval and answer evaluation

## Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| PDF processing | PyMuPDF |
| Validation | Pydantic |
| Embeddings | Sentence Transformers / pluggable provider |
| Vector database | ChromaDB |
| Metadata database | SQLite (planned integration) |
| Backend | FastAPI (planned) |
| Frontend | Streamlit (planned) |
| Testing | Pytest |
| CI | GitHub Actions |

Microsoft Foundry is an optional model-provider integration, not a mandatory dependency.

## Architecture

1. Document ingestion and processing
2. Retrieval and evidence management
3. Model-provider abstraction
4. Controlled agent orchestration
5. Research intelligence services
6. FastAPI application
7. Streamlit research workspace
8. Evaluation and observability

See [Architecture](docs/ARCHITECTURE.md).

## Current development status

**Phase 1 complete. Phase 2 core PDF ingestion complete. Phase 3 retrieval and RAG infrastructure in progress.**

### Implemented

- Python 3.12 project environment and dependency management
- Modular project structure
- PDF text extraction with page-number preservation
- PDF metadata extraction
- Extraction status classification
- Pydantic document and page validation
- Document quality reports and page-level image detection
- Heuristic identification of potentially scanned pages
- Password-protected PDF rejection
- Configurable file-size and page-count limits
- Structured PDF text-block extraction with coordinates
- Metadata-aware and section-aware document chunking
- Embedding service with validation
- Persistent ChromaDB vector storage
- Dense semantic retrieval
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- Retrieval evaluation metrics and benchmark runner
- Dense, BM25 and hybrid comparison script
- Versioned single-paper retrieval evaluation dataset

### Latest verification

- Full automated test suite: **158 passed**
- Non-failing warnings: 5 PyMuPDF/SWIG deprecation warnings
- Retrieval benchmark: successfully executed on 2026-12-04

The current retrieval benchmark evaluates 10 queries against 55 chunks from one scientific paper. Results are preliminary and should not be generalized to larger collections.

See [Evaluation](docs/EVALUATION.md) for measured metrics, methodology and limitations.

### Not yet implemented

- OCR for scanned documents
- Advanced table and figure extraction
- Cross-paper retrieval evaluation
- Reranking evaluation
- Evidence-grounded RAG answer generation
- AI agent orchestration
- Multi-paper research intelligence
- Research gap and experiment planning workflows
- Complete FastAPI and Streamlit integration
- Citation precision and answer faithfulness evaluation

## Local development

Requirements: Python 3.12+, uv and Git.

Install dependencies and run tests:

    uv sync

    uv run pytest -v

Alternatively, in the configured project environment:

    PYTHONPATH=src .venv/bin/python -m pytest -q

## Research integrity

Distinguish between author-reported findings, inferred observations and proposed hypotheses. Paper-specific factual claims should link to supporting passages and page references.

Never fabricate citations, metrics or experimental results.

## Evaluation

Current retrieval metrics:

- Recall@K
- Mean Reciprocal Rank
- Query latency

Planned answer and operational metrics:

- Citation precision
- Answer faithfulness
- Answer completeness
- End-to-end latency
- Cost per query

No evaluation scores should be reported unless experiments have actually been run.

## Security

Uploaded research documents are untrusted input. Planned safeguards include input validation, controlled tool interfaces, secret management and prompt-injection protection.

## Documentation

- [Project scope](docs/PROJECT_SCOPE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Technical decisions](docs/DECISIONS.md)
- [Development roadmap](docs/ROADMAP.md)
- [Evaluation](docs/EVALUATION.md)
- [Security plan](docs/SECURITY.md)
