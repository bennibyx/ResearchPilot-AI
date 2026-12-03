# ResearchPilot AI

**Evidence-grounded scientific research intelligence platform.**

ResearchPilot AI aims to help researchers understand, retrieve, compare and investigate scientific literature using traceable evidence from original research papers.

## Project vision

Go beyond basic PDF question answering through document ingestion, retrieval-augmented generation, controlled AI agent tools, multi-paper analysis and measurable evaluation.

## Planned capabilities

- Scientific PDF ingestion and metadata extraction
- Page-level evidence preservation
- Semantic and hybrid retrieval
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
| Embeddings | Pluggable provider |
| Vector database | ChromaDB |
| Metadata database | SQLite |
| Backend | FastAPI |
| Frontend | Streamlit |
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

**Phase 1 complete — Phase 2 PDF ingestion in progress.**

Implemented:
- Python 3.12 project environment and dependency management
- Modular project structure and local Git repository
- PDF text extraction with page-number preservation
- Basic PDF metadata extraction
- Extraction status classification
- Pydantic document and page validation
- Document quality reports and page-level image detection
- Heuristic identification of potentially scanned pages
- Password-protected PDF rejection
- Configurable file-size and page-count limits
- 35 passing automated tests

Not yet implemented:
- OCR for scanned documents
- Reliable section detection and section-aware processing
- Document chunking and embeddings
- Vector storage and semantic retrieval
- Hybrid retrieval and reranking
- Evidence-grounded RAG
- AI agent orchestration
- Multi-paper research intelligence
- Frontend and backend integration

## Local development

Requirements: Python 3.12+, uv and Git.

Install dependencies and run tests:

    uv sync
    uv run pytest -v

## Research integrity

Distinguish between author-reported findings, inferred observations and proposed hypotheses. Paper-specific factual claims should link to supporting passages and page references wherever possible.

Never fabricate citations, metrics or experimental results.

## Evaluation

Planned metrics:
- Retrieval Recall@K
- Mean Reciprocal Rank
- Citation precision
- Answer faithfulness
- Answer completeness
- Query latency
- Cost per query

No evaluation scores will be reported until experiments have actually been run.

## Security

Uploaded research documents are untrusted input. Planned safeguards include input validation, controlled tool interfaces, secret management and prompt-injection protection.

## Documentation

- [Project scope](docs/PROJECT_SCOPE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Technical decisions](docs/DECISIONS.md)
- [Development roadmap](docs/ROADMAP.md)
- [Evaluation plan](docs/EVALUATION.md)
- [Security plan](docs/SECURITY.md)
