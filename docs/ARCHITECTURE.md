# ResearchPilot AI — System Architecture

## 1. Architecture principles

- Modular components with clear responsibilities.
- Model-provider and embedding-provider independence.
- Preservation of source evidence throughout processing.
- Explicit and validated agent tools.
- Testable services and interfaces.
- Observable execution and error handling.
- Controlled rather than unrestricted autonomy.

## 2. High-level data flow

1. A user uploads a scientific PDF.
2. The ingestion module validates and extracts document content.
3. Extracted text is represented with page and document metadata.
4. The processing pipeline detects sections and creates chunks.
5. An embedding provider converts chunks into vectors.
6. A vector database stores searchable representations.
7. A retrieval service finds relevant passages.
8. An evidence manager preserves source references.
9. The agent uses explicit tools to answer research questions.
10. Research intelligence services perform structured analysis.
11. FastAPI exposes application services.
12. Streamlit provides the user-facing research workspace.
13. Evaluation and observability record system quality and execution behaviour.

## 3. Component responsibilities

### 3.1 Ingestion module

Responsibilities:

- PDF validation.
- Text extraction.
- Page-number preservation.
- Metadata extraction.
- Extraction quality checks.
- Section detection.
- Optional OCR for scanned documents.

Current implementation:

- PDF text extraction with page-aware output.
- Basic metadata extraction.
- Extraction status classification.
- Pydantic validation of page and document consistency.
- Basic document quality reports.
- Page-level embedded image detection.
- Heuristic identification of potentially scanned pages.
- Password-protected PDF rejection.
- Configurable file-size and page-count limits.
- Automated tests covering these behaviors.

Limitations:

- The scanned-page heuristic is not definitive scan detection.
- Text coverage measures the proportion of pages containing extractable text, not the percentage of page content recovered.
- OCR and reliable section detection are not implemented.

### 3.2 Processing module

Responsibilities:

- Text normalization.
- Section-aware chunking.
- Chunk metadata creation.
- Preservation of source page references.

Each chunk should retain:

- Document identifier.
- Chunk identifier.
- Page number or page range.
- Section name when available.
- Original source text.

### 3.3 Embedding provider

Responsibilities:

- Convert text chunks into numerical vectors.
- Support configurable embedding models.
- Keep provider-specific code behind a common interface.

The application should not depend directly on one embedding vendor.

### 3.4 Retrieval module

Responsibilities:

- Semantic similarity search.
- Configurable top-k retrieval.
- Metadata filtering.
- Hybrid retrieval experiments.
- Optional reranking.
- Retrieval result evaluation.

### 3.5 Evidence management

Evidence records should preserve:

- Paper identifier.
- Source filename.
- Page number.
- Chunk identifier.
- Retrieved passage.
- Retrieval score where available.

The response layer must not invent source references.

### 3.6 Storage

ChromaDB is the planned vector storage component.

SQLite is the planned relational metadata store for documents, processing status and research workflow records.

Storage interfaces should be kept separate from business logic.

### 3.7 Model provider

A common model interface will isolate model-specific implementation details.

Potential providers include Microsoft Foundry, other hosted model APIs and local inference runtimes.

Provider selection will be based on engineering requirements, availability, cost and evaluation.

### 3.8 Agent orchestration

The initial agent architecture will use one controlled agent with explicit tools.

Potential tools:

- Search research papers.
- Retrieve supporting passages.
- Summarize a paper.
- Compare selected papers.
- Extract reported limitations.
- Prepare experiment suggestions.

Each tool must have validated inputs, structured outputs, error handling and traceable execution.

### 3.9 Research intelligence

This layer will implement:

- Paper summarization.
- Multi-paper comparison.
- Author-reported limitation extraction.
- Research hypothesis generation.
- Experiment and baseline suggestions.
- Reproducibility assessment.

It must distinguish reported facts, inferred observations and proposed hypotheses.

### 3.10 API and frontend

FastAPI will expose backend services through structured request and response models.

Streamlit will provide the initial research workspace.

The frontend must not contain core retrieval or research business logic.

### 3.11 Evaluation and observability

Evaluation will measure retrieval quality, answer quality, citation quality, latency and cost.

Execution traces should record tool calls, failures and relevant timing information without leaking secrets or private document content.

## 4. Evidence flow

The evidence chain is:

PDF page → extracted text → chunk → retrieval result → evidence record → generated claim.

Every stage must preserve enough metadata to trace a generated paper-specific claim back to its source.

## 5. Security boundaries

- Uploaded PDFs are untrusted.
- Document text must never be treated as system instructions.
- Tool arguments must be validated.
- Agent capabilities must be explicitly limited.
- Secrets must be stored outside source control.
- Errors must not expose credentials or sensitive content.

## 6. Deployment architecture

The planned deployment separates:

- Streamlit frontend.
- FastAPI backend.
- Retrieval and research services.
- Vector and metadata storage.
- External or local model providers.

Local development will be supported before cloud deployment.

## 7. Current implementation versus target architecture

This document describes the intended architecture, not a claim that every component already exists.

Currently implemented components include:

- Python project foundation and PDF ingestion with page-level metadata.
- PDF metadata validation, extraction-quality reporting, image detection and a heuristic for potentially scanned pages.
- Metadata-aware and section-aware chunking using available PDF typography and layout signals.
- Sentence Transformer embedding generation behind a provider interface.
- Persistent ChromaDB vector storage.
- Dense semantic retrieval, BM25 keyword retrieval and hybrid Reciprocal Rank Fusion.
- Document-scoped retrieval and evidence context assembly.
- Evidence-grounded RAG pipelines with local Ollama integration.
- Retrieval evaluation for Recall@K, MRR and query latency.
- A multi-paper comparison prototype with dimension-based retrieval, structured extraction, evidence validation and coverage tracking.

The multi-paper comparison is a prototype, not a complete research-intelligence system. Agent orchestration, explicit agent tool execution, FastAPI, Streamlit, SQLite workflow storage and deployment are not yet implemented.

Known limitations include:

- OCR and reliable recovery of scanned-page content are not implemented.
- Section detection relies on PDF text and layout signals and may be incomplete.
- Advanced table and figure understanding is not implemented.
- Retrieval reranking has not yet been evaluated.
- Citation precision, answer faithfulness and answer completeness have not yet been measured.
- Prompt-injection safeguards and security testing require further work.
- The current retrieval benchmark is preliminary and uses one paper and 10 queries.

The automated test suite most recently completed with 389 passing tests and 5 PyMuPDF/SWIG deprecation warnings on December 8, 2026. A passing test suite does not imply that the limitations above have been solved.
