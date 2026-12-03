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

- Initial PDF text extraction.
- Basic metadata extraction.
- Page-aware output.
- Basic extraction status classification.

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

Currently implemented components are limited to the initial Python project structure and PDF ingestion functionality. Retrieval, embeddings, agent orchestration, API, frontend and deployment remain future milestones.
