# ResearchPilot AI — Architecture Decision Records

This document records important technical decisions and their reasoning.

Status:
- Accepted: selected for the current architecture.
- Proposed: planned, but subject to implementation and evaluation.

## ADR-001: Python as the primary language

Status: Accepted

Decision:
Use Python as the primary implementation language.

Reasoning:
- Strong scientific and machine-learning ecosystem.
- Suitable libraries for PDF processing, retrieval and AI integration.
- Familiarity with Python supports maintainable development.

## ADR-002: Modular architecture

Status: Accepted

Decision:
Separate ingestion, processing, retrieval, agent, research intelligence, API and evaluation into distinct modules.

Reasoning:
- Makes components independently testable.
- Reduces coupling.
- Allows future components to be replaced without rewriting the application.

## ADR-003: Provider-independent model integration

Status: Accepted

Decision:
Define model-provider interfaces rather than coupling business logic to one vendor.

Reasoning:
- Supports Microsoft Foundry, other hosted APIs and local inference.
- Allows comparison of model quality, latency and cost.
- Prevents provider-specific dependencies from spreading throughout the codebase.

## ADR-004: ChromaDB for vector storage

Status: Proposed

Decision:
Evaluate ChromaDB as the initial vector database.

Reasoning:
- Python integration.
- Suitable for local development and retrieval experiments.
- Supports metadata-aware vector search.

Validation required:
- Retrieval correctness.
- Persistence behaviour.
- Metadata filtering.
- Performance on the evaluation dataset.

## ADR-005: SQLite for application metadata

Status: Proposed

Decision:
Use SQLite initially for document metadata and research workflow records.

Reasoning:
- Lightweight relational storage.
- No separate database server required for local development.
- Suitable for an initial single-user application.

## ADR-006: FastAPI and Streamlit

Status: Proposed

Decision:
Use FastAPI for backend services and Streamlit for the initial frontend.

Reasoning:
- Clear separation between application logic and presentation.
- Python-based development.
- Suitable for an initial demonstrable application.

## ADR-007: Controlled single-agent architecture

Status: Accepted

Decision:
Begin with one agent using explicitly defined tools.

Reasoning:
- Easier to test and observe.
- Reduces unnecessary orchestration complexity.
- Supports predictable execution and validation.

Additional agents will only be considered if evaluation demonstrates a real need.

## ADR-008: Evidence-linked research responses

Status: Accepted

Decision:
Preserve document identifiers, page numbers and source passages throughout the retrieval and answer pipeline.

Reasoning:
- Supports verification of paper-specific claims.
- Reduces unsupported generation.
- Enables citation-quality evaluation.

## ADR-009: Evaluate before optimizing

Status: Accepted

Decision:
Maintain a repeatable evaluation dataset and measure retrieval and answer quality before selecting optimizations.

Reasoning:
- Prevents unsupported claims about system performance.
- Makes configuration comparisons reproducible.
- Helps identify actual engineering bottlenecks.

## ADR-010: Microsoft Foundry as an optional integration

Status: Accepted

Decision:
Treat Microsoft Foundry as an optional model and agent integration rather than a mandatory infrastructure dependency.

Reasoning:
- Avoids requiring an Azure subscription for local development.
- Keeps the project usable with alternative providers.
- Allows Foundry integration to be demonstrated independently when available.

## ADR-011: Isolate experimental sparse-table detection

**Status:** Accepted

**Context:**

Scientific papers may contain sparse tables in which some rows omit values that are inherited from a reference row. Conventional row and column detection can incorrectly interpret these layouts or merge unrelated content.

During development, integrating an experimental sparse-table detector caused regressions in existing dense-table detection and incorrectly classified aligned prose as a table.

**Decision:**

Keep sparse-table detection isolated from the production detection pipeline until it demonstrates reliable structural recognition.

**Reasoning:**

- Protects existing dense-table detection behaviour.
- Prevents false-positive table candidates.
- Allows logical columns and empty cells to be inferred from reference rows.
- Encourages regression testing before integration.

**Validation required:**

- Correctly identify sparse rows and empty logical columns.
- Preserve reference-row column alignment.
- Reject ordinary aligned prose.
- Avoid merging unrelated sections or content.
- Pass all existing PDF table detector regression tests.
- Verify results against representative scientific PDFs.

**Current implementation status:**

Experimental. Sparse-table integration is not yet accepted into the production detection pipeline.
