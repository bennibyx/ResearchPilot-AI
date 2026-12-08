# ResearchPilot AI — Development Roadmap

This roadmap tracks implementation progress. A task is complete only after its implementation or verification has been demonstrated.

## Phase 1 — Foundation and environment

- [x] Initialize Python project.
- [x] Configure Python 3.12 environment.
- [x] Configure uv and dependency management.
- [x] Initialize local Git repository.
- [x] Create modular source directories.
- [x] Configure pytest.
- [x] Add initial project README.
- [x] Document project scope.
- [x] Document system architecture.
- [x] Record technical decisions.
- [ ] Review all project documentation.
- [x] Create initial local Git commit.
- [ ] Create public GitHub repository after explicit approval.

## Phase 2 — PDF ingestion and document processing

- [x] Implement PDF text extraction.
- [x] Preserve page numbers.
- [x] Extract basic PDF metadata.
- [x] Classify extraction status.
- [x] Implement Pydantic document and page validation.
- [x] Implement basic document quality reports.
- [x] Detect page-level embedded images.
- [x] Add a heuristic for potentially scanned pages.
- [x] Test password-protected PDF rejection.
- [x] Implement configurable file-size and page-count limits.
- [x] Add automated PDF reader and model tests (35 passing).
- [ ] Test additional metadata edge cases.
- [x] Detect document sections (typography/layout-based detection).
- [x] Implement section-aware document representation.
- [ ] Evaluate OCR for scanned documents.
- [ ] Add ingestion integration tests.

## Phase 3 — Embeddings, retrieval and RAG

- [x] Define document and chunk identifiers.
- [x] Implement configurable chunking.
- [x] Define embedding-provider interface.
- [ ] Evaluate embedding models.
- [x] Integrate vector storage.
- [x] Implement semantic retrieval.
- [x] Preserve evidence references.
- [x] Establish retrieval evaluation dataset.
- [x] Measure Recall@K and MRR (preliminary single-paper benchmark).
- [x] Experiment with hybrid retrieval (dense + BM25 + RRF).
- [ ] Evaluate reranking.
- [x] Implement evidence-grounded RAG.
- [ ] Measure citation precision and answer faithfulness.

## Phase 4 — Agent orchestration and tools

- [ ] Define agent input and output schemas.
- [ ] Define explicit tool interfaces.
- [ ] Implement paper search and passage retrieval tools.
- [ ] Implement structured tool validation.
- [ ] Add tool error handling.
- [ ] Add execution tracing.
- [ ] Integrate a model provider.
- [ ] Evaluate agent behaviour.

## Phase 5 — Multi-paper research intelligence

- [ ] Implement paper summarization.
- [x] Implement multi-paper comparison (prototype; semantic support still needs manual audit).
- [ ] Extract author-reported limitations.
- [x] Compare datasets and methodologies (prototype; evidence quality requires further validation).
- [x] Compare reported metrics and baselines (prototype; evidence quality requires further validation).
- [x] Preserve evidence for comparison claims (citation resolution implemented; semantic support not yet automated).

## Phase 6 — Research exploration

- [ ] Generate clearly labelled research hypotheses.
- [ ] Identify potential research gaps for human verification.
- [ ] Suggest experiments and baselines.
- [ ] Assess reproducibility information.
- [ ] Distinguish evidence from proposed ideas.

## Phase 7 — Backend and frontend integration

- [ ] Implement FastAPI application.
- [ ] Define validated API request and response models.
- [ ] Implement Streamlit research workspace.
- [ ] Connect frontend to backend.
- [ ] Add document and query workflows.
- [ ] Add useful error and loading states.

## Phase 8 — Evaluation, security and reliability

- [ ] Maintain a versioned evaluation dataset.
- [ ] Measure retrieval Recall@K and MRR.
- [ ] Measure citation precision.
- [ ] Evaluate faithfulness and completeness.
- [ ] Measure latency and cost per query.
- [ ] Add prompt-injection safeguards.
- [ ] Validate uploaded documents.
- [ ] Add unit and integration test coverage.
- [ ] Configure automated CI.
- [ ] Document limitations and known failure cases.

## Phase 9 — Deployment and portfolio presentation

- [ ] Prepare reproducible installation instructions.
- [ ] Deploy the application.
- [ ] Add a demonstrable example research workflow.
- [ ] Document architecture and design decisions.
- [ ] Publish measured evaluation results.
- [ ] Prepare a project demonstration.
- [ ] Review the project for interview readiness.

## Current development checkpoint

Current phase: Phase 5 — Multi-paper research intelligence prototype.

Verified implementation:

- Python project foundation and PDF ingestion with page-level metadata.
- Metadata-aware and section-aware chunking.
- Sentence Transformer embeddings and persistent ChromaDB storage.
- Dense, BM25 and hybrid retrieval using Reciprocal Rank Fusion.
- Evidence context assembly and evidence-grounded RAG.
- Versioned retrieval evaluation with Recall@K, MRR and query latency.
- Multi-paper comparison prototype with dimension-based retrieval.
- Structured paper-specific extraction, evidence validation and coverage tracking.
- Full automated test suite: 389 passed, 5 deprecation warnings (verified December 8, 2026).

Current task: Align project documentation, review the complete Git changes and prepare a clean milestone commit.

Next recommended task: Strengthen multi-paper comparison evaluation and evidence-quality measurements.
