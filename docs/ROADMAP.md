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
- [ ] Create initial local Git commit.
- [ ] Create public GitHub repository after explicit approval.

## Phase 2 — PDF ingestion and document processing

- [x] Implement initial PDF text extraction.
- [x] Preserve page numbers.
- [x] Extract basic PDF metadata.
- [x] Classify basic extraction status.
- [x] Add six initial PDF ingestion tests.
- [ ] Add document quality validation.
- [ ] Test password-protected PDFs.
- [ ] Test metadata edge cases.
- [ ] Detect document sections.
- [ ] Implement section-aware document representation.
- [ ] Evaluate OCR for scanned documents.
- [ ] Add ingestion integration tests.

## Phase 3 — Embeddings, retrieval and RAG

- [ ] Define document and chunk identifiers.
- [ ] Implement configurable chunking.
- [ ] Define embedding-provider interface.
- [ ] Evaluate embedding models.
- [ ] Integrate vector storage.
- [ ] Implement semantic retrieval.
- [ ] Preserve evidence references.
- [ ] Establish retrieval evaluation dataset.
- [ ] Measure Recall@K and MRR.
- [ ] Experiment with hybrid retrieval.
- [ ] Evaluate reranking.
- [ ] Implement evidence-grounded RAG.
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
- [ ] Implement multi-paper comparison.
- [ ] Extract author-reported limitations.
- [ ] Compare datasets and methodologies.
- [ ] Compare reported metrics and baselines.
- [ ] Preserve evidence for comparison claims.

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

Current phase: Phase 1 documentation and Phase 2 ingestion.

Verified implementation:
- Python 3.12 environment.
- Initial PDF extraction.
- Page-number preservation.
- Basic metadata extraction.
- Basic extraction status classification.
- Six passing ingestion tests.

Current task: Complete and review project documentation.

Next recommended task: Finish evaluation and security documentation, verify the project files, then improve PDF ingestion quality.
