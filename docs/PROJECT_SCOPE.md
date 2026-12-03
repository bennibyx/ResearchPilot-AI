# ResearchPilot AI — Project Scope

## 1. Mission

Build an evidence-grounded scientific research intelligence platform that helps users understand, retrieve, compare and investigate scientific literature.

The platform must go beyond basic PDF question answering. It should combine reliable document processing, advanced retrieval, controlled AI tools, research analysis and measurable evaluation.

## 2. Problem statement

Researchers often need to read multiple papers, locate supporting evidence, compare methodologies, identify limitations and plan follow-up experiments.

A basic PDF chatbot may produce plausible answers without reliably preserving page-level evidence or distinguishing author-reported findings from model-generated interpretations.

ResearchPilot aims to address these problems through traceable evidence and structured research workflows.

## 3. Target capabilities

### 3.1 Scientific document ingestion

- Accept research PDFs.
- Extract text while preserving page numbers.
- Extract available document metadata.
- Detect empty pages and poor extraction quality.
- Identify document sections where possible.
- Handle scanned PDFs through an optional OCR pipeline.
- Validate documents before downstream processing.

### 3.2 Retrieval and evidence management

- Implement configurable text chunking.
- Generate embeddings through a replaceable provider interface.
- Store and retrieve document chunks.
- Support semantic retrieval.
- Experiment with hybrid retrieval and reranking.
- Preserve paper identifiers, page numbers and source passages.

### 3.3 Research question answering

- Answer questions using retrieved paper evidence.
- Link paper-specific claims to supporting passages.
- Indicate when evidence is insufficient.
- Distinguish reported findings from inferred observations.
- Avoid unsupported claims and fabricated citations.

### 3.4 Multi-paper research intelligence

- Summarize individual papers.
- Compare research objectives and methodologies.
- Compare datasets, baselines and reported metrics.
- Extract author-reported limitations.
- Identify similarities and differences across papers.
- Generate clearly labelled research hypotheses.
- Suggest experiments and relevant baselines.
- Assess reproducibility information.

### 3.5 Controlled AI agent

- Use explicit, well-defined tools.
- Validate structured tool inputs and outputs.
- Handle failures and invalid requests.
- Maintain execution traces.
- Require evidence for paper-specific claims.
- Avoid unnecessary autonomous actions.

### 3.6 Research workflow

- Organize uploaded papers.
- Maintain document and processing metadata.
- Support repeatable research queries.
- Preserve evaluation datasets and experiment results.

## 4. Non-functional requirements

- Modular architecture.
- Provider-independent model integration.
- Python type hints and Pydantic validation.
- Unit and integration testing.
- Structured logging and error handling.
- Secure environment configuration.
- Reproducible installation.
- Evidence traceability.
- Measurable retrieval and answer quality.
- Reasonable latency and cost.

## 5. Research integrity

Every paper-specific factual claim should be supported by source passages and page references wherever possible.

The system must distinguish:

1. Reported findings: explicitly stated by paper authors.
2. Inferred observations: conclusions derived from available evidence.
3. Proposed hypotheses: ideas generated for future investigation.

Research gaps must be presented as hypotheses requiring verification, not established facts.

Evaluation metrics and experimental results must never be fabricated.

## 6. Security requirements

- Treat uploaded PDFs as untrusted input.
- Validate file types and document processing operations.
- Protect against prompt injection in document content.
- Validate agent tool arguments.
- Keep credentials outside source control.
- Avoid exposing private document content in logs.
- Restrict tools to explicitly permitted operations.

## 7. Non-goals

The initial project will not attempt to:

- Replace human scientific judgment.
- Guarantee that generated research hypotheses are novel.
- Automatically establish scientific truth.
- Train a foundation model from scratch.
- Execute unrestricted autonomous agents.
- Claim reproducibility without sufficient experimental evidence.

## 8. Portfolio-ready definition

The project can be considered portfolio-ready when it has:

- A working PDF ingestion pipeline.
- Page-aware retrieval with evidence references.
- A functioning research question-answering workflow.
- Multi-paper comparison and limitation extraction.
- A controlled agent with validated tools.
- Repeatable evaluation results.
- Unit and integration tests.
- Security and error-handling documentation.
- A usable frontend and backend.
- Clear setup instructions and a demonstrable deployment.
