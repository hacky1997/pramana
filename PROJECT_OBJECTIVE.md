# Project Objective

## Current Goal
Build an agentic RAG system suitable for demonstrating production-oriented
AI engineering and GenAI architecture capability.

## Current State
As of 2026-12-08 the system serves a knowledge base of 1,873 real documents (67,789 chunks):
462 commercial contracts, 150 merger agreements, 95 NDAs and 7 privacy policies from
LegalBench-RAG, the 100 IPC sections of IL-TUR, and the 1,059 sections of the BNS, BNSS and BSA.
Measured results are in the README and in `docs/engagement/`; open problems are listed under
"Known limitations" in the README.

## Future Target
The architecture should be capable of evolving toward:
- millions of documents
- heterogeneous document formats
- cross-domain retrieval
- high concurrency
- continuous ingestion and updates
- production observability
- automated evaluation
- secure tool execution
- OSS distribution

## Primary Design Goals
- Retrieval quality
- Grounded generation
- Reliability
- Scalability
- Security
- Observability
- Evaluation
- Maintainability
- Cost efficiency

## Architectural Philosophy
Avoid unnecessary complexity.
Prefer measurable engineering improvements over technology adoption for its own sake.