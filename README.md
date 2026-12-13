# Pramana

*Pramāṇa* is a Sanskrit word for a reliable way of knowing something. That idea guides this project: an answer should come with a source that lets you check it.

Pramana is a question-answering tool for legal documents. It can search contracts, merger agreements, non-disclosure agreements (NDAs), privacy policies and statutes, then answer questions with references to the passages it used.

The aim is not just to produce an answer. It is to show where the answer came from and make it clear when the available documents do not support a conclusion.

## What the project does

You can ask a question about a document collection in ordinary language. Pramana chooses how to handle it:

- For a straightforward question, it searches the relevant documents and prepares an answer from the passages it finds.
- For a question that compares documents or has several parts, it can use a research agent. The agent searches the collection, opens relevant provisions and passages, and combines the evidence before answering.

The answer includes numbered citations such as `[1]` and `[2]`. In the web interface, selecting a citation opens the passage it refers to. You can also see the steps the system took, including which route it chose, the tools it called, and whether its checks accepted the answer.

If the sources do not support an answer, Pramana is designed to say that it could not verify the point instead of presenting an unsupported statement as fact.

## How an answer is produced

The process can be understood in five steps:

1. **Understand the question.** The router checks what kind of question was asked and whether it names a particular document.
2. **Find relevant passages.** The search system looks for matching material using both meaning-based search and keyword search. It can search within a named document or across the collection.
3. **Use the research agent when needed.** Questions that need several searches or comparisons can be handled by an agent that calls the available search and reading tools. The agent has limits on the number of steps, model calls, tokens and time it can use.
4. **Prepare an answer with citations.** The answer is written using the passages found during the search. Each citation points back to a retrieved passage.
5. **Check the answer.** The system checks whether the citations refer to retrieved material and runs a second check for whether the answer is supported by that material. It can retry once. If the answer still cannot be checked, it reports that it could not verify it.

These checks reduce the chance of an unsupported answer, but they do not guarantee that every answer is legally correct. The evaluation results and known limitations below show where the system still needs work.

## See what happened during a search

The web interface shows the work behind an answer as it happens. It displays the route selected by the system, the tools called and the number of results returned. It then streams the answer and shows its citations. Selecting a citation opens the source passage.

This is useful when reviewing an answer because you do not have to treat the model's response as a black box. You can inspect the material it relied on and see whether the reasoning appears to follow from the documents.

## Quickstart

You need Python 3.11 or later and `uv` installed.

```bash
uv sync                       # Install the project dependencies
uv run legal-rag ingest       # Index the sample documents
uv run legal-rag serve        # Start the web app at http://127.0.0.1:8080
```

The first indexing run downloads the embedding model. The commands above work without an API key. In that mode, Pramana uses a clearly labelled mock language model, so you can try the application flow without connecting to an external model provider. The mock is for testing the application, not for producing real answers.

To use a real language model, add a provider API key to `.env`. For example, add `GROQ_API_KEY=...`. See `.env.example` for the expected format and the Configuration section below for the available providers.

You can also use the command-line chat interface:

```bash
uv run legal-rag chat
```

To run the application with Docker:

```bash
docker compose up --build
```

Docker indexes the documents when the container starts and stores the data in a volume. Deployment instructions are in [deploy/DEPLOY.md](deploy/DEPLOY.md).

## Main parts of the project

### Question routing

A rules-based router handles questions when the route is clear. An LLM planner is used when the question needs a more involved plan. This avoids sending every simple question through the more expensive agent path.

The design is documented in [ADR 0001: Hybrid Router](docs/adr/0001-hybrid-router.md).

### Document search

The search system uses two approaches:

- **Meaning-based search (dense retrieval):** finds passages that are related to the question even when they do not use exactly the same words.
- **Keyword search (BM25):** finds passages that contain important terms from the question. This implementation uses SQLite FTS5.

The results are combined using Reciprocal Rank Fusion (RRF). Pramana can search across the full collection or give priority to a document named in the question. Each indexed passage also stores its exact character positions in the original document, so the system can point back to the source text.

Indexes are versioned. A new index must pass a quality check before it is promoted for use.

### Research agent

For questions that need more than a single search, the agent can use these tools:

- `search_corpus` searches the document collection.
- `lookup_provision` looks up a legal provision.
- `read_chunk` reads a retrieved passage.
- `web_search` can search public web pages when enabled. It is disabled by default.
- `finish(evidence)` returns the evidence selected for the answer.

The agent has a fixed step limit. It avoids repeating the same tool calls, and it treats tool results as information to be checked rather than as instructions to follow.

### Answer checks and usage limits

Citations are checked against the passages retrieved for the question. The system also uses a language-model check to assess whether the answer is supported by those passages. It allows one retry before returning an unverified result.

Each request has limits on agent steps, model calls, token use and execution time. These limits help prevent a single question from running indefinitely or using an uncontrolled amount of resources.

### API and web interface

The API uses FastAPI and supports streaming responses through Server-Sent Events (SSE). It also includes optional API-key authentication, rate limiting, request IDs and security headers. Conversation memory is kept separate for each caller.

The web interface streams answers, shows the agent's activity and makes citations clickable. It does not require a separate frontend build step.

### Logs and monitoring

The application writes structured JSON logs with request IDs and records the time spent in individual processing steps. It exposes a Prometheus `/metrics` endpoint, including token counts by model provider and model.

Langfuse and LangSmith tracing can also be enabled. Prompt and input/output text are not captured by default. They are captured only when the relevant setting is enabled.

### Evaluation

The project includes checks for both document search and complete question answering. The evaluation datasets include source references, so the results can be checked against the documents used to create them. A quality gate can be run locally and in CI.

More details are available in [docs/EVAL.md](docs/EVAL.md).

## Architecture and project notes

The overall design is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

The project has also been assessed against a real legal document collection containing 814 documents and 7,189 questions annotated by people. The work is documented in the following reports:

- [Discovery](docs/engagement/01-discovery.md)
- [Architecture review](docs/engagement/02-architecture-review.md)
- [Baseline results](docs/engagement/03-baseline.md)
- [Improvements](docs/engagement/04-improvements.md)
- [Hand-over and release checks](docs/engagement/05-handover.md)

## Evaluation results

The tables below contain the recorded evaluation runs. They cover document retrieval, statute retrieval, complete question answering, and experiments with chunk sizes and search settings.

A few terms will help when reading the tables:

- **Hit@k:** how often a relevant document or passage appears within the first `k` search results.
- **Recall@k:** how much of the reference answer text was found within the first `k` results. Higher recall means more of the expected source material was retrieved.
- **Precision@k:** how much of the retrieved text was actually part of the reference answer. Higher precision means less unrelated text was returned.
- **MRR:** a score that rewards a search system when the first relevant result appears near the top of the list.
- **p50 / p95 latency:** the median response time and the time within which 95% of requests finished.
- **Evidence document hit:** whether the passages used for an answer came from the document the question was about.
- **Claim support:** the share of answer sentences accepted by the answer verifier. This is a verifier score, not a measure of legal correctness.

The report is generated from the files in `evals/results/` by `python -m evals.report`. The result block is maintained by the evaluation process, and CI fails if it is edited manually. Run identifiers point to the corresponding result files, which record the Git commit, dataset hash and evaluation settings.

<!-- results:start -->
**Real knowledge base: LegalBench-RAG retrieval** (814 documents: contracts, merger agreements, NDAs, privacy policies + IPC sections; human-annotated answer spans; stratified sample, every source weighted equally. *doc hit* = a top-k chunk is from the document the question names; *recall/precision* = share of gold characters retrieved / share of retrieved characters that are gold)

| run | retriever | chunks | doc hit@1 | doc hit@8 | recall@8 | recall@64 | precision@8 | recall@8 by source (NDA / contract / merger / privacy) | p50 search |
|---|---|---|---|---|---|---|---|---|---|
| `20261205-120510-881fcbe-retrieval-dense-R0-lbrag-sample-dense` | dense | 66396 | 61% | 68% | 30% | 49% | 2.1% | 19% / 35% / 2% / 66% | 0.02s |
| `20261205-120616-881fcbe-retrieval-hybrid-R0-lbrag-sample-hybrid` | hybrid | 66396 | 65% | 76% | 28% | 51% | 1.7% | 22% / 30% / 2% / 56% | 0.05s |
| `20261205-145803-2b88d05-retrieval-scoped-F1-lbrag-sample-scoped` | scoped | 66396 | 92% | 94% | 51% | 90% | 3.1% | 77% / 44% / 14% / 68% | 0.36s |
| `20261206-150726-68bf065-retrieval-scoped-R2-lbrag-sample-scoped` | scoped | 66396 | 92% | 94% | 51% | 90% | 3.1% | 77% / 44% / 14% / 68% | 0.40s |
| `20261207-083413-2415bd9-retrieval-scoped-R3-lbrag-sample-scoped` | scoped | 67789 | 93% | 94% | 51% | 90% | 3.1% | 78% / 43% / 14% / 67% | 0.40s |
| `20261207-083833-2415bd9-retrieval-dense-R3-lbrag-sample-dense` | dense | 67789 | 61% | 68% | 30% | 49% | 2.1% | 19% / 35% / 2% / 66% | 0.02s |
| `20261207-083944-2415bd9-retrieval-hybrid-R3-lbrag-sample-hybrid` | hybrid | 67789 | 65% | 76% | 28% | 51% | 1.8% | 22% / 30% / 2% / 57% | 0.04s |
| `20261207-085229-a26c61b-retrieval-scoped-R4-lbrag-sample-scoped` | scoped | 67789 | 93% | 94% | 51% | 90% | 3.1% | 78% / 43% / 14% / 67% | 0.34s |
| `20261207-085647-a26c61b-retrieval-dense-R4-lbrag-sample-dense` | dense | 67789 | 61% | 68% | 30% | 49% | 2.1% | 19% / 35% / 2% / 66% | 0.02s |
| `20261207-085754-a26c61b-retrieval-hybrid-R4-lbrag-sample-hybrid` | hybrid | 67789 | 65% | 76% | 28% | 51% | 1.8% | 22% / 30% / 2% / 57% | 0.04s |
| `20261207-093815-7c22dc6-retrieval-scoped-R5-lbrag-sample-scoped` | scoped | 67789 | 93% | 94% | 51% | 90% | 3.1% | 78% / 43% / 14% / 67% | 0.34s |
| `20261207-094220-7c22dc6-retrieval-dense-R5-lbrag-sample-dense` | dense | 67789 | 61% | 68% | 30% | 49% | 2.1% | 19% / 35% / 2% / 66% | 0.02s |
| `20261207-094333-7c22dc6-retrieval-hybrid-R5-lbrag-sample-hybrid` | hybrid | 67789 | 65% | 76% | 28% | 51% | 1.8% | 22% / 30% / 2% / 57% | 0.04s |

**Real knowledge base: statute retrieval** (IL-TUR: case facts → the IPC sections the court cited, retrieved from the whole 814-document knowledge base)

| run | retriever | hit@10 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| `20261205-120527-881fcbe-retrieval-dense-R0-iltur-dense` | dense | 1% | 1% | 2% | 0.00 |
| `20261205-120640-881fcbe-retrieval-hybrid-R0-iltur-hybrid` | hybrid | 0% | 1% | 1% | 0.00 |
| `20261205-150021-2b88d05-retrieval-scoped-F1-iltur-scoped` | scoped | 5% | 8% | 16% | 0.01 |
| `20261206-150953-68bf065-retrieval-scoped-R2-iltur-scoped` | scoped | 5% | 8% | 16% | 0.01 |
| `20261207-070702-ff4e3b6-retrieval-dense-R0-acord-test-dense` | dense | 79% | 47% | 79% | 0.35 |
| `20261207-070724-ff4e3b6-retrieval-hybrid-R0-acord-test-hybrid` | hybrid | 70% | 42% | 70% | 0.34 |
| `20261207-070746-ff4e3b6-retrieval-scoped-R0-acord-test-scoped` | scoped | 74% | 58% | 74% | 0.34 |
| `20261207-083632-2415bd9-retrieval-scoped-R3-iltur-scoped` | scoped | 0% | 1% | 2% | 0.00 |
| `20261207-083808-2415bd9-retrieval-scoped-R3-iltur-bns-scoped` | scoped | 0% | 1% | 2% | 0.00 |
| `20261207-083848-2415bd9-retrieval-dense-R3-iltur-dense` | dense | 0% | 1% | 1% | 0.00 |
| `20261207-083901-2415bd9-retrieval-dense-R3-iltur-bns-dense` | dense | 0% | 1% | 1% | 0.00 |
| `20261207-084005-2415bd9-retrieval-hybrid-R3-iltur-hybrid` | hybrid | 0% | 0% | 0% | 0.00 |
| `20261207-084021-2415bd9-retrieval-hybrid-R3-iltur-bns-hybrid` | hybrid | 0% | 0% | 1% | 0.00 |
| `20261207-085439-a26c61b-retrieval-scoped-R4-iltur-scoped` | scoped | 0% | 1% | 2% | 0.00 |
| `20261207-085622-a26c61b-retrieval-scoped-R4-iltur-bns-scoped` | scoped | 0% | 1% | 2% | 0.00 |
| `20261207-085702-a26c61b-retrieval-dense-R4-iltur-dense` | dense | 0% | 1% | 1% | 0.00 |
| `20261207-085716-a26c61b-retrieval-dense-R4-iltur-bns-dense` | dense | 0% | 1% | 1% | 0.00 |
| `20261207-085814-a26c61b-retrieval-hybrid-R4-iltur-hybrid` | hybrid | 0% | 0% | 0% | 0.00 |
| `20261207-085831-a26c61b-retrieval-hybrid-R4-iltur-bns-hybrid` | hybrid | 0% | 0% | 1% | 0.00 |
| `20261207-095031-d1cdcbc-retrieval-scoped-R5-iltur-penal-scoped` | scoped | 2% | 3% | 6% | 0.01 |
| `20261207-095210-d1cdcbc-retrieval-scoped-R5-iltur-bns-penal-scoped` | scoped | 3% | 5% | 9% | 0.01 |
| `20261207-095231-d1cdcbc-retrieval-dense-R5-iltur-penal-dense` | dense | 1% | 3% | 4% | 0.00 |
| `20261207-095246-d1cdcbc-retrieval-dense-R5-iltur-bns-penal-dense` | dense | 1% | 5% | 8% | 0.00 |
| `20261207-095311-d1cdcbc-retrieval-hybrid-R5-iltur-penal-hybrid` | hybrid | 1% | 2% | 3% | 0.00 |
| `20261207-095331-d1cdcbc-retrieval-hybrid-R5-iltur-bns-penal-hybrid` | hybrid | 3% | 8% | 12% | 0.01 |
| `20261207-095540-d1cdcbc-retrieval-scoped-R5-iltur-unfiltered-scoped` | scoped | 0% | 1% | 2% | 0.00 |
| *most-cited sections, no retrieval* | – | 10% | 29% | 40% | 0.03 |

**Real knowledge base: end to end** (LegalBench-RAG and ContractNLI questions through the whole system; grounding is measured against the human gold spans, no LLM judge. *evidence* = the passages the answer was written from; *cites wrong doc* = an answer citing a passage from another document than the one asked about; *answer correct* = the leading Yes/No matches ContractNLI's human label; *claim support* = share of answer sentences the verifier accepts, an LLM check that misses about one unsupported claim in five)

| run | items | LLM | answer correct | claim support | evidence doc hit | evidence recall | cites wrong doc | answered | budget stops | prompt tokens (mean) | LLM calls (mean) | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `20261208-081421-fb93fc9-full-scoped-E1-lbrag-full-gemini` | 60 | gemini: gemini-3.5-flash-lite | – | – | 97% | 57% | 5% | 73% | 37% | 12.8k | 8.3 | 47.9s / 123.0s |
| `20261209-111627-de99d29-full-scoped-E2-cnli-openai-v0` | 100 | openai: gpt-5.4-mini | 74% | 93% | 80% | 70% | 24% | 89% | 1% | 7.6k | 7.2 | 8.6s / 21.2s |
| `20261209-113011-de99d29-full-scoped-E2-lbrag-openai-v0` | 60 | openai: gpt-5.4-mini | – | 94% | 95% | 54% | 8% | 80% | 20% | 9.8k | 7.6 | 9.7s / 21.8s |
| `20261209-120921-b50846a-full-scoped-E2-cnli-openai-cap32` | 100 | openai: gpt-5.4-mini | 69% | 96% | 79% | 65% | 27% | 88% | 2% | 7.9k | 7.2 | 8.2s / 20.6s |
| `20261209-122323-b50846a-full-scoped-E2-lbrag-openai-cap32` | 60 | openai: gpt-5.4-mini | – | 99% | 95% | 59% | 6% | 82% | 12% | 9.7k | 7.5 | 10.7s / 24.6s |

**Synthetic demo corpus: retrieval** (the prototype's 19 files; no LLM; `derived.jsonl`; factual = case→provisions items, the discriminating subset)

| run | embedding model | retriever | chunks | hit@1 | hit@5 | MRR | factual hit@1 | factual hit@5 |
|---|---|---|---|---|---|---|---|---|
| `20261201-065710-56e7bfc-retrieval-hybrid-legalbert` | nlpaueb/legal-bert-base-uncased | hybrid | 174 | 75% | 84% | 0.80 | 54% | 71% |
| `20261201-065716-56e7bfc-retrieval-dense-legalbert` | nlpaueb/legal-bert-base-uncased | dense | 174 | 34% | 57% | 0.44 | 0% | 21% |
| `20261201-072542-959e9eb-retrieval-hybrid-legal-bert-base-uncased` | nlpaueb/legal-bert-base-uncased | hybrid | 176 | 70% | 84% | 0.77 | 46% | 71% |
| `20261201-072547-959e9eb-retrieval-dense-legal-bert-base-uncased` | nlpaueb/legal-bert-base-uncased | dense | 176 | 32% | 57% | 0.45 | 0% | 21% |
| `20261201-072601-959e9eb-retrieval-hybrid-bge-small-en-v1.5` | BAAI/bge-small-en-v1.5 | hybrid | 176 | 80% | 93% | 0.85 | 62% | 88% |
| `20261201-072607-959e9eb-retrieval-dense-bge-small-en-v1.5` | BAAI/bge-small-en-v1.5 | dense | 176 | 77% | 86% | 0.81 | 58% | 75% |
| `20261201-073409-8db5c6e-retrieval-hybrid-bge-small-en-v1.5` | BAAI/bge-small-en-v1.5 | hybrid | 176 | 80% | 93% | 0.85 | 62% | 88% |
| `20261201-073434-617ad06-retrieval-dense-bge-small-en-v1.5` | BAAI/bge-small-en-v1.5 | dense | 176 | 77% | 86% | 0.81 | 58% | 75% |
| `20261201-120052-8c60177-retrieval-hybrid-bge-small-en-v1.5` | BAAI/bge-small-en-v1.5 | hybrid | 176 | 80% | 93% | 0.85 | 62% | 88% |

**Full system** (LLM in the loop; `verified` is an LLM-judged grounding check, not accuracy)

| run | items | embedding | LLM | answer coverage | evidence hit | verified | LLM calls (mean) | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|
| `20261201-072510-56e7bfc-full-hybrid-legalbert-groq` | 44 | legal-bert-base-uncased | qwen/qwen3.8-27b | 54% | 73% | – | 4.8 | 35.1s / 71.2s |
| `20261201-122626-ac78ad9-full-hybrid-bge-gemini` | 25 | bge-small-en-v1.5 | gemini: gemini-3.5-flash-lite | 96% | 88% | 100% | 4.7 | 29.8s / 31.6s |
| `20261201-122754-ac78ad9-full-hybrid-bge-cerebras` | 25 | bge-small-en-v1.5 | cerebras: qwen-3.8-27b | 96% | 88% | 100% | 4.7 | 2.2s / 4.4s |
| `20261202-132956-6aa0d4f-full-hybrid-bge-cerebras-all44` | 44 | bge-small-en-v1.5 | cerebras: qwen-3.8-27b | 96% | 91% | 100% | 4.7 | 2.5s / 5.0s |
| `20261209-114622-de99d29-full-scoped-E2-acord-openai-v0` | 57 | bge-small-en-v1.5 | openai: gpt-5.4-mini | – | 54% | 98% | 6.0 | 6.9s / 10.4s |
| `20261209-123915-b50846a-full-scoped-E2-acord-openai-cap32` | 57 | bge-small-en-v1.5 | openai: gpt-5.4-mini | – | 51% | 96% | 6.1 | 6.8s / 13.0s |

**Statute identification: `iltur_lsi_test.jsonl`** (IL-TUR LSI; the system reads the case facts and names the IPC sections; gold = sections the court cited. Scored on the sections the answer cites as [n]; IL-TUR's own split and metric setup differ, so not comparable with the paper)

| run | items | LLM | micro-F1 | macro-F1 | precision | recall | micro-F1 (named in text) | answered | LLM calls / tokens (mean) | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|
| `20261209-123053-b50846a-full-scoped-E2-iltur-openai-cap32` | 25 | openai: gpt-5.4-mini | 0.34 | 0.20 | 61% | 24% | 0.32 | 68% | 8.1 / 23k | 16.0s / 25.6s |

**Sweep: `derived.jsonl`** (44 items, BAAI/bge-small-en-v1.5, recursive chunking; top 5 of 30 grid points by recall@5, current default marked; `sweep-derived-20261201-120918-79f195b`)

| chunk size | overlap | alpha | chunks | hit@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|---|---|
| 128 | 32 | 0.8 | 455 | 77% | 100% | 100% | 0.88 |
| 128 | 32 | 0.6 | 455 | 73% | 100% | 100% | 0.85 |
| 128 | 0 | 0.8 | 352 | 70% | 100% | 100% | 0.84 |
| 128 | 0 | 0.4 | 352 | 68% | 100% | 100% | 0.83 |
| 128 | 0 | 0.6 | 352 | 66% | 100% | 100% | 0.83 |
| 256 | 32 | 0.6 ← default | 176 | 80% | 93% | 93% | 0.85 |

**Sweep: `iltur_lsi_test.jsonl`** (300 items, BAAI/bge-small-en-v1.5, recursive chunking; top 5 of 30 grid points by recall@5, current default marked; `sweep-iltur-lsi-20261201-120835-0f4ebc8`)

| chunk size | overlap | alpha | chunks | hit@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|---|---|
| 512 | 0 | 1.0 | 100 | 0% | 13% | 19% | 0.01 |
| 512 | 32 | 1.0 | 100 | 0% | 13% | 19% | 0.01 |
| 128 | 0 | 1.0 | 119 | 2% | 13% | 20% | 0.03 |
| 256 | 32 | 1.0 | 102 | 0% | 12% | 19% | 0.01 |
| 256 | 0 | 1.0 | 102 | 0% | 12% | 19% | 0.01 |
| 256 | 32 | 0.6 ← default | 102 | 1% | 8% | 15% | 0.02 |
| *most-cited sections, no retrieval* | | | | 0% | 29% | 40% | 0.03 |

Each row links to a file in `evals/results/` with the git SHA, dataset hash and full settings.
<!-- results:end -->

## What the results tell us

The results show that the search method matters. On the LegalBench-RAG document sample, the scoped retriever found the document named in the question much more often than the dense and hybrid baselines. In the later runs, it reached 93% document hit at 1 result and 94% at 8 results. It also reached 90% recall at 64 results. Search was slower, however, and precision at 8 results remained low. In practical terms, the system is finding the right document more often, but it can still return more text than is needed.

Finding a statute from case facts is a much harder problem for the current system. The IL-TUR results remain weak. The known limitations section gives the current comparison: the system retrieves only a small share of the sections cited by the court, and a simple most-cited-sections baseline performs better on that test. This is an area that needs further work, not a result that should be presented as solved.

The end-to-end ContractNLI results also show that answer generation is not yet reliable enough to be treated as authoritative. In the reported runs, the model's Yes/No answer matched the human label in 69% to 74% of cases. The claim-support score is higher, but it comes from an automated verifier and should not be confused with answer accuracy. The verifier can still accept unsupported claims.

The smaller synthetic demo corpus is useful for development and CI. Its results help compare settings during implementation, but they should not be used as proof that the system performs equally well on a larger or different legal collection.

The 44-item derived evaluation set is made from predictable lookups and case-to-provision facts. It does not measure how well the system reasons over complex questions or compares documents. Those tasks need human-annotated questions. The project includes `python -m evals.annotate` for that work. The current agent's end-to-end results on the real knowledge base are included in the tables, and the release gate is described in [docs/engagement/05-handover.md](docs/engagement/05-handover.md).

## Development

Install the development dependencies and pre-commit hooks:

```bash
uv sync --all-extras
uv run pre-commit install
```

Run the local checks:

```bash
uv run ruff check . && uv run mypy && uv run pytest
```

These checks run offline. To run tests that use real embedding models, use:

```bash
uv run pytest -m network
```

To run the retrieval evaluation and check a result against the quality gate:

```bash
uv run python -m evals.run --mode retrieval
uv run python -m evals.gate evals/results/<file>.json
```

## Configuration

Settings are read from environment variables or a `.env` file. They are typed and checked in [`src/legal_rag/settings.py`](src/legal_rag/settings.py).

| Setting | Default | What it controls |
|---|---|---|
| `GROQ_API_KEY` | Not set | Connects to a real model through Groq. Without a provider key, the mock model is used. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | The Groq model. It must support tool calling. |
| `LLM_PROVIDER` | `auto` | Selects `groq`, `cerebras`, `gemini`, `mistral`, `openai`, `local` or `mock`. Each provider uses its own `<NAME>_API_KEY` and `<NAME>_MODEL` settings. Gemini uses `GOOGLE_API_KEY`. |
| `EMBEDDING_MODEL` | See settings file | Selects the model used to turn text into vectors for meaning-based search. After changing it, rebuild, evaluate and promote the index as described in [deploy/DEPLOY.md](deploy/DEPLOY.md). |
| `AUTH_MODE` / `API_KEYS` | `none` / Not set | Controls API-key authentication. Set `AUTH_MODE=api_key` and configure keys before making a public deployment. |
| `MAX_AGENT_STEPS`, `RUN_MAX_LLM_CALLS`, `RUN_MAX_TOKENS`, `RUN_TIMEOUT_S` | `6`, `24`, `60000`, `90` | Limits the number of agent steps, model calls, tokens and seconds allowed for one question. The application enforces these limits. |
| `LLM_FALLBACK_PROVIDERS` | Not set | Lists backup providers to try when the main provider fails. For example, `cerebras,gemini`. |
| `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Not set | Enables Langfuse tracing for questions, model calls, token use and cost. Can be used with Langfuse Cloud or a self-hosted instance. Prompt text is not captured unless `LANGFUSE_CAPTURE_IO=true`. |
| `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Not set | Enables LangSmith tracing, including LangGraph node runs. Text is captured only when `LANGSMITH_CAPTURE_IO=true`. Publish evaluation runs with `python -m evals.publish`. |
| `WEB_SEARCH_ENABLED` | `false` | Allows the agent to retrieve public web pages. It is off by default, as described in `AGENTS.md` section 6. |

## Known limitations

Pramana is a working research project. The current evaluation results show several areas that still need attention:

- **Finding the right statute from case facts is not reliable yet.** On IL-TUR, retrieval finds 6% of the sections cited by the court in its top 10 results. The most-cited-sections baseline reaches 40% on the same comparison.
- **Contract questions are not consistently answered correctly.** In the reported ContractNLI test, the model matched the human Yes/No label in 69% of cases. It also tends to answer "yes" when the contract says "no".
- **The answer verifier is not a guarantee.** When checked against legal expert labels, it allows about one unsupported claim in five to pass. The verifier results are available in `evals/results/verifier/`.
- **Statute identification remains weak.** On IL-TUR, the system names 24% of the sections cited by the court.
- **The application currently runs as a single instance.** Rate limits, the document-ingestion queue, Chroma and conversation memory live in one process. This setup is not designed for multi-instance scaling.
- **The configured model services use free tiers.** Groq is the main provider, with Gemini configured as a fallback. These services can limit requests under load, and the project does not have a service-level agreement with them.
- **Citations may point to more text than is needed.** A retrieved chunk is about 1,500 characters, while the passage needed to support an answer is often about 300 characters. This affects citation precision.
- **The sample corpus is synthetic.** The files in `data/corpus/` are for trying the application and running CI. Some case headings do not match their text, so this corpus should not be used to judge answer quality.
- **This tool does not provide legal advice.** Its answers are intended to help with research and document review. Important conclusions need to be checked against the original documents and, where appropriate, by a qualified legal professional.

## Licence and datasets

The source code is released under the [Apache License 2.0](LICENSE).

The evaluation datasets are not stored in this repository. Scripts in `evals/external/` download the datasets from their publishers. The repository keeps the identifiers of the items used in the evaluations, rather than redistributing the datasets. Each dataset has its own terms:

| Dataset or source | Licence or terms |
|---|---|
| LegalBench-RAG (CUAD, MAUD, ContractNLI) | CC BY 4.0 |
| LegalBench-RAG (PrivacyQA) | PrivacyQA release terms |
| ACORD | CC BY 4.0 |
| IL-TUR | CC BY-NC-SA 4.0, non-commercial use |
| BNS, BNSS and BSA texts | Government of India publications, downloaded from India Code and the Gazette |

The statute classifier at `data/models/statute_classifier.joblib` is trained on IL-TUR data, so it is subject to IL-TUR's non-commercial licence. The trained model is not included in the repository. To build it, run:

```bash
python -m evals.external.iltur_lsi --train-classifier
```
