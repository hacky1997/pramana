# Pramana

*Pramāṇa*, Sanskrit for a valid means of knowledge: an answer is only as good as the source that proves it.

Question answering over a collection of legal documents, contracts, merger agreements, NDAs,
privacy policies and statutes, with **cited, verified answers**. Simple questions take a cheap retrieval path; comparisons and
multi-part questions go to a **tool-calling research agent**. Every answer cites its sources, is
checked against them, and says so when it can't be verified.

In the UI each answer shows the agent's live timeline, which path it took and why, each tool call
(`search_corpus(...) → 5 results`, `finish(c1, c3)`), and the verification verdict, followed by the
streamed answer with clickable `[n]` citations that open the source passage.

## Quickstart

```bash
uv sync                       # Python 3.11+, installs everything
uv run legal-rag ingest       # index data/corpus (downloads the embedding model once)
uv run legal-rag serve        # http://127.0.0.1:8080
```

That runs with **no credentials**: answers come from a clearly labelled mock LLM. For real
answers put `GROQ_API_KEY=...` in `.env` (see `.env.example`). Terminal chat: `uv run legal-rag chat`.

Docker: `docker compose up --build` (indexes on start, data in a volume). Deploying: [deploy/DEPLOY.md](deploy/DEPLOY.md).

## What's inside

- **Hybrid router**: deterministic rules first, LLM planner only when needed ([ADR 0001](docs/adr/0001-hybrid-router.md))
- **Research agent**: native tool calling: `search_corpus`, `lookup_provision`, `read_chunk`, optional `web_search`, `finish(evidence)`; bounded steps, deduplicated calls, tool output treated as untrusted
- **Grounded answers**: `[n]` citations to retrieved chunks; deterministic citation check + LLM grounding check, one retry, then an explicit "couldn't verify"
- **Budgets**: per-request caps on LLM calls, tokens and wall time; every run terminates
- **Retrieval**: document-type routing, resolution of the document a question names, dense + full-corpus BM25 (SQLite FTS5) fused by RRF, within that document and globally; every chunk stored with its exact character span; versioned indexes with a quality-gated promote
- **API**: FastAPI, SSE streaming, API-key auth, rate limiting, request IDs, security headers, session memory scoped per caller
- **UI**: live agent timeline, streamed answers, clickable citations (no build step)
- **Observability**: JSON logs with request IDs, per-node timings, Prometheus `/metrics` (tokens by provider and model), optional Langfuse traces (per question, LLM call and user; no prompt text by default)
- **Evaluation**: provenance-checked datasets, retrieval + end-to-end metrics, CI quality gate ([docs/EVAL.md](docs/EVAL.md))

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Real-data engagement** (814 documents, 7,189 human-annotated questions): [discovery](docs/engagement/01-discovery.md)
· [architecture review](docs/engagement/02-architecture-review.md) · [baseline](docs/engagement/03-baseline.md)
· [improvements](docs/engagement/04-improvements.md) · [hand-over](docs/engagement/05-handover.md).

## Results

Generated from `evals/results/*.json` by `python -m evals.report`; CI fails if this block is edited by hand.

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

**Read these numbers with their limits:** the dataset is 44 *deterministically derived* items
(section lookups and case→provisions facts). It says nothing about reasoning or comparison
quality, that needs human-annotated questions (`python -m evals.annotate`).
The current agent's end-to-end runs are on the real knowledge base (tables above); the release
gate that uses them is in [docs/engagement/05-handover.md](docs/engagement/05-handover.md).

## Development

```bash
uv sync --all-extras
uv run pre-commit install
uv run ruff check . && uv run mypy && uv run pytest      # all offline
uv run pytest -m network                                 # real embedding models
uv run python -m evals.run --mode retrieval && uv run python -m evals.gate evals/results/<file>.json
```

## Configuration

All settings are environment variables (or `.env`), typed and validated in
[`src/legal_rag/settings.py`](src/legal_rag/settings.py). The most important:

| variable | default | |
|---|---|---|
| `GROQ_API_KEY` | – | real LLM; without it the mock is used |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | must support tool calling |
| `LLM_PROVIDER` | `auto` | `groq`, `cerebras`, `gemini`, `mistral`, `openai`, `local` or `mock`; each takes `<NAME>_API_KEY` + `<NAME>_MODEL` (Gemini: `GOOGLE_API_KEY`) |
| `EMBEDDING_MODEL` | see settings | changing it: `legal-rag index build`, `eval`, `promote` ([DEPLOY.md](deploy/DEPLOY.md)) |
| `AUTH_MODE` / `API_KEYS` | `none` / – | set `api_key` for any public deployment |
| `MAX_AGENT_STEPS`, `RUN_MAX_LLM_CALLS`, `RUN_MAX_TOKENS`, `RUN_TIMEOUT_S` | 6, 24, 60000, 90 | per-question cost and latency bounds, enforced in the app |
| `LLM_FALLBACK_PROVIDERS` | – | e.g. `cerebras,gemini`: tried in order when the main provider fails |
| `LANGFUSE_BASE_URL` / `_PUBLIC_KEY` / `_SECRET_KEY` | – | traces, tokens and cost per call and per user (Langfuse Cloud or self-hosted); no prompt text unless `LANGFUSE_CAPTURE_IO=true` |
| `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | – | the same traces in LangSmith, plus LangGraph's node runs; text only if `LANGSMITH_CAPTURE_IO=true`. Eval runs: `python -m evals.publish` |
| `WEB_SEARCH_ENABLED` | `false` | lets the agent fetch public web pages (off by default: AGENTS.md §6) |

## Known limitations

- Finding the statute that applies to a set of facts does not work yet. On IL-TUR, retrieval
  finds 6% of the cited sections in its top 10, while simply guessing the most-cited sections finds
  40% (see the statute retrieval table above).
- Answers are right on 69% of ContractNLI yes/no questions (human labels, gpt-5.4-mini, table
  above), and the system leans to "yes" when the contract says no. The answer verifier, measured
  against a legal expert's labels, lets about one unsupported claim in five through
  (`evals/results/verifier/`). On IL-TUR the system names 24% of the sections the court cited.
- One instance only: rate limits, the ingest queue, Chroma and conversation memory live in one
  process.
- The configured LLMs (Groq, with Gemini as fallback) are free tiers. They rate-limit under load,
  and no provider here has a service-level agreement.
- Citation precision is low by design: chunks are about 1,500 characters and the answering passage
  is usually about 300.
- The demo corpus in `data/corpus/` is synthetic, and some of its case headings don't match their
  text. It exists for the quick start and CI, not for judging quality.
- Answers are research aids, not legal advice.

## Licence and data

The code is licensed under the [Apache License 2.0](LICENSE).

The datasets are not included. The scripts in `evals/external/` download them from their
publishers, and only the ids of the items used are committed. Each keeps its own licence:

| data | licence |
|---|---|
| LegalBench-RAG (CUAD, MAUD, ContractNLI) | CC BY 4.0 |
| LegalBench-RAG (PrivacyQA) | the PrivacyQA release terms |
| ACORD | CC BY 4.0 |
| IL-TUR | CC BY-NC-SA 4.0, non-commercial |
| BNS, BNSS and BSA texts | Government of India publications, downloaded by hand from India Code and the Gazette |

The statute classifier (`data/models/statute_classifier.joblib`) is trained on IL-TUR, so it
inherits IL-TUR's non-commercial licence. It is not committed; build it with
`python -m evals.external.iltur_lsi --train-classifier`.
