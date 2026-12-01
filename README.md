# Agentic Legal RAG

Question answering over a collection of legal documents (Indian case files and doctrine notes),
with **cited, verified answers**. Simple questions take a cheap retrieval path; comparisons and
multi-part questions go to a **tool-calling research agent**. Every answer cites its sources, is
checked against them, and says so when it can't be verified.

In the UI each answer shows the agent's live timeline - which path it took and why, each tool call
(`search_corpus(...) → 5 results`, `finish(c1, c3)`), and the verification verdict - followed by the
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

- **Hybrid router** - deterministic rules first, LLM planner only when needed ([ADR 0001](docs/adr/0001-hybrid-router.md))
- **Research agent** - native tool calling: `search_corpus`, `lookup_provision`, `read_chunk`, optional `web_search`, `finish(evidence)`; bounded steps, deduplicated calls, tool output treated as untrusted
- **Grounded answers** - `[n]` citations to retrieved chunks; deterministic citation check + LLM grounding check, one retry, then an explicit "couldn't verify"
- **Budgets** - per-request caps on LLM calls, tokens and wall time; every run terminates
- **Retrieval** - sentence-transformer embeddings, semantic + BM25 blend, provision-aware boost; one index per embedding model with a mismatch guard
- **API** - FastAPI, SSE streaming, API-key auth, rate limiting, request IDs, security headers, session memory scoped per caller
- **UI** - live agent timeline, streamed answers, clickable citations (no build step)
- **Observability** - JSON logs with request IDs, per-node timings, Prometheus `/metrics`, optional OpenTelemetry
- **Evaluation** - provenance-checked datasets, retrieval + end-to-end metrics, CI quality gate ([docs/EVAL.md](docs/EVAL.md))

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

Generated from `evals/results/*.json` by `python -m evals.report`; CI fails if this block is edited by hand.

<!-- results:start -->
**Retrieval** (no LLM; `derived.jsonl`; factual = case→provisions items, the discriminating subset)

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

**Full system** (LLM in the loop; `verified` is an LLM-judged grounding check, not accuracy)

| run | embedding | LLM | answer coverage | evidence hit | verified | LLM calls (mean) | p50 / p95 latency |
|---|---|---|---|---|---|---|---|
| `20261201-072510-56e7bfc-full-hybrid-legalbert-groq` | legal-bert-base-uncased | qwen/qwen3.8-27b | 54% | 73% | – | 4.8 | 35.1s / 71.2s |

Each row links to a file in `evals/results/` with the git SHA, dataset hash and full settings.
<!-- results:end -->

**Read these numbers with their limits:** the dataset is 44 *deterministically derived* items
(section lookups and case→provisions facts). It says nothing about reasoning or comparison
quality - that needs human-annotated questions (`python -m evals.annotate`).
The only full-system run so far is of the **previous** architecture (LegalBERT, fixed workflow);
the end-to-end run of the current agent is pending (Groq free-tier daily token limit):
`uv run python -m evals.run --mode full --sleep 1 && uv run python -m evals.report`.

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
| `EMBEDDING_MODEL` | see settings | changing it needs `legal-rag ingest` (separate index per model) |
| `AUTH_MODE` / `API_KEYS` | `none` / – | set `api_key` for any public deployment |
| `MAX_AGENT_STEPS`, `RUN_MAX_LLM_CALLS`, `RUN_TIMEOUT_S` | 6, 24, 90 | cost and latency bounds |
| `WEB_SEARCH_ENABLED` | `true` | lets the agent fetch public web pages |

## Known limitations

- Single instance by design (in-process rate limiting, embedded Chroma, SQLite memory).
- The corpus is small and partly synthetic; `data/corpus/synthetic/` contains documents whose case
  headings don't always match their text.
- Groq free tiers rate-limit hard; under load, requests slow down or hit the time budget.
- Answers are research aids, not legal advice.
