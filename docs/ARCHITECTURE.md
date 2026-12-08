# Architecture

One process: FastAPI + a LangGraph state machine + embedded Chroma + SQLite. No external
services are required (Groq is optional; without it a labelled mock LLM is used).

```
           ┌──────────────────────────── LangGraph ─────────────────────────────┐
request ─► │ guard ─OFF_TOPIC→ refuse                                            │
 (auth,    │   └→ policy → route ─fast─→ retrieve → grade ─YES→ answer           │
  rate     │                  │              ▲        └NO→ rewrite (≤1) ─┘      │
  limit,   │                  │              └NO again→ escalate ─┐            │
  budget)  │                  └─agent─→ agent ⇄ tools (≤6 steps) ◄┘─→ answer    │
           │   answer → verify ─fail→ answer (≤2 attempts) ─→ finalize → END    │
           └────────────────────────────────────────────────────────────────────┘
```

| Stage | What it does | LLM calls |
|---|---|---|
| guard | NeMo Guardrails input rail (`guardrails/`): blocks off-topic messages, prompt injections and requests for help with a crime, judged with the conversation; an unreadable verdict or a failed call refuses (fails closed) | 1 |
| policy | answer style, retrieval mode, top-k, deterministic | 0 |
| route | rules first (short answer / single provision → fast; comparison, several provisions or cases → agent); LLM planner only if rules can't decide | 0–1 |
| fast path | hybrid retrieval → grader → ≤1 query rewrite → escalate to agent | 1–3 |
| agent | tool-calling loop: `search_corpus`, `lookup_provision`, `read_chunk`, `web_search` (opt-in), `finish(evidence)` | ≤ MAX_AGENT_STEPS |
| answer | writes from numbered evidence `[1]..[n]`, must cite every claim | 1 |
| verify | deterministic citation check, then LLM grounding check; one retry with feedback | 0–1 |
| finalize | short-answer post-processing, citations → `{chunk_id, source, snippet}` | 0 |

## Guarantees and where they're enforced

- **Every run terminates**: rewrite, agent and verify loops have fixed bounds (`agent/graph.py`);
  a per-request budget (LLM calls, tokens, wall time) is checked before every LLM call
  (`llm/usage.py`). Every call is metered in one place (`llm/meter.py`), so failed calls and
  abandoned streams still count. Nodes never raise; failures go to `state.error` with a safe default.
- **Answers are grounded or say so**: `[n]` must point at evidence; unsupported drafts are
  retried once, then replaced by an explicit "couldn't verify" message (`agent/answer.py`).
- **Untrusted text stays data**: tool results are wrapped in `<tool_result untrusted="true">`,
  prompts forbid following instructions in documents, the UI never uses `innerHTML`, web
  fetching only reaches public http(s) hosts with a byte cap (`web/search.py`).
- **Index/model consistency**: one Chroma collection per embedding model; opening a collection
  with a different model is an error, not silent nonsense (`retrieval/store.py`).
- **Tenant isolation for memory**: API memory is scoped to caller + session (`api/service.py`).

## Retrieval scoring

`score = α·cosine + (1−α)·minmax(BM25 over candidates) + boost` where the boost applies once when a
chunk cites a provision the query names (word-boundary match). Candidates come from dense search.

## Code map

```
src/legal_rag/
  settings.py           typed config (env > .env > defaults)
  agent/                graph, router, fast path, agent loop, tools, answer/verify, state
  llm/                  providers (hosted APIs / local / mock / fallback), prompts, meter, usage & budgets
  retrieval/            embedders, Chroma store + model guard, hybrid search
  ingest/               readers, chunkers, idempotent ingestion
  api/                  FastAPI app, auth, rate limit, SSE streaming, UI
  obs/                  structured logging, Prometheus metrics, Langfuse traces (optional)
evals/                  datasets (provenance-checked), metrics, runner, quality gate, annotator
```
