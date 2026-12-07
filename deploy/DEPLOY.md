# Deploying

The app is one container with a persistent volume at `/data` (Chroma index, SQLite memory,
model cache). One instance is the supported shape: rate limiting and memory are in-process.

## Any Docker host (VPS, Render, Railway)

```bash
docker build -t legal-rag .
docker run -d -p 8080:8080 -v legal-rag-data:/data \
  -e GROQ_API_KEY=... -e AUTH_MODE=api_key -e API_KEYS="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  -e AUTO_INGEST=true legal-rag
curl localhost:8080/ready
```

Put it behind HTTPS (Caddy/Traefik, or the platform's TLS). `docker compose up --build`
does this shape locally: nginx in front (`deploy/nginx/default.conf.template`), the app
reachable only through it. Without `GROQ_API_KEY` it still
starts, answering with the clearly labelled mock LLM - useful for smoke tests, not for users.

## Behind a reverse proxy

- **Request size:** cap bodies at the proxy, e.g. nginx `client_max_body_size 16k;` or Caddy
  `request_body { max_size 16KB }`. The app also enforces `MAX_BODY_BYTES` (chunked uploads
  included), so a direct connection is still bounded.
- **Client address:** rate limiting is per client IP when `AUTH_MODE=none`. Set
  `FORWARDED_ALLOW_IPS` to the proxy's address (uvicorn reads it) so the address in
  `X-Forwarded-For` is used; `*` only when nothing but the proxy can reach the app.
- **Streaming:** `/chat/stream` is server-sent events; turn off response buffering for it
  (the app sends `X-Accel-Buffering: no`, which nginx honours) and allow reads longer than
  `RUN_TIMEOUT_S`.

## Web fetching

With `WEB_SEARCH_ENABLED=true` the agent fetches public pages. The app refuses private,
loopback and link-local addresses itself, checking the address each connection actually
reached. The stronger control is at the network: route fetches through an egress proxy that
enforces the policy (e.g. Smokescreen) with `WEB_FETCH_PROXY=http://host:port`, or block
private ranges and `169.254.169.254` in the host's or VPC's egress rules.

## Fly.io

```bash
fly launch --copy-config --config deploy/fly.toml --no-deploy
fly volumes create legal_rag_data --size 3
fly secrets set GROQ_API_KEY=... API_KEYS=...
fly deploy --config deploy/fly.toml
```

## Checklist before exposing it

- [ ] `AUTH_MODE=api_key` with long random keys; rotate by editing `API_KEYS`
- [ ] `RATE_LIMIT_PER_MIN` / `RUN_MAX_LLM_CALLS` set for your Groq plan (free tiers rate-limit hard)
- [ ] `CORS_ORIGINS` only if a separate frontend calls the API
- [ ] `METRICS_PUBLIC=false` if `/metrics` is reachable from the internet
- [ ] `WEB_SEARCH_ENABLED=false` unless you want the agent fetching public web pages
- [ ] with web search on: `WEB_FETCH_PROXY` or egress rules blocking private ranges (see above)
- [ ] behind a proxy: `FORWARDED_ALLOW_IPS` set to the proxy's address
- [ ] scrape `/metrics`; alert on `rag_budget_stops_total`, `rag_errors_total`, p95 of `rag_request_seconds`,
      and on `rag_llm_tokens_total` / `rag_llm_calls_total{outcome="error"}` per provider (spend and outages)
- [ ] tracing: `LANGFUSE_*` set (Langfuse Cloud or self-hosted; `LANGFUSE_CAPTURE_IO` left off) and `LANGSMITH_*` set
      (`LANGSMITH_CAPTURE_IO` only where a recorded decision allows text to leave); see "Observability"
- [ ] `ADMIN_API_KEYS` only where documents should be uploadable; keep admin keys apart from chat keys
- [ ] `EMBEDDING_MODEL_REVISION` pinned; back up `VECTOR_DB_DIR` and `data/corpus/uploads` together

## Observability (Langfuse and LangSmith)

Two layers, on purpose:

- **Enforcement, in the app.** Every LLM call goes through one meter (`llm/meter.py`). It counts the call
  against the question's budget (`RUN_MAX_LLM_CALLS`, `RUN_MAX_TOKENS`, `RUN_TIMEOUT_S`) however the call
  ends, failed or abandoned streams included. Token counts come from the provider; when it reports none,
  they are estimated and flagged (`usage.estimated`). Prometheus gets `rag_llm_calls_total`,
  `rag_llm_tokens_total` (by provider, model and prompt/completion/reasoning), `rag_llm_tokens_estimated_total`
  and `rag_llm_attempts_total` (retries, by HTTP status). Each API response carries `usage`, including
  `by_model`, and `llm_provider` is the provider that actually answered.
- **Traces, cost and per-user spend, in Langfuse and LangSmith.** They only see spend after the fact; they can't stop a
  run. That is why the budget stays in the app.

Both tools receive the same observations through one interface (`obs/tracing.py`); each is on when its
settings are, and either can be used alone. This deployment (AGENTS.md §9, 2026-12-07) uses **Langfuse Cloud**
(free plan: 50k units a month, where traces, observations and scores each count; 30 days of history) without
text, and **LangSmith** (free plan: 5k traces a month) with full text.

**Langfuse Cloud.** Sign up in the region the data should live in (EU `https://cloud.langfuse.com`, US
`https://us.cloud.langfuse.com`; a project cannot move between them), then connect the app as below.

**Self-hosted Langfuse** instead: run it as its own stack, next to the app and not inside its compose file. Its server is web,
worker, Postgres, ClickHouse, Redis and MinIO (Langfuse suggests about 4 cores and 16 GiB). Use the official
compose file from the Langfuse self-hosting docs (https://langfuse.com/self-hosting), change its default
secrets, and keep it off the public internet. Python SDK 5 (pinned here) needs Langfuse server v4. For a v3
server, pin `langfuse>=4,<5`.

**Connect the app:**

1. In Langfuse, create a project and an API key pair.
2. Set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (and `LANGFUSE_ENVIRONMENT`) in
   `.env`. In Docker, the URL must be reachable from the app container, for example
   `http://host.docker.internal:3000` or a network shared with the Langfuse stack.
3. Restart. The log says `Langfuse tracing on`. The image has the SDK; elsewhere, run `uv sync --extra langfuse`.

**What a trace holds.** One trace per question (`rag.query`) contains:

- `user_id`: the caller's key hash (`key:…`, never the key) or `ip:…` with auth off;
- `session_id`, plus `request_id` and the index version as metadata;
- an observation per graph node, typed by what it does (Langfuse observation types): `guard` is a
  `guardrail`, `agent` an `agent`, `fast_retrieve` a `retriever`, `grade` and `verify` `evaluator`s, the rest
  `span`s (`agent/graph.py` `NODE_KINDS`);
- a generation per LLM call (model, input/output tokens, provider, retries, outcome);
- an observation per agent tool call (tool name and result count): `retriever` for look-ups
  (`agent/tools.py` `LOOKUP_TOOLS`), otherwise `tool`;
- scores: `verdict` and `budget_stopped`.

Filter by user for per-key spend, by `verdict` for bad answers, and by `environment=eval` for eval runs.

**Not captured.** Prompt and answer text (documents, users' questions, search queries) stays out unless
`LANGFUSE_CAPTURE_IO=true`. Two independent guards enforce this. The app never passes the text, and an
export-stage mask deletes text attributes from every span. Turn it on only if your Langfuse instance may hold
client data, and set a retention period on the project (Langfuse: project settings → data retention).

**Cost.** Langfuse prices each generation from its model price table; no prices live in this code. Models
Langfuse doesn't know (for example `qwen/qwen3.8-27b` on Groq) show tokens but no cost until you add the
model and its per-token prices under Settings → Models. Use the provider's current price page.

`LANGFUSE_SAMPLE_RATE` (0–1) traces a share of questions on busy deployments. Metrics and budgets always
cover all of them.


### LangSmith

**Connect the app:** in LangSmith, create an API key (Settings → API keys). Set `LANGSMITH_API_KEY` and
`LANGSMITH_PROJECT` (the project is created at startup if new), and `LANGSMITH_ENDPOINT` for the EU region
(`https://eu.api.smith.langchain.com`). Restart; the log says `LangSmith tracing on`.

**What a trace holds.** One trace per question (`rag.query`) contains user and session metadata as in
Langfuse; LangGraph's own runs for the graph and each node; an `llm` run per LLM call (model, provider,
`usage_metadata` tokens, retries, outcome) and a `tool` run per agent tool call; feedback `verdict` and
`budget_stopped`.

**Text.** With `LANGSMITH_CAPTURE_IO=true`, runs carry the question, prompts, tool queries, node state
(retrieved passages) and the answer. Without it, two guards hold: the observer passes no text, and the client's
`hide_inputs`/`hide_outputs` keep only non-text fields of every run, LangGraph's included.

**No stray tracing.** LangGraph traces to LangSmith by itself when `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2`
is `true`, with the SDK's defaults and none of the rules above. The app switches that off at startup and logs a
warning if one is set: only `LANGSMITH_API_KEY` + `LANGSMITH_PROJECT` turn tracing on.

### Eval runs in both tools

`python -m evals.publish evals/results/<run>.json` copies a committed results file into a dataset (one item per
question) and an experiment (one run per item, its metrics, the run's git sha and settings) in each configured
tool; `--to langsmith` or `--to langfuse` picks one. Nothing is recomputed; the benchmark file must match the
run's `dataset_sha256`. Scores are the decision metrics and headline ones (`evals/publish.py` `SCORES`); every
metric is in the run's output. LangSmith keeps feedback scores to 4 decimals; the output has full precision.
An experiment is published once: both tools refuse a second copy of the same results file.

## Adding documents

The corpus folder (`data/corpus`, `CORPUS_DIR`) is the source of truth; every index can be
rebuilt or caught up from it.

- **While the server runs:** use the admin API. Set `ADMIN_API_KEYS` (separate from
  `API_KEYS`; the routes don't exist without it). Uploads are checked (type, content
  signature, `MAX_UPLOAD_BYTES`), saved under `CORPUS_DIR/uploads/`, and indexed by one
  background worker. They are answerable as soon as the job is `done`, with no restart.

  ```bash
  curl -H "Authorization: Bearer $ADMIN_KEY" -F file=@act.pdf  localhost:8080/admin/documents   # 202 {job_id}
  curl -H "Authorization: Bearer $ADMIN_KEY" localhost:8080/admin/jobs/<job_id>
  curl -H "Authorization: Bearer $ADMIN_KEY" localhost:8080/admin/documents
  curl -H "Authorization: Bearer $ADMIN_KEY" -X DELETE localhost:8080/admin/documents/uploads/act.pdf
  ```

  Uploading the same bytes again is a no-op; a changed file under the same name replaces the
  old one.
- **Offline:** drop files into `data/corpus/` and run `legal-rag ingest` (or restart with
  `AUTO_INGEST=true`). Files whose bytes are unchanged are skipped without being read, and
  deleted files lose their chunks.

Only one writer runs at a time (a lock in `VECTOR_DB_DIR`). A CLI ingest started while an
upload job is running is refused rather than interleaved; upload jobs wait up to
`INGEST_LOCK_WAIT_S` for a CLI ingest to finish.

In Docker Compose the corpus is mounted writable so uploads land in `data/corpus/uploads`
on the host. On Linux the container's `app` user must be able to write there.

## Changing the embedding model or chunking (index versions)

Each index is a version identified by a fingerprint: embedding model plus
`EMBEDDING_MODEL_REVISION`, query prefix, chunking strategy, size and overlap, and index
schema. `vector_db/index_registry.json` records the versions and which one is active. The
server always serves the active version with the model it was built with, so changing
`EMBEDDING_MODEL` in `.env` alone changes nothing; `legal-rag ingest` refuses it.

```bash
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5 legal-rag index build        # beside the live index; serving untouched
legal-rag index eval  <new-version>                                   # retrieval eval (run from the repo root)
legal-rag index eval  <active-version>                                # once, if the active one has no eval yet
legal-rag index promote <new-version>                                 # only if it doesn't regress (evals/gate.py)
legal-rag index list
legal-rag index rollback                                              # instant: the old version is still on disk
legal-rag index gc --keep 2                                           # delete older versions
```

- `promote` first catches the new version up with documents added during the build, then
  switches in one atomic write.
- A running server notices the switch on its next request and loads the new version in
  the background, serving the old one until it is ready.
- The gate for a promote is strict: no retrieval metric may drop (`INDEX_PROMOTE_TOLERANCE`,
  default 0). Both evals run on one machine and dataset, so the 0.05 CI allowance in
  `evals/gate.py` does not apply. On the 44-item set, `bge-base-en-v1.5` scored hit@5 0.886
  against `bge-small`'s 0.932 and was refused.
- `--skip-eval --reason "…"` promotes without the gate; the reason is recorded.
- Building a version embeds the whole corpus again: plan for the time and the disk space of
  a second index.
- Pin `EMBEDDING_MODEL_REVISION` (a Hugging Face commit hash): the same model name can
  change upstream, which would silently change the vectors.
