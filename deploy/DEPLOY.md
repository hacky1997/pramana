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

Put it behind HTTPS (Caddy/Traefik, or the platform's TLS). Without `GROQ_API_KEY` it still
starts, answering with the clearly labelled mock LLM - useful for smoke tests, not for users.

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
- [ ] scrape `/metrics`; alert on `rag_budget_stops_total`, `rag_errors_total`, p95 of `rag_request_seconds`
- [ ] optional tracing: install the `otel` extra and set `OTEL_EXPORTER_OTLP_ENDPOINT`

## Updating the corpus

Add/replace files in `data/corpus/`, rebuild/redeploy; with `AUTO_INGEST=true` the server
re-indexes changed files on start (unchanged chunks are skipped, removed files are purged).
