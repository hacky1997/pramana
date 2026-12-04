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
- [ ] scrape `/metrics`; alert on `rag_budget_stops_total`, `rag_errors_total`, p95 of `rag_request_seconds`
- [ ] optional tracing: install the `otel` extra and set `OTEL_EXPORTER_OTLP_ENDPOINT`

## Updating the corpus

Add/replace files in `data/corpus/`, rebuild/redeploy; with `AUTO_INGEST=true` the server
re-indexes changed files on start (unchanged chunks are skipped, removed files are purged).
