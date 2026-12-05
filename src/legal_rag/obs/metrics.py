"""
Prometheus metrics, exposed at GET /metrics.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

REGISTRY = CollectorRegistry(auto_describe=True)

REQUESTS = Counter(
    "rag_requests_total", "Answered queries by route and verification verdict", ["path", "verdict"], registry=REGISTRY
)
REQUEST_SECONDS = Histogram(
    "rag_request_seconds", "End-to-end query latency", ["path"], registry=REGISTRY,
    buckets=(0.5, 1, 2, 4, 8, 15, 30, 60, 120),
)  # fmt: skip
NODE_SECONDS = Histogram(
    "rag_node_seconds", "Time spent in each graph node", ["node"], registry=REGISTRY,
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)  # fmt: skip
LLM_CALLS_PER_REQUEST = Histogram(
    "rag_llm_calls_per_request", "LLM calls per query", ["path"], registry=REGISTRY,
    buckets=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32),
)  # fmt: skip
# Per LLM call, from llm/meter.py. outcome: ok | error | cancelled (a stream stopped early).
LLM_CALLS = Counter("rag_llm_calls_total", "LLM calls", ["provider", "model", "outcome"], registry=REGISTRY)
# kind: prompt | completion | reasoning (reasoning is part of completion, when reported).
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens", ["provider", "model", "kind"], registry=REGISTRY)
LLM_TOKENS_ESTIMATED = Counter(
    "rag_llm_tokens_estimated_total", "LLM tokens estimated because the provider reported none",
    ["provider", "model"], registry=REGISTRY,
)  # fmt: skip
# Each HTTP attempt to a hosted API, retries included. status: ok | timeout | connection | HTTP code.
LLM_ATTEMPTS = Counter("rag_llm_attempts_total", "Hosted LLM API attempts", ["provider", "status"], registry=REGISTRY)
TOOL_CALLS = Counter("rag_tool_calls_total", "Agent tool calls", ["tool"], registry=REGISTRY)
BUDGET_STOPS = Counter("rag_budget_stops_total", "Runs cut short by a budget", registry=REGISTRY)
ERRORS = Counter("rag_errors_total", "Runs that recorded an LLM/tool error", registry=REGISTRY)
UPLOADS = Counter("rag_uploads_total", "Document uploads", ["outcome"], registry=REGISTRY)
INGEST_JOBS = Counter("rag_ingest_jobs_total", "Admin ingest jobs finished", ["kind", "status"], registry=REGISTRY)
INGEST_SECONDS = Histogram("rag_ingest_job_seconds", "Admin ingest job duration", ["kind"], registry=REGISTRY)
HTTP_REJECTS = Counter("rag_http_rejects_total", "Requests rejected", ["reason"], registry=REGISTRY)


def observe_run(final: dict[str, object], seconds: float) -> None:
    path = str(final.get("path") or "unknown")
    REQUESTS.labels(path, str(final.get("verdict") or "none")).inc()
    REQUEST_SECONDS.labels(path).observe(seconds)
    usage = final.get("usage")
    if isinstance(usage, dict):
        LLM_CALLS_PER_REQUEST.labels(path).observe(float(usage.get("llm_calls", 0)))
    for entry in final.get("tool_log") or []:  # type: ignore[attr-defined]
        TOOL_CALLS.labels(str(entry.get("tool"))).inc()
    if final.get("budget_note"):
        BUDGET_STOPS.inc()
    if final.get("error"):
        ERRORS.inc()


def render() -> bytes:
    return generate_latest(REGISTRY)
