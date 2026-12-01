"""
Run an evaluation and write a results file. Numbers in any report must come from these files.

    # retrieval only - no LLM, deterministic, runs in CI
    uv run python -m evals.run --mode retrieval

    # full agent - needs GROQ_API_KEY; web search off unless --web
    uv run python -m evals.run --mode full --limit 20 --sleep 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.metrics import KS, Ranked, answer_point_coverage, mean, percentile, retrieval_scores
from evals.schema import EvalItem, load_dataset

RESULTS_DIR = Path("evals/results")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603,S607
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CountingProvider:
    """Wraps the real provider to count LLM calls per eval item."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls = 0

    def complete(self, messages: Any, max_tokens: int, temperature: float, task: str | None = None) -> str:
        self.calls += 1
        return str(self.inner.complete(messages, max_tokens, temperature, task=task))

    def __getattr__(self, attr: str) -> Any:  # tools/stream/usage added later delegate transparently
        return getattr(self.inner, attr)


def _summarise(rows: Sequence[dict[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)

    def agg(group: Sequence[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(group)}
        for k in keys:
            vals = [r[k] for r in group if r.get(k) is not None]
            if vals:
                out[k] = round(mean(vals), 4)
        lat = [r["latency_s"] for r in group if r.get("latency_s") is not None]
        if lat:
            out["latency_p50_s"] = round(percentile(lat, 50), 3)
            out["latency_p95_s"] = round(percentile(lat, 95), 3)
        return out

    return {"overall": agg(rows), "by_kind": {k: agg(v) for k, v in sorted(by_kind.items())}}


def run_retrieval(items: Sequence[EvalItem], search: Callable[[str], list[Ranked]]) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        if item.kind == "off_topic":
            continue
        t0 = time.perf_counter()
        ranked = search(item.query)
        scores = retrieval_scores(item, ranked)
        rows.append(
            {
                "id": item.id,
                "kind": item.kind,
                **scores,
                "latency_s": round(time.perf_counter() - t0, 4),
                "top_sources": [r.source for r in ranked[:5]],
            }
        )
    return rows


def run_full(
    items: Sequence[EvalItem], invoke: Callable[[str], dict[str, Any]], counter: CountingProvider, sleep: float
) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        counter.calls = 0
        t0 = time.perf_counter()
        final = invoke(item.query)
        latency = time.perf_counter() - t0
        answer = str(final.get("generation", ""))
        ctx = [Ranked(str(c.metadata.get("source", "")), c.text) for c in final.get("retrieved_chunks", [])]
        row: dict[str, Any] = {
            "id": item.id,
            "kind": item.kind,
            "answer": answer,
            "latency_s": round(latency, 3),
            "llm_calls": counter.calls,
            "loops": final.get("loop_count", 0),
            "web_searches": final.get("web_search_count", 0),
            "route": final.get("route_decision", ""),
            "error": final.get("error") or None,
        }
        refused = final.get("domain_check") == "OFF_TOPIC"
        if item.kind == "off_topic":
            row["refusal_correct"] = 1.0 if refused else 0.0
        else:
            row["wrongly_refused"] = 1.0 if refused else 0.0
            row["context_hit"] = retrieval_scores(item, ctx)["hit@10"]
            row["answer_coverage"] = answer_point_coverage(item.gold_answer_points, answer)
        rows.append(row)
        if sleep:
            time.sleep(sleep)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="evals/datasets/derived.jsonl")
    ap.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    ap.add_argument("--retriever", choices=["hybrid", "dense"], default="hybrid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--kinds", default=None, help="comma-separated kinds to keep")
    ap.add_argument("--web", action="store_true", help="allow web search in full mode")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between items (API rate limits)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from legal_rag.retrieval.embeddings import load_embedding_model
    from legal_rag.retrieval.search import hybrid_retrieve, load_collection, retrieve
    from legal_rag.settings import get_settings

    items = load_dataset(args.dataset)
    if args.kinds:
        keep = set(args.kinds.split(","))
        items = [i for i in items if i.kind in keep]
    if args.limit:
        items = items[: args.limit]

    settings = get_settings()
    if not args.web:
        settings = settings.model_copy(update={"web_search_enabled": False})
    collection = load_collection(settings)
    if collection.count() == 0:
        raise SystemExit("Collection is empty - run `legal-rag ingest` first.")
    model, tok = load_embedding_model(settings.embedding_model, settings.device)

    meta: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "mode": args.mode,
        "dataset": args.dataset,
        "dataset_sha256": _sha256(args.dataset),
        "n_items": len(items),
        "settings": {
            "embedding_model": settings.embedding_model,
            "collection": settings.chroma_collection_name,
            "indexed_chunks": collection.count(),
            "chunking_strategy": settings.chunking_strategy,
            "chunk_size": settings.chunk_size,
            "top_k": settings.top_k,
            "hybrid_alpha": settings.hybrid_alpha,
            "retriever": args.retriever,
        },
    }

    if args.mode == "retrieval":
        k = max(KS)

        def search(q: str) -> list[Ranked]:
            if args.retriever == "dense":
                chunks = retrieve(q, collection, model, tok, settings.device, top_k=k)
            else:
                chunks = hybrid_retrieve(
                    q, collection, model, tok, settings.device, top_k=k,
                    alpha=settings.hybrid_alpha, exact_boost=settings.exact_ref_boost,
                )  # fmt: skip
            return [Ranked(str(c.metadata.get("source", "")), c.text) for c in chunks]

        rows = run_retrieval(items, search)
        keys = ["rr"] + [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS]
    else:
        from legal_rag.agent.graph import create_agentic_rag_graph
        from legal_rag.agent.state import build_initial_state
        from legal_rag.llm.prompts import load_prompt_templates
        from legal_rag.llm.providers import get_provider, set_provider

        counter = CountingProvider(get_provider(settings))
        set_provider(counter)  # type: ignore[arg-type]
        meta["settings"].update(llm_provider=counter.name, groq_model=settings.groq_model,
                                web_search=settings.web_search_enabled)  # fmt: skip
        graph = create_agentic_rag_graph(settings, collection, model, tok, load_prompt_templates())
        rows = run_full(items, lambda q: dict(graph.invoke(build_initial_state(q))), counter, args.sleep)
        keys = ["answer_coverage", "context_hit", "refusal_correct", "wrongly_refused", "llm_calls"]

    result = {"meta": meta, "summary": _summarise(rows, keys), "items": rows}
    label = args.label or settings.embedding_model.split("/")[-1]
    out = Path(args.out) if args.out else RESULTS_DIR / (
        f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{meta['git_sha'][:7]}-{args.mode}-{args.retriever}-{label}.json"
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
