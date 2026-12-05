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
import re
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.metrics import (
    KS,
    Ranked,
    answer_point_coverage,
    mean,
    mentioned_sections,
    multilabel_f1,
    percentile,
    retrieval_scores,
    set_prf,
)
from evals.schema import EvalItem, load_dataset

RESULTS_DIR = Path("evals/results")

# A full run is only a measurement of the system if the LLM provider actually answered.
# DECISION: >10% of items failing on provider errors (rate limits, outages, empty completions)
# marks the run invalid: it is written for debugging but excluded from reports and the gate.
MAX_PROVIDER_ERROR_RATE = 0.10
# Stop early once this many items have run and over half failed on the provider: spending the
# rest of the quota cannot make the run valid.
ABORT_AFTER = 6
_PROVIDER_ERROR = re.compile(
    r"LLMError|request failed|stream failed|client error|returned an empty|returned no choices"
)


# DECISION: statute-identification items (IL-TUR LSI) carry bare case facts; the system is asked
# the task's question in plain words. The facts have section numbers masked as <SECTION>.
STATUTE_QUESTION = (
    "Which sections of the Indian Penal Code apply to the facts below? Name every applicable section.\n\nFacts: {facts}"
)


def section_of(source: str) -> str:
    """'ipc/Section_120B.txt' -> 'Section 120B' (inverse of evals.external.iltur_lsi.statute_file)."""
    return Path(source).stem.replace("_", " ")


def is_provider_error(error: str | None) -> bool:
    return bool(error and _PROVIDER_ERROR.search(error))


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603,S607
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    items: Sequence[EvalItem],
    invoke: Callable[[str], dict[str, Any]],
    sleep: float,
    label_space: set[str] | None = None,
) -> list[dict[str, Any]]:
    """``label_space``: section ids a statute_id answer may score on (the indexed statutes);
    sections outside it (e.g. CrPC provisions named in passing) are ignored, not counted wrong."""
    rows = []
    for item in items:
        t0 = time.perf_counter()
        statute = item.kind == "statute_id"
        final = invoke(STATUTE_QUESTION.format(facts=item.query) if statute else item.query)
        latency = time.perf_counter() - t0
        answer = str(final.get("generation", ""))
        evidence = [Ranked(str(c.metadata.get("source", "")), c.text) for c in final.get("evidence", [])]
        verdict = final.get("verdict", "")
        row: dict[str, Any] = {
            "id": item.id,
            "kind": item.kind,
            "answer": answer,
            "path": final.get("path", ""),
            "route_reason": final.get("route_reason", ""),
            "verdict": verdict,
            "tools": [e["tool"] for e in final.get("tool_log", [])],
            "latency_s": round(latency, 3),
            "llm_calls": final["usage"]["llm_calls"],
            "tokens": final["usage"]["prompt_tokens"] + final["usage"]["completion_tokens"],
            "error": final.get("error") or None,
        }
        refused = final.get("path") == "refused"
        if item.kind == "off_topic":
            row["refusal_correct"] = 1.0 if refused else 0.0
        else:
            row["wrongly_refused"] = 1.0 if refused else 0.0
            # Did the chunks the answer was written from include the gold passage?
            row["evidence_hit"] = retrieval_scores(item, evidence)["hit@10"]
            row["answer_coverage"] = answer_point_coverage(item.gold_answer_points, answer)
            # Deterministic: answer either verified-with-valid-citations or an explicit not-found.
            row["verified"] = 1.0 if verdict in {"supported", "no_answer"} else 0.0
            row["answered"] = 0.0 if verdict == "no_answer" or not final.get("citations") else 1.0
        if statute:
            gold = {section_of(p.source) for p in item.gold_passages}
            # Primary: sections the answer cites as [n] (grounded in a retrieved statute).
            cited = {section_of(c["source"]) for c in final.get("citations", [])}
            mentioned = mentioned_sections(answer)
            if label_space is not None:
                cited, mentioned = cited & label_space, mentioned & label_space
            row.update(gold_sections=sorted(gold), cited_sections=sorted(cited), mentioned_sections=sorted(mentioned))
            row.update({f"cited_{k}": v for k, v in set_prf(gold, cited).items()})
            row.update({f"mentioned_{k}": v for k, v in set_prf(gold, mentioned).items()})
            row["evidence_recall"] = retrieval_scores(item, evidence)["recall@10"]
        row["provider_error"] = is_provider_error(row["error"])
        rows.append(row)
        failed = sum(r["provider_error"] for r in rows)
        if len(rows) >= ABORT_AFTER and failed / len(rows) > 0.5:
            print(f"aborting: {failed}/{len(rows)} items failed on the LLM provider")
            break
        if sleep:
            time.sleep(sleep)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="evals/datasets/derived.jsonl")
    ap.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    ap.add_argument("--retriever", choices=["hybrid", "dense"], default="hybrid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subset", default=None, help="file with one item id per line (fixed comparison subset)")
    ap.add_argument("--kinds", default=None, help="comma-separated kinds to keep")
    ap.add_argument("--web", action="store_true", help="allow web search in full mode")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between items (API rate limits)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--index", default=None, help="index version to evaluate (default: the active one)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from legal_rag.retrieval.search import hybrid_retrieve, retrieve
    from legal_rag.retrieval.store import open_index
    from legal_rag.settings import get_settings

    items = load_dataset(args.dataset)
    if args.kinds:
        keep = set(args.kinds.split(","))
        items = [i for i in items if i.kind in keep]
    if args.subset:
        wanted = [ln.strip() for ln in Path(args.subset).read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_id = {i.id: i for i in items}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise SystemExit(f"subset ids not in dataset: {missing[:3]}")
        items = [by_id[w] for w in wanted]
    if args.limit:
        items = items[: args.limit]

    settings = get_settings()
    if not args.web:
        settings = settings.model_copy(update={"web_search_enabled": False})
    if args.index:  # a version not (yet) active: `legal-rag index eval`
        from legal_rag.retrieval.registry import IndexRegistry
        from legal_rag.retrieval.store import open_version

        fingerprint = IndexRegistry(settings.vector_db_dir).get(args.index)["fingerprint"]
        embedder, collection = open_version(settings, args.index, fingerprint)
        # Report the settings the index was built with, not the ones in .env.
        settings = settings.model_copy(update={
            "embedding_model": fingerprint["embedding_model"], "chunking_strategy": fingerprint["chunking_strategy"],
            "chunk_size": fingerprint["chunk_size"], "chunk_overlap": fingerprint["chunk_overlap"],
        })  # fmt: skip
    else:
        embedder, collection = open_index(settings)
    if collection.count() == 0:
        raise SystemExit("Collection is empty - run `legal-rag ingest` first.")

    meta: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        # results files themselves don't make a run "dirty"
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!evals/results")),
        "mode": args.mode,
        "dataset": args.dataset,
        "dataset_sha256": _sha256(args.dataset),
        "subset": args.subset,
        "subset_sha256": _sha256(args.subset) if args.subset else None,
        "n_items": len(items),
        "index": collection.name,
        "settings": {
            "embedding_model": settings.embedding_model,
            "collection": collection.name,
            "indexed_chunks": collection.count(),
            "chunking_strategy": settings.chunking_strategy,
            "chunk_size": settings.chunk_size,
            "top_k": settings.top_k,
            "hybrid_alpha": settings.hybrid_alpha,
            "chunk_overlap": settings.chunk_overlap,
            "candidate_pool_factor": settings.candidate_pool_factor,
            "candidate_pool_min": settings.candidate_pool_min,
            "retriever": args.retriever,
        },
    }

    if args.mode == "retrieval":
        k = max(KS)

        def search(q: str) -> list[Ranked]:
            if args.retriever == "dense":
                chunks = retrieve(q, collection, embedder, top_k=k)
            else:
                chunks = hybrid_retrieve(
                    q, collection, embedder, top_k=k, alpha=settings.hybrid_alpha,
                    exact_boost=settings.exact_ref_boost, candidates=settings.candidate_pool(k),
                )  # fmt: skip
            return [Ranked(str(c.metadata.get("source", "")), c.text) for c in chunks]

        rows = run_retrieval(items, search)
        keys = ["rr"] + [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS]
    else:
        from legal_rag.agent.graph import create_agentic_rag_graph, run_query
        from legal_rag.agent.state import build_initial_state
        from legal_rag.llm.prompts import load_prompt_templates
        from legal_rag.llm.providers import get_provider

        provider = get_provider(settings)
        meta["settings"].update(
            llm_provider=provider.name, llm_model=getattr(provider, "model", None), groq_model=settings.groq_model,
            web_search=settings.web_search_enabled,
            max_agent_steps=settings.max_agent_steps, max_rewrite_loops=settings.max_rewrite_loops,
            verify_answers=settings.verify_answers,
        )  # fmt: skip
        graph = create_agentic_rag_graph(settings, collection, embedder, load_prompt_templates())
        labels = None
        if any(i.kind == "statute_id" for i in items):
            metas = collection.get(include=["metadatas"])["metadatas"] or []
            labels = {section_of(str(m.get("source", ""))) for m in metas}
        from legal_rag.obs import langfuse

        langfuse.setup(settings)
        trace = langfuse.TraceInfo(user_id="eval", environment="eval", tags=("eval", args.label or "run"),
                                   metadata={"dataset": str(args.dataset)})  # fmt: skip
        try:
            rows = run_full(items, lambda q: run_query(graph, build_initial_state(q), settings, trace), args.sleep,
                            labels)  # fmt: skip
        finally:
            langfuse.shutdown()
        keys = [
            "cited_precision",
            "cited_recall",
            "cited_f1",
            "mentioned_f1",
            "evidence_recall",
            "answer_coverage",
            "evidence_hit",
            "verified",
            "answered",
            "refusal_correct",
            "wrongly_refused",
            "llm_calls",
            "tokens",
        ]

    meta["valid"] = True
    if args.mode == "full":
        failed = sum(r["provider_error"] for r in rows)
        meta["provider_errors"] = failed
        meta["n_completed"] = len(rows)
        rate = failed / max(len(items), 1) if len(rows) == len(items) else 1.0
        meta["valid"] = rate <= MAX_PROVIDER_ERROR_RATE
        if not meta["valid"]:
            meta["invalid_reason"] = f"{failed}/{len(rows)} items failed on the LLM provider" + (
                "" if len(rows) == len(items) else f" (aborted after {len(rows)} of {len(items)})"
            )
    summary = _summarise(rows, keys)
    scored = [r for r in rows if "gold_sections" in r]
    if scored:  # dataset-level multi-label scores, as IL-TUR reports them (macro-F1)
        gold = [set(r["gold_sections"]) for r in scored]
        summary["classification"] = {
            kind: {k: round(v, 4) for k, v in multilabel_f1(gold, [set(r[f"{kind}_sections"]) for r in scored]).items()}
            for kind in ("cited", "mentioned")
        }  # fmt: skip
    result = {"meta": meta, "summary": summary, "items": rows}
    label = args.label or settings.embedding_model.split("/")[-1]
    suffix = "" if meta["valid"] else "-INVALID"
    out = Path(args.out) if args.out else RESULTS_DIR / (
        f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{meta['git_sha'][:7]}-{args.mode}-{args.retriever}-{label}{suffix}.json"
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"\nwrote {out}")
    if not meta["valid"]:
        raise SystemExit(f"INVALID RUN: {meta['invalid_reason']} - excluded from reports and the gate")


if __name__ == "__main__":
    main()
