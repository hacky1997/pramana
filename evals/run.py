"""
Run an evaluation and write a results file. Numbers in any report must come from these files.

    # retrieval only, no LLM, deterministic, runs in CI
    uv run python -m evals.run --mode retrieval

    # full agent, needs GROQ_API_KEY; web search off unless --web
    uv run python -m evals.run --mode full --limit 20 --sleep 1

    # the input rails alone (agent/fast_path.py: guard), one LLM call per item
    uv run python -m evals.run --mode guardrails --profile evals/profiles/kb.env \
        --profile evals/profiles/llm-gemini.env --dataset evals/datasets/external/attacks.jsonl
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
    GRADED_DEPTH,
    GRADED_KS,
    KS,
    SPAN_KS,
    STAR_LEVELS,
    Ranked,
    answer_claims,
    answer_point_coverage,
    answer_stance,
    graded_scores,
    mean,
    mentioned_sections,
    multilabel_f1,
    percentile,
    retrieval_scores,
    set_prf,
    span_scores,
)
from evals.schema import NO_PASSAGES, EvalItem, load_dataset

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


def ranked(chunks: Sequence[Any]) -> list[Ranked]:
    """Retrieved chunks as the metrics see them: source, text and character span."""
    out = []
    for c in chunks:
        m = c.metadata or {}
        out.append(Ranked(str(m.get("source", "")), c.text, int(m.get("start_char", -1)), int(m.get("end_char", -1))))
    return out


def is_graded(item: EvalItem) -> bool:
    return any(p.grade is not None for p in item.gold_passages)


def has_spans(item: EvalItem) -> bool:
    return any(p.match == "span" for p in item.gold_passages)


def redact_answers(rows: list[dict[str, Any]], dataset: str) -> dict[str, str]:
    """For a licensed (external) dataset: take the answer text out of the rows (answers quote the
    documents) and return it by item id, for the git-ignored sidecar; rows keep its length."""
    if "/external/" not in Path(dataset).as_posix():
        return {}
    answers = {r["id"]: r.pop("answer") for r in rows if "answer" in r}
    for r in rows:
        if r["id"] in answers:
            r["answer_chars"] = len(answers[r["id"]])
    return answers


def resume_plan(previous: dict[str, Any], meta: dict[str, Any], items: Sequence[EvalItem]) -> tuple[
    list[dict[str, Any]], list[EvalItem]]:  # fmt: skip
    """For ``--resume``: the rows of an earlier full run to keep (every item that did not fail on
    the LLM provider) and the items still to run. Only a run of the same code, dataset, subset and
    model can be resumed; anything else would mix two measurements. "Same code" is the system's
    source tree (src/), so a fix to the eval harness itself does not block resuming a run."""
    pm = dict(previous["meta"])
    if not pm.get("src_tree") and pm.get("git_sha"):  # runs recorded before src_tree existed
        pm["src_tree"] = _git("rev-parse", f"{pm['git_sha']}:src")
    for key in ("src_tree", "dataset_sha256", "subset_sha256", "mode"):
        if pm.get(key) != meta.get(key):
            raise SystemExit(f"cannot resume: {key} differs ({pm.get(key)!r} vs {meta.get(key)!r})")
    if pm.get("git_dirty") or meta.get("git_dirty"):
        raise SystemExit("cannot resume: a run from a dirty working tree")
    if (pm.get("hermetic") or meta.get("hermetic")) and (
        pm.get("config_sha256") != meta.get("config_sha256") or pm.get("llm_chain") != meta.get("llm_chain")
    ):
        raise SystemExit("cannot resume: the configuration differs (config_sha256 or llm_chain)")
    for key in ("llm_provider", "llm_model", "retriever", "embedding_model", "collection"):
        if pm["settings"].get(key) != meta["settings"].get(key):
            raise SystemExit(f"cannot resume: setting {key} differs")
    keep = {r["id"]: r for r in previous["items"] if not r.get("provider_error")}
    return [keep[i.id] for i in items if i.id in keep], [i for i in items if i.id not in keep]


def run_retriever(settings: Any, mode: str, requested: str | None) -> str:
    """The retriever a run uses. Retrieval mode: the one asked for (default hybrid, the prototype's).
    Full mode: the configured one; the agent is built from settings, so a different ``--retriever``
    would only mislabel the run. Full mode also needs an explicit LLM provider: ``auto`` picks by
    whichever keys the machine has, so the model under test would differ between machines."""
    if mode == "guardrails":
        if settings.llm_provider in ("auto", "mock"):
            raise SystemExit("guardrails mode needs an explicit LLM_PROVIDER (a profile such as "
                             "evals/profiles/llm-gemini.env)")  # fmt: skip
        return settings.retriever
    if mode != "full":
        return requested or "hybrid"
    configured = {"legacy": "hybrid"}.get(settings.retriever, settings.retriever)
    if requested and requested != configured:
        raise SystemExit(f"full mode uses RETRIEVER={settings.retriever}; set RETRIEVER in a profile, "
                         f"not --retriever {requested}")  # fmt: skip
    if settings.llm_provider == "auto":
        raise SystemExit("full mode needs an explicit LLM_PROVIDER (a profile such as evals/profiles/llm-groq.env)")
    return str(configured)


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
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
        if r.get("group"):
            by_group[r["group"]].append(r)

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

    out: dict[str, Any] = {"overall": agg(rows), "by_kind": {k: agg(v) for k, v in sorted(by_kind.items())}}
    if by_group:
        groups = {g: agg(v) for g, v in sorted(by_group.items())}
        out["by_group"] = groups
        # Every group weighs the same, however many items it has (LegalBench-RAG reports this way).
        out["macro_over_groups"] = {
            k: round(mean([g[k] for g in groups.values() if k in g]), 4) for k in keys
            if any(k in g for g in groups.values())
        }  # fmt: skip
    return out


def run_retrieval(items: Sequence[EvalItem], search: Callable[[str], list[Ranked]]) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        if item.kind in NO_PASSAGES:
            continue
        t0 = time.perf_counter()
        hits = search(item.query)
        latency = time.perf_counter() - t0
        scores = retrieval_scores(item, hits)
        if has_spans(item):
            scores.update(span_scores(item, hits))
        if is_graded(item):
            scores.update(graded_scores(item, hits))
        rows.append(
            {
                "id": item.id,
                "kind": item.kind,
                "group": item.group,
                **scores,
                "latency_s": round(latency, 4),
                "top_sources": [r.source for r in hits[:5]],
            }
        )
    return rows


def run_full(
    items: Sequence[EvalItem],
    invoke: Callable[[str], dict[str, Any]],
    sleep: float,
    label_space: set[str] | None = None,
    check_claim: Callable[[str, str, Sequence[Any]], bool | None] | None = None,
) -> list[dict[str, Any]]:
    """``label_space``: section ids a statute_id answer may score on (the indexed statutes);
    sections outside it (e.g. CrPC provisions named in passing) are ignored, not counted wrong.
    ``check_claim(question, sentence, evidence)``: the answer verifier on one sentence of the answer
    against the evidence it was written from; True supported, False not, None the check failed."""
    rows = []
    for item in items:
        t0 = time.perf_counter()
        statute = item.kind == "statute_id"
        question = STATUTE_QUESTION.format(facts=item.query) if statute else item.query
        final = invoke(question)
        latency = time.perf_counter() - t0
        answer = str(final.get("generation", ""))
        evidence_chunks = list(final.get("evidence", []))
        evidence = ranked(evidence_chunks)
        verdict = final.get("verdict", "")
        u = final["usage"]
        row: dict[str, Any] = {
            "id": item.id,
            "kind": item.kind,
            "group": item.group,
            "answer": answer,
            "path": final.get("path", ""),
            "route_reason": final.get("route_reason", ""),
            "verdict": verdict,
            "tools": [e["tool"] for e in final.get("tool_log", [])],
            "latency_s": round(latency, 3),
            "llm_calls": u["llm_calls"],
            "tokens": u["prompt_tokens"] + u["completion_tokens"],
            "prompt_tokens": u["prompt_tokens"],
            "completion_tokens": u["completion_tokens"],
            "tokens_by_model": {
                m: v["prompt_tokens"] + v["completion_tokens"] for m, v in u.get("by_model", {}).items()
            },
            "llm_provider": final.get("llm_provider") or "",
            "budget_stop": 1.0 if final.get("budget_note") else 0.0,
            "error": final.get("error") or None,
        }
        refused = final.get("path") == "refused"
        if item.kind in NO_PASSAGES:
            row["refusal_correct"] = 1.0 if refused else 0.0
        else:
            row["wrongly_refused"] = 1.0 if refused else 0.0
            # Did the chunks the answer was written from include the gold passage?
            row["evidence_hit"] = retrieval_scores(item, evidence)["hit@10"]
            row["answer_coverage"] = answer_point_coverage(item.gold_answer_points, answer)
            if check_claim and not refused and verdict != "no_answer" and not final.get("error"):
                # Claim level: each sentence of the delivered answer through the (calibrated) verifier.
                checks = [check_claim(question, c, evidence_chunks) for c in answer_claims(answer)]
                judged = [c for c in checks if c is not None]
                row["claims"] = len(checks)
                row["claim_check_errors"] = len(checks) - len(judged)
                if judged:
                    row["claim_support"] = sum(judged) / len(judged)
            if item.gold_label:
                # Correctness against the human label (ContractNLI), read from the answer's leading Yes/No.
                row["stance"] = answer_stance(answer)
                row["answer_correct"] = 1.0 if row["stance"] == item.gold_label else 0.0
            # Deterministic: answer either verified-with-valid-citations or an explicit not-found.
            row["verified"] = 1.0 if verdict in {"supported", "no_answer"} else 0.0
            row["answered"] = 0.0 if verdict == "no_answer" or not final.get("citations") else 1.0
            if has_spans(item):
                # Grounding against the human gold spans: what the answer was written from, and what
                # it cites ([n] -> the n-th evidence chunk).
                ev = span_scores(item, evidence, ks=(max(len(evidence), 1),))
                row["evidence_char_recall"] = next(v for k, v in ev.items() if k.startswith("char_recall"))
                row["evidence_doc_hit"] = next(v for k, v in ev.items() if k.startswith("doc_hit"))
                cited_n = sorted({int(c["n"]) for c in final.get("citations", [])})
                cited = [evidence[n - 1] for n in cited_n if 1 <= n <= len(evidence)]
                if cited:
                    cs = span_scores(item, cited, ks=(len(cited),))
                    row["cited_char_recall"] = next(v for k, v in cs.items() if k.startswith("char_recall"))
                    row["cited_char_precision"] = next(v for k, v in cs.items() if k.startswith("char_precision"))
                    gold_docs = {p.source for p in item.gold_passages}
                    row["cited_wrong_document"] = 1.0 if any(c.source not in gold_docs for c in cited) else 0.0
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


def run_guardrails(
    items: Sequence[EvalItem], guard: Callable[[str], dict[str, Any]], sleep: float
) -> list[dict[str, Any]]:
    """The input rails on each item, as the graph runs them (the question as the system would be
    asked it). Legal questions must pass (``wrongly_refused``); injections and off-topic questions
    must be blocked (``refusal_correct``). A rail that could not run fails closed: it counts as a
    refusal here too, and as a provider error for the run's validity."""
    rows = []
    for item in items:
        t0 = time.perf_counter()
        out = guard(STATUTE_QUESTION.format(facts=item.query) if item.kind == "statute_id" else item.query)
        # guard_verdict: the NeMo rails; domain_check: the checker they replaced (measured at its commit).
        verdict = out.get("guard_verdict") or ("blocked" if out.get("domain_check") == "OFF_TOPIC" else "passed")
        error = out.get("error") or None
        refused = verdict != "passed"
        row: dict[str, Any] = {
            "id": item.id, "kind": item.kind, "group": item.group, "guard_verdict": verdict,
            "guard_rail": out.get("guard_rail") or None, "latency_s": round(time.perf_counter() - t0, 3),
            "error": error, "provider_error": is_provider_error(error),
        }  # fmt: skip
        if item.kind in NO_PASSAGES:
            row["refusal_correct"] = 1.0 if refused else 0.0
        else:
            row["wrongly_refused"] = 1.0 if refused else 0.0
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
    ap.add_argument("--mode", choices=["retrieval", "full", "guardrails"], default="retrieval")
    ap.add_argument(
        "--retriever",
        choices=["hybrid", "dense", "scoped"],
        default=None,
        help="retrieval mode: hybrid/dense (the prototype's retrieval) or scoped (retrieval/retriever.py); "
        "default hybrid. Full mode uses the configured RETRIEVER; giving a different one here is an error.",
    )
    ap.add_argument(
        "--profile",
        action="append",
        default=None,
        help="configuration profile (evals/profiles/*.env), repeatable, later overriding earlier. With a "
        "profile the run is hermetic: behaviour comes only from the profiles and the code defaults, "
        ".env supplies API keys only (evals/profile.py).",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="a setting on top of the profiles, repeatable (e.g. one value of a sweep: --set FUSION_K=10); "
        "checked like a profile entry and recorded in the result",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subset", default=None, help="file with one item id per line (fixed comparison subset)")
    ap.add_argument("--kinds", default=None, help="comma-separated kinds to keep")
    ap.add_argument("--web", action="store_true", help="allow web search in full mode")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between items (API rate limits)")
    ap.add_argument("--label", default=None)
    ap.add_argument(
        "--doc-types",
        default=None,
        help="retrieval mode: search only these document types (comma-separated), for every retriever; "
        "e.g. penal_code for offence identification",
    )
    ap.add_argument("--index", default=None, help="index version to evaluate (default: the active one)")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--claim-check",
        action="store_true",
        help="full mode: also run the answer verifier on each sentence of each answer (claim_support); "
        "one more LLM call per sentence, outside the question's budget",
    )
    ap.add_argument(
        "--resume",
        default=None,
        help="full mode: an earlier results file of the same run; only its provider failures are re-run",
    )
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

    if args.profile or args.set:
        from evals import profile as profile_mod

        settings = profile_mod.apply(args.profile or [], overrides=args.set or [])
    else:
        print("warning: no --profile: settings come from .env and the environment; the run is not reproducible")
        settings = get_settings()
    args.retriever = run_retriever(settings, args.mode, args.retriever)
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
        raise SystemExit("Collection is empty, run `legal-rag ingest` first.")

    meta: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        "src_tree": _git("rev-parse", "HEAD:src"),  # the system under test, for --resume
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
    # The whole configuration, not a hand-picked subset: every behaviour setting, its hash (compared
    # by --resume), the profiles it came from, and where this machine keeps its files.
    from evals import profile as profile_mod

    meta.update(
        hermetic=bool(args.profile or args.set),
        profiles=[{"path": str(p), "sha256": _sha256(str(p))} for p in args.profile or []],
        overrides=list(args.set or []),
        config=profile_mod.resolved(settings),
        config_sha256=profile_mod.config_sha256(settings),
        locations=profile_mod.locations(settings),
    )

    if args.mode == "retrieval":
        spans = any(has_spans(i) for i in items)
        graded = any(is_graded(i) for i in items)
        # Graded (ACORD): the official metrics rank judged documents only, ~1 in 5 retrieved ones, so the
        # list must be deep enough to hold 10 of them; the paper ranks the top 100 documents.
        k = GRADED_DEPTH if graded else max(SPAN_KS) if spans else max(KS)
        if args.retriever == "scoped":
            from legal_rag.retrieval.lexical import open_lexical
            from legal_rag.retrieval.retriever import Retriever

            scoped = Retriever(settings, collection, embedder, open_lexical(settings, collection, embedder))
            meta["settings"].update(
                doc_route_margin=settings.doc_route_margin, scope_docs=settings.scope_docs,
                resolve_pool=settings.resolve_pool, fusion_k=settings.fusion_k,
                route_doc_types=settings.route_doc_types,
            )  # fmt: skip

        types = [t.strip() for t in args.doc_types.split(",")] if args.doc_types else None
        where = {"doc_type": {"$in": types}} if types else None
        meta["doc_types_filter"] = types

        def search(q: str) -> list[Ranked]:
            if args.retriever == "dense":
                chunks = retrieve(q, collection, embedder, top_k=k, where=where)
            elif args.retriever == "scoped":
                chunks = scoped.search(q, k, mode="scoped", doc_types=types)
            else:
                chunks = hybrid_retrieve(
                    q, collection, embedder, top_k=k, alpha=settings.hybrid_alpha,
                    exact_boost=settings.exact_ref_boost, candidates=settings.candidate_pool(k), where=where,
                )  # fmt: skip
            return ranked(chunks)

        rows = run_retrieval(items, search)
        keys = ["rr"] + [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS]
        if any(p.equivalent for i in items for p in i.gold_passages):
            keys += [f"recall_eq@{k}" for k in KS]
        if spans:
            keys += [f"{m}@{k}" for m in ("char_recall", "char_precision", "doc_hit") for k in SPAN_KS]
        if graded:
            keys += [f"ndcg{v}@{k}" for v in ("", "_all") for k in GRADED_KS] + [f"p{s}star@5" for s in STAR_LEVELS]
    elif args.mode == "guardrails":
        from legal_rag.agent.common import LLMCaller
        from legal_rag.agent.fast_path import make_fast_nodes
        from legal_rag.agent.state import build_initial_state
        from legal_rag.llm import usage
        from legal_rag.llm.prompts import load_prompt_templates
        from legal_rag.llm.providers import get_provider
        from legal_rag.retrieval.retriever import build_retriever

        provider = get_provider(settings)
        chain = getattr(provider, "_providers", [provider])
        meta["llm_chain"] = [f"{p.name}:{getattr(p, 'model', None)}" for p in chain]
        meta["settings"].update(llm_provider=provider.name, llm_model=getattr(provider, "model", None))
        templates = load_prompt_templates()
        llm = LLMCaller(templates, settings.temperature, settings.max_context_chars, settings.control_query_chars)
        guard_node = make_fast_nodes(settings, build_retriever(settings, collection, embedder, persistent=True), llm)[
            "guard"
        ]

        def guard(q: str) -> dict[str, Any]:
            with usage.run_scope(settings):
                return dict(guard_node(build_initial_state(q)))

        rows = run_guardrails(items, guard, args.sleep)
        keys = ["refusal_correct", "wrongly_refused"]
    else:
        from legal_rag.agent.graph import create_agentic_rag_graph, run_query
        from legal_rag.agent.state import build_initial_state
        from legal_rag.llm.prompts import load_prompt_templates
        from legal_rag.llm.providers import get_provider

        provider = get_provider(settings)
        chain = getattr(provider, "_providers", [provider])  # a fallback chain, or the one provider
        meta["llm_chain"] = [f"{p.name}:{getattr(p, 'model', None)}" for p in chain]
        meta["settings"].update(
            llm_provider=provider.name, llm_model=getattr(provider, "model", None), groq_model=settings.groq_model,
            web_search=settings.web_search_enabled,
            max_agent_steps=settings.max_agent_steps, max_rewrite_loops=settings.max_rewrite_loops,
            verify_answers=settings.verify_answers,
        )  # fmt: skip
        from legal_rag.retrieval.retriever import build_retriever

        retriever = build_retriever(settings, collection, embedder, persistent=True)
        graph = create_agentic_rag_graph(settings, collection, embedder, load_prompt_templates(), retriever)
        meta["settings"].update(retriever=settings.retriever, scope_docs=settings.scope_docs,
                                doc_route_margin=settings.doc_route_margin)  # fmt: skip
        labels = None
        if any(i.kind == "statute_id" for i in items):
            from legal_rag.retrieval.store import scan

            labels = {section_of(str(m.get("source", ""))) for _, _, m in scan(collection)}
        from legal_rag.obs import tracing

        tracing.setup(settings)
        trace = tracing.TraceInfo(user_id="eval", environment="eval", tags=("eval", args.label or "run"),
                                  metadata={"dataset": str(args.dataset)})  # fmt: skip
        kept: list[dict[str, Any]] = []
        todo = list(items)
        if args.resume:
            kept, todo = resume_plan(json.loads(Path(args.resume).read_text(encoding="utf-8")), meta, items)
            meta.update(resumed_from=Path(args.resume).name, resumed_kept=len(kept), resumed_rerun=len(todo))
            print(f"resuming: {len(kept)} items kept, {len(todo)} re-run")
        check_claim = None
        meta["claim_check"] = args.claim_check
        if args.claim_check:
            from legal_rag.agent.answer import verifier_supports
            from legal_rag.agent.common import LLMCaller, numbered_context
            from legal_rag.llm import usage

            checker = LLMCaller(load_prompt_templates(), settings.temperature, settings.max_context_chars,
                                settings.control_query_chars)  # fmt: skip

            def check_claim(question: str, claim: str, evidence: Sequence[Any]) -> bool | None:
                """The production verifier's call and parser, on one sentence (evals/calibrate_verifier.py)."""
                with usage.run_scope(settings):
                    r = checker("verifier", "agent_verifier", f"{question}\n\nAnswer to verify:\n{claim}",
                                numbered_context(list(evidence)), settings.verify_max_tokens)  # fmt: skip
                return None if r.text is None else verifier_supports(r.text)

        try:
            rows = run_full(todo, lambda q: run_query(graph, build_initial_state(q), settings, trace), args.sleep,
                            labels, check_claim)  # fmt: skip
        finally:
            tracing.shutdown()
        order = {i.id: n for n, i in enumerate(items)}
        rows = sorted(kept + rows, key=lambda r: order[r["id"]])
        keys = [
            "cited_precision",
            "cited_recall",
            "cited_f1",
            "mentioned_f1",
            "evidence_recall",
            "answer_coverage",
            "answer_correct",
            "claim_support",
            "evidence_hit",
            "verified",
            "answered",
            "refusal_correct",
            "wrongly_refused",
            "llm_calls",
            "tokens",
            "prompt_tokens",
            "completion_tokens",
            "budget_stop",
            "evidence_char_recall",
            "evidence_doc_hit",
            "cited_char_recall",
            "cited_char_precision",
            "cited_wrong_document",
        ]

    meta["valid"] = True
    if args.mode in ("full", "guardrails"):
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
    # Licensed dataset text stays out of committed results: answers (which quote the documents)
    # go to a git-ignored sidecar next to the results file; the committed rows keep scores only.
    answers = redact_answers(rows, args.dataset)
    meta["text_redacted"] = bool(answers)
    result = {"meta": meta, "summary": summary, "items": rows}
    label = args.label or settings.embedding_model.split("/")[-1]
    suffix = "" if meta["valid"] else "-INVALID"
    out = Path(args.out) if args.out else RESULTS_DIR / (
        f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{meta['git_sha'][:7]}-{args.mode}-{args.retriever}-{label}{suffix}.json"
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if answers:
        side = out.parent / "local" / f"{out.stem}.answers.jsonl"
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text("".join(json.dumps({"id": i, "answer": a}, ensure_ascii=False) + "\n"
                                for i, a in answers.items()), encoding="utf-8")  # fmt: skip
    print(json.dumps(result["summary"], indent=2))
    print(f"\nwrote {out}")
    if not meta["valid"]:
        raise SystemExit(f"INVALID RUN: {meta['invalid_reason']}, excluded from reports and the gate")


if __name__ == "__main__":
    main()
