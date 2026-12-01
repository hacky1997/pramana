"""
Generate the results tables in README.md from committed evals/results/*.json.

    uv run python -m evals.report          # rewrites the block between the README markers
    uv run python -m evals.report --check  # CI: fail if README is out of date

Nothing in the table is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

RESULTS = Path("evals/results")
README = Path("README.md")
START, END = "<!-- results:start -->", "<!-- results:end -->"


def _fmt(v: Any, pct: bool = True) -> str:
    if v is None:
        return "–"
    return f"{v * 100:.0f}%" if pct else f"{v:g}"


def _runs() -> list[tuple[str, dict[str, Any]]]:
    runs = []
    for p in sorted(RESULTS.glob("*.json")):
        if p.name.startswith("baseline-"):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if not data["meta"].get("valid", True):  # provider failures: not a measurement
            continue
        runs.append((p.name, data))
    return runs


def _sweep_table(name: str, r: dict[str, Any], prior: dict[str, Any] | None, top: int = 5) -> list[str]:
    m, d = r["meta"], r["meta"]["defaults"]
    is_default = lambda p: (p["chunk_size"], p["chunk_overlap"], p["hybrid_alpha"]) == (  # noqa: E731
        d["chunk_size"], d["chunk_overlap"], d["hybrid_alpha"])  # fmt: skip
    ranked = sorted(r["grid"], key=lambda p: (p["overall"]["recall@5"], p["overall"]["rr"]), reverse=True)
    shown = ranked[:top] + [p for p in ranked[top:] if is_default(p)]
    lines = [
        f"**Sweep: `{Path(m['dataset']).name}`** ({m['n_items']} items, {m['embedding_model']}, "
        f"{m['chunking_strategy']} chunking; top {top} of {len(ranked)} grid points by recall@5, "
        f"current default marked; `{name[:-5]}`)",
        "",
        "| chunk size | overlap | alpha | chunks | hit@1 | recall@5 | recall@10 | MRR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in shown:
        o, star = p["overall"], " ← default" if is_default(p) else ""
        lines.append(
            f"| {p['chunk_size']} | {p['chunk_overlap']} | {p['hybrid_alpha']}{star} | {p['chunks']} | "
            f"{_fmt(o['hit@1'])} | {_fmt(o['recall@5'])} | {_fmt(o['recall@10'])} | {o['rr']:.2f} |"
        )
    if prior:
        o = prior["summary"]["overall"]
        lines.append(
            f"| *most-cited sections, no retrieval* | | | | {_fmt(o['hit@1'])} | {_fmt(o['recall@5'])} | "
            f"{_fmt(o['recall@10'])} | {o['rr']:.2f} |"
        )
    return [*lines, ""]


def build() -> str:
    lines: list[str] = []
    runs = _runs()
    retr = [(n, r) for n, r in runs if r["meta"]["mode"] == "retrieval"]
    full = [(n, r) for n, r in runs if r["meta"]["mode"] == "full"]

    if retr:
        lines += [
            "**Retrieval** (no LLM; `derived.jsonl`; factual = case→provisions items, the discriminating subset)",
            "",
            "| run | embedding model | retriever | chunks | hit@1 | hit@5 | MRR | factual hit@1 | factual hit@5 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, r in retr:
            s, o = r["meta"]["settings"], r["summary"]["overall"]
            f = r["summary"]["by_kind"].get("factual", {})
            lines.append(
                f"| `{name[:-5]}` | {s['embedding_model']} | {s['retriever']} | {s['indexed_chunks']} | "
                f"{_fmt(o.get('hit@1'))} | {_fmt(o.get('hit@5'))} | {o.get('rr', 0):.2f} | "
                f"{_fmt(f.get('hit@1'))} | {_fmt(f.get('hit@5'))} |"
            )
        lines.append("")
    if full:
        lines += [
            "**Full system** (LLM in the loop; `verified` is an LLM-judged grounding check, not accuracy)",
            "",
            "| run | items | embedding | LLM | answer coverage | evidence hit | verified | LLM calls (mean) "
            "| p50 / p95 latency |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, r in full:
            s, o = r["meta"]["settings"], r["summary"]["overall"]
            llm = s.get("llm_model") or (
                s.get("groq_model") if s.get("llm_provider") == "groq" else s.get("llm_provider")
            )
            if s.get("llm_model"):
                llm = f"{s.get('llm_provider')}: {llm}"
            hit = o.get("evidence_hit", o.get("context_hit"))  # older runs used "context_hit"
            lines.append(
                f"| `{name[:-5]}` | {o.get('n', '?')} | {s['embedding_model'].split('/')[-1]} | {llm} | "
                f"{_fmt(o.get('answer_coverage'))} | "
                f"{_fmt(hit)} | {_fmt(o.get('verified'))} | {o.get('llm_calls', 0):.1f} | "
                f"{o.get('latency_p50_s', 0):.1f}s / {o.get('latency_p95_s', 0):.1f}s |"
            )
        lines.append("")
    sweeps = [(n, r) for n, r in runs if r["meta"]["mode"] == "sweep"]
    priors = {r["meta"]["dataset_sha256"]: r for _, r in runs if r["meta"]["mode"] == "prior"}
    for name, r in sweeps:
        lines += _sweep_table(name, r, priors.get(r["meta"]["dataset_sha256"]))
    if not lines:
        lines = ["_No evaluation runs committed yet._", ""]
    lines.append("Each row links to a file in `evals/results/` with the git SHA, dataset hash and full settings.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        sys.exit(f"README.md lacks the {START} … {END} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = f"{head}{START}\n{build()}\n{END}{tail}"
    if args.check:
        if new != text:
            sys.exit("README results table is stale - run `python -m evals.report`")
        print("README results table is up to date")
        return
    README.write_text(new, encoding="utf-8")
    print("README results table regenerated")


if __name__ == "__main__":
    main()
