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


def _llm(s: dict[str, Any]) -> str:
    if s.get("llm_model"):
        return f"{s.get('llm_provider')}: {s['llm_model']}"
    return str(s.get("groq_model") if s.get("llm_provider") == "groq" else s.get("llm_provider"))


def _statute_table(runs: list[tuple[str, dict[str, Any]]], prior: dict[str, Any] | None) -> list[str]:
    m = runs[0][1]["meta"]
    lines = [
        f"**Statute identification: `{Path(m['dataset']).name}`** (IL-TUR LSI; the system reads the case "
        "facts and names the IPC sections; gold = sections the court cited. Scored on the sections the "
        "answer cites as [n]; IL-TUR's own split and metric setup differ, so not comparable with the paper)",
        "",
        "| run | items | LLM | micro-F1 | macro-F1 | precision | recall | micro-F1 (named in text) "
        "| answered | LLM calls / tokens (mean) | p50 / p95 latency |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in runs:
        o, c = r["summary"]["overall"], r["summary"]["classification"]
        lines.append(
            f"| `{name[:-5]}` | {o['n']} | {_llm(r['meta']['settings'])} | {c['cited']['micro_f1']:.2f} | "
            f"{c['cited']['macro_f1']:.2f} | {_fmt(c['cited']['micro_precision'])} | "
            f"{_fmt(c['cited']['micro_recall'])} | {c['mentioned']['micro_f1']:.2f} | {_fmt(o.get('answered'))} | "
            f"{o.get('llm_calls', 0):.1f} / {o.get('tokens', 0) / 1000:.0f}k | "
            f"{o.get('latency_p50_s', 0):.1f}s / {o.get('latency_p95_s', 0):.1f}s |"
        )
    if prior and "classification" in prior["summary"]:
        c = prior["summary"]["classification"]
        lines.append(
            f"| *the {c['n_predicted']} most-cited sections for every case (N chosen on train), no LLM* | "
            f"{prior['meta']['n_items']} | – | {c['micro_f1']:.2f} | {c['macro_f1']:.2f} | "
            f"{_fmt(c['micro_precision'])} | {_fmt(c['micro_recall'])} | | | | |"
        )
    return [*lines, ""]


def _is_external(r: dict[str, Any]) -> bool:
    return "/external/" in str(r["meta"].get("dataset", ""))


def _span_table(runs: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "**Real knowledge base: LegalBench-RAG retrieval** (814 documents: contracts, merger agreements, NDAs, "
        "privacy policies + IPC sections; human-annotated answer spans; stratified sample, every source weighted "
        "equally. *doc hit* = a top-k chunk is from the document the question names; *recall/precision* = share of "
        "gold characters retrieved / share of retrieved characters that are gold)",
        "",
        "| run | retriever | chunks | doc hit@1 | doc hit@8 | recall@8 | recall@64 | precision@8 "
        "| recall@8 by source (NDA / contract / merger / privacy) | p50 search |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in runs:
        s, m, g = r["meta"]["settings"], r["summary"]["macro_over_groups"], r["summary"]["by_group"]
        per = " / ".join(_fmt(g.get(f"legalbench/{k}", {}).get("char_recall@8"))
                         for k in ("contractnli", "cuad", "maud", "privacy_qa"))  # fmt: skip
        lines.append(
            f"| `{name[:-5]}` | {s['retriever']} | {s['indexed_chunks']} | {_fmt(m['doc_hit@1'])} | "
            f"{_fmt(m['doc_hit@8'])} | {_fmt(m['char_recall@8'])} | {_fmt(m['char_recall@64'])} | "
            f"{m['char_precision@8'] * 100:.1f}% | {per} | {r['summary']['overall'].get('latency_p50_s', 0):.2f}s |"
        )
    return [*lines, ""]


def _iltur_retrieval_table(runs: list[tuple[str, dict[str, Any]]], prior: dict[str, Any] | None) -> list[str]:
    lines = [
        "**Real knowledge base: statute retrieval** (IL-TUR: case facts → the IPC sections the court cited, "
        "retrieved from the whole 814-document knowledge base)",
        "",
        "| run | retriever | hit@10 | recall@5 | recall@10 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in runs:
        o = r["summary"]["overall"]
        lines.append(
            f"| `{name[:-5]}` | {r['meta']['settings']['retriever']} | {_fmt(o['hit@10'])} | {_fmt(o['recall@5'])} | "
            f"{_fmt(o['recall@10'])} | {o['rr']:.2f} |"
        )
    if prior:
        o = prior["summary"]["overall"]
        lines.append(
            f"| *most-cited sections, no retrieval* | – | {_fmt(o['hit@10'])} | {_fmt(o['recall@5'])} | "
            f"{_fmt(o['recall@10'])} | {o['rr']:.2f} |"
        )
    return [*lines, ""]


def _grounding_table(runs: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "**Real knowledge base: end to end** (LegalBench-RAG and ContractNLI questions through the whole system; "
        "grounding is measured against the human gold spans, no LLM judge. *evidence* = the passages the answer was "
        "written from; *cites wrong doc* = an answer citing a passage from another document than the one asked about; "
        "*answer correct* = the leading Yes/No matches ContractNLI's human label; *claim support* = share of answer "
        "sentences the verifier accepts, an LLM check that misses about one unsupported claim in five)",
        "",
        "| run | items | LLM | answer correct | claim support | evidence doc hit | evidence recall | cites wrong doc "
        "| answered | budget stops | prompt tokens (mean) | LLM calls (mean) | p50 / p95 latency |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in runs:
        o = r["summary"]["overall"]
        lines.append(
            f"| `{name[:-5]}` | {o['n']} | {_llm(r['meta']['settings'])} | {_fmt(o.get('answer_correct'))} | "
            f"{_fmt(o.get('claim_support'))} | {_fmt(o.get('evidence_doc_hit'))} | "
            f"{_fmt(o.get('evidence_char_recall'))} | {_fmt(o.get('cited_wrong_document'))} | "
            f"{_fmt(o.get('answered'))} | {_fmt(o.get('budget_stop'))} | {o.get('prompt_tokens', 0) / 1000:.1f}k | "
            f"{o.get('llm_calls', 0):.1f} | {o.get('latency_p50_s', 0):.1f}s / {o.get('latency_p95_s', 0):.1f}s |"
        )
    return [*lines, ""]


def build() -> str:
    lines: list[str] = []
    runs = _runs()
    retr = [(n, r) for n, r in runs if r["meta"]["mode"] == "retrieval" and not _is_external(r)]
    span = [(n, r) for n, r in runs if r["meta"]["mode"] == "retrieval" and "macro_over_groups" in r["summary"]
            and "char_recall@8" in r["summary"]["macro_over_groups"]]  # fmt: skip
    iltur_retr = [(n, r) for n, r in runs if r["meta"]["mode"] == "retrieval" and _is_external(r)
                  and (n, r) not in span]  # fmt: skip
    grounded = [(n, r) for n, r in runs if r["meta"]["mode"] == "full"
                and "evidence_char_recall" in r["summary"]["overall"]]  # fmt: skip
    full = [(n, r) for n, r in runs if r["meta"]["mode"] == "full" and "classification" not in r["summary"]
            and (n, r) not in grounded]  # fmt: skip
    statute = [(n, r) for n, r in runs if r["meta"]["mode"] == "full" and "classification" in r["summary"]]
    priors = {r["meta"]["dataset_sha256"]: r for _, r in runs if r["meta"]["mode"] == "prior"}

    if span:
        lines += _span_table(span)
    if iltur_retr:
        sha = iltur_retr[0][1]["meta"]["dataset_sha256"]
        lines += _iltur_retrieval_table(iltur_retr, priors.get(sha))
    if grounded:
        lines += _grounding_table(grounded)
    if retr:
        lines += [
            "**Synthetic demo corpus: retrieval** (the prototype's 19 files; no LLM; `derived.jsonl`; factual = "
            "case→provisions items, the discriminating subset)",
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
            llm = _llm(s)
            hit = o.get("evidence_hit", o.get("context_hit"))  # older runs used "context_hit"
            lines.append(
                f"| `{name[:-5]}` | {o.get('n', '?')} | {s['embedding_model'].split('/')[-1]} | {llm} | "
                f"{_fmt(o.get('answer_coverage'))} | "
                f"{_fmt(hit)} | {_fmt(o.get('verified'))} | {o.get('llm_calls', 0):.1f} | "
                f"{o.get('latency_p50_s', 0):.1f}s / {o.get('latency_p95_s', 0):.1f}s |"
            )
        lines.append("")
    by_dataset: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for n, r in statute:
        by_dataset.setdefault(r["meta"]["dataset_sha256"], []).append((n, r))
    for sha, group in by_dataset.items():
        lines += _statute_table(group, priors.get(sha))
    sweeps = [(n, r) for n, r in runs if r["meta"]["mode"] == "sweep"]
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
            sys.exit("README results table is stale, run `python -m evals.report`")
        print("README results table is up to date")
        return
    README.write_text(new, encoding="utf-8")
    print("README results table regenerated")


if __name__ == "__main__":
    main()
