"""
Interactive tool for writing HUMAN ground truth (the only kind that can cover
reasoning, comparison and multi-hop questions).

    uv run python -m evals.annotate --annotator SN

For each question you type, it shows candidate chunks (hybrid retrieval, so you
see what the system sees - but YOU decide relevance). You then paste a short
verbatim quote from each relevant chunk, and list the key points a correct
answer must contain. Rows are appended to evals/datasets/human.jsonl.

Tip: also add chunks the retriever did NOT show if you know they're relevant
(type `s` to search with a different query).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from evals.metrics import norm
from evals.schema import EvalItem, GoldPassage, Kind, load_dataset, write_dataset

KINDS: tuple[Kind, ...] = ("lookup", "factual", "multi_hop", "comparison", "off_topic")


def validate_quote(quote: str, chunk_text: str) -> str | None:
    """Return an error message, or None if the quote can be used."""
    if len(quote.strip()) < 12:
        return "quote must be at least 12 characters"
    if norm(quote) not in norm(chunk_text):
        return "quote does not appear verbatim in that chunk"
    return None


def build_item(
    *,
    query: str,
    kind: Kind,
    passages: Sequence[GoldPassage],
    passage_match: str,
    points: Sequence[str],
    annotator: str,
    ts: int,
) -> EvalItem:
    return EvalItem(
        id=f"human:{annotator}:{ts}",
        query=query,
        kind=kind,
        gold_passages=list(passages),
        passage_match="all" if passage_match == "all" else "any",
        gold_answer_points=[p.strip() for p in points if p.strip()],
        source=passages[0].source if passages else "human-authored",
        source_id=f"annotate:{annotator}:{ts}",
        annotation_provenance=f"human:{annotator}",
    )


def _ask(prompt: str, default: str = "") -> str:
    v = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
    return v or default


def main() -> None:  # pragma: no cover - interactive
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotator", required=True, help="your initials, recorded as provenance")
    ap.add_argument("--out", default="evals/datasets/human.jsonl")
    args = ap.parse_args()

    from legal_rag.retrieval.search import hybrid_retrieve
    from legal_rag.retrieval.store import open_index
    from legal_rag.settings import get_settings

    settings = get_settings()
    embedder, collection = open_index(settings)
    out = Path(args.out)
    existing = load_dataset(out) if out.exists() else []
    print(f"{len(existing)} existing human items in {out}. Empty question to quit.\n")

    while True:
        query = _ask("\nQuestion")
        if not query:
            break
        kind = _ask(f"Kind {KINDS}", "factual")
        if kind not in KINDS:
            print("unknown kind")
            continue

        passages: list[GoldPassage] = []
        if kind != "off_topic":
            search_q = query
            while True:
                k = settings.max_evidence_chunks
                chunks = hybrid_retrieve(
                    search_q, collection, embedder, top_k=k, alpha=settings.hybrid_alpha,
                    exact_boost=settings.exact_ref_boost, candidates=settings.candidate_pool(k),
                )  # fmt: skip
                for i, c in enumerate(chunks, 1):
                    preview = " ".join(c.text.split())[:350]
                    print(f"\n[{i}] {c.metadata.get('source')} #{c.metadata.get('chunk_index')}\n    {preview}…")
                pick = _ask("\nRelevant chunk numbers (comma), `s` to search again, Enter when done")
                if pick == "s":
                    search_q = _ask("Search query")
                    continue
                if not pick:
                    break
                for n in [int(x) for x in pick.split(",") if x.strip().isdigit()]:
                    chunk = chunks[n - 1]
                    while True:
                        quote = _ask(f"  Verbatim quote from [{n}] (≥12 chars)")
                        err = validate_quote(quote, chunk.text)
                        if not err:
                            break
                        print(f"  ✗ {err}")
                    passages.append(GoldPassage(source=str(chunk.metadata.get("source")), quotes=[quote]))
            if not passages:
                print("no gold passages - item skipped")
                continue

        match = _ask("Need ALL passages (multi-hop) or ANY one? all/any", "all" if len(passages) > 1 else "any")
        points = _ask("Key answer points (separate with |)").split("|") if kind != "off_topic" else []
        item = build_item(query=query, kind=kind, passages=passages, passage_match=match, points=points,  # type: ignore[arg-type]
                          annotator=args.annotator, ts=int(time.time()))  # fmt: skip
        existing.append(item)
        write_dataset(out, existing)
        print(f"✔ saved ({len(existing)} items)")


if __name__ == "__main__":
    main()
