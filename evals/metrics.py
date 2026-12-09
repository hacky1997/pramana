"""
Pure metric functions. No I/O, no models, unit-tested in tests/unit/test_evals.py.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from evals.schema import EvalItem, GoldPassage

KS = (1, 3, 5, 10)
# LegalBench-RAG reports at these depths.
SPAN_KS = (1, 2, 4, 8, 16, 32, 64)
# ACORD's official metrics: NDCG@5/@10 and the share of the top 5 rated at least 3, 4 or 5 stars.
GRADED_KS = (5, 10)
STAR_LEVELS = (3, 4, 5)
GRADED_DEPTH = 200  # chunks retrieved for a graded item (>= 100 documents: the paper's depth)


def norm(text: str) -> str:
    """Lower-case, drop markdown emphasis, collapse whitespace."""
    text = re.sub(r"[*_`]+", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(frozen=True)
class Ranked:
    """One retrieved chunk as the metrics see it."""

    source: str
    text: str
    start: int = -1  # character span in the source (-1: unknown)
    end: int = -1


def chunk_matches(chunk: Ranked, passage: GoldPassage) -> bool:
    if chunk.source != passage.source:
        return False
    if passage.match == "document":
        return True
    if passage.match == "span":
        return chunk.start >= 0 and any(min(chunk.end, e) > max(chunk.start, s) for s, e in passage.spans)
    body = norm(chunk.text)
    return any(norm(q) in body for q in passage.quotes)


def retrieval_scores(item: EvalItem, ranked: Sequence[Ranked]) -> dict[str, float]:
    """hit@k, recall@k and reciprocal rank for one item.

    hit@k: the item is satisfied within the top k ("any": one passage found;
                "all": every passage found).
    recall@k: fraction of gold passages found within the top k.
    rr: 1 / rank at which the item first becomes satisfied (0 if never).
    """
    passages = item.gold_passages
    first_found: list[int | None] = []
    for p in passages:
        rank = next((i for i, c in enumerate(ranked, start=1) if chunk_matches(c, p)), None)
        first_found.append(rank)

    found_ranks = [r for r in first_found if r is not None]
    if item.passage_match == "any":
        satisfied_at = min(found_ranks) if found_ranks else None
        denom = 1
    else:
        satisfied_at = max(found_ranks) if len(found_ranks) == len(passages) else None
        denom = len(passages)

    out: dict[str, float] = {"rr": 1.0 / satisfied_at if satisfied_at else 0.0}
    for k in KS:
        out[f"hit@{k}"] = 1.0 if satisfied_at is not None and satisfied_at <= k else 0.0
        within = sum(1 for r in found_ranks if r <= k)
        out[f"recall@{k}"] = min(within, denom) / denom
    if all(p.match == "document" for p in passages):
        # recall_eq, as recall, but a gold passage also counts as found when a document stating the
        # same provision is retrieved (its ``equivalent``). Every document-matched item gets it (equal to
        # recall when it has no equivalents), so a run's average covers all of its items.
        eq = [next((i for i, c in enumerate(ranked, start=1) if c.source in {p.source, *p.equivalent}), None)
              for p in passages]  # fmt: skip
        for k in KS:
            out[f"recall_eq@{k}"] = min(sum(1 for r in eq if r is not None and r <= k), denom) / denom
    return out


def _union(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _overlap(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> int:
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def span_scores(item: EvalItem, ranked: Sequence[Ranked], ks: Sequence[int] = SPAN_KS) -> dict[str, float]:
    """Character-level precision and recall at k against gold spans (LegalBench-RAG's task).

    recall@k: share of gold characters covered by the top-k chunks;
    precision@k: share of the top-k chunks' characters that are gold;
    doc_hit@k: a top-k chunk comes from a gold document (did retrieval find the right
                  contract at all? the first thing to fail when hundreds look alike).

    DECISION: overlap is computed on the *union* of retrieved spans per document. LegalBench-RAG
    sums overlap over every (retrieved, gold) pair; with overlapping chunks (ours overlap by
    CHUNK_OVERLAP words) that counts the same gold characters twice and can push recall above 1.
    A chunk with no offsets counts toward precision's denominator and covers nothing.
    """
    gold: dict[str, list[tuple[int, int]]] = {}
    for p in item.gold_passages:
        if p.match == "span":
            gold.setdefault(p.source, []).extend(p.spans)
    gold = {src: _union(sp) for src, sp in gold.items()}
    gold_chars = sum(e - s for sp in gold.values() for s, e in sp)
    out: dict[str, float] = {}
    for k in ks:
        top = ranked[:k]
        by_src: dict[str, list[tuple[int, int]]] = {}
        unplaced = 0
        for c in top:
            if c.start >= 0:
                by_src.setdefault(c.source, []).append((c.start, c.end))
            else:
                unplaced += len(c.text)
        covered = 0
        retrieved_chars = unplaced
        for src, sp in by_src.items():
            u = _union(sp)
            retrieved_chars += sum(e - s for s, e in u)
            covered += _overlap(u, gold.get(src, []))
        out[f"char_recall@{k}"] = covered / gold_chars if gold_chars else 0.0
        out[f"char_precision@{k}"] = covered / retrieved_chars if retrieved_chars else 0.0
        out[f"doc_hit@{k}"] = 1.0 if any(c.source in gold for c in top) else 0.0
    return out


def _point_in(point: str, answer_norm: str) -> bool:
    p = norm(point)
    if re.fullmatch(r"[\da-z()]+", p) and re.match(r"\d", p):
        # Provision numbers: "21" must not match "2021" or "121"; "13(1)(ia)" stays literal.
        return re.search(rf"(?<![\da-z]){re.escape(p)}(?![\da-z])", answer_norm) is not None
    return p in answer_norm


def answer_point_coverage(points: Sequence[str], answer: str) -> float | None:
    """Fraction of gold answer points present in the answer; None if the item has none."""
    if not points:
        return None
    a = norm(answer)
    return sum(1 for p in points if _point_in(p, a)) / len(points)


_STANCE_RE = re.compile(r"^(yes|no)\b")
# The agent's fixed no-answer replies (agent/answer.py NOT_FOUND and UNVERIFIED_MSG).
_NO_ANSWER_RE = re.compile(r"^(not found in the provided|i couldn't produce an answer)")


def answer_stance(answer: str) -> str:
    """What a yes/no answer says, read from its first word: "yes", "no", "no_answer" (the agent's
    not-found or could-not-verify reply) or "unclear" (no leading Yes/No; scored as wrong, never guessed)."""
    a = norm(answer)
    m = _STANCE_RE.match(a)
    if m:
        return m.group(1)
    return "no_answer" if _NO_ANSWER_RE.match(a) else "unclear"


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=\S)")


def answer_claims(answer: str) -> list[str]:
    """The answer's sentences (and list items), each a claim for the claim-level check; none for the
    agent's no-answer replies."""
    if _NO_ANSWER_RE.match(norm(answer)):
        return []
    lines = (ln.strip().lstrip("*-• ").strip() for ln in answer.splitlines())
    return [c for ln in lines if ln for c in _SENTENCE_END_RE.split(ln) if re.search(r"[A-Za-z]", c)]


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1])


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


# ── Statute identification (set prediction) ───────────────────────────────
# "Section 302", "Sections 302, 34 and 149", "s. 120-B", "Ss. 147/148" -> {"Section 302", ...}
_SECTIONS_RE = re.compile(
    r"(?i:\bsections?|\bss?\.)\s*"
    r"((?:\d+(?:-?[A-Z]{1,2})?(?![A-Za-z\d])[\s,/&]*(?:and|or|r/w|read with)?\s*)+)"
)
_NUM_RE = re.compile(r"(\d+)(?:-?([A-Z]{1,2}))?(?![A-Za-z\d])")


def mentioned_sections(text: str) -> set[str]:
    """Section ids named in free text, normalised to "Section <n><suffix>"."""
    out: set[str] = set()
    for group in _SECTIONS_RE.findall(text):
        out.update(f"Section {n}{suffix}" for n, suffix in _NUM_RE.findall(group))
    return out


def set_prf(gold: set[str], pred: set[str]) -> dict[str, float]:
    """Precision, recall, F1 of one predicted label set (empty prediction: all 0)."""
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def multilabel_f1(gold: Sequence[set[str]], pred: Sequence[set[str]]) -> dict[str, float]:
    """Micro and macro F1 over a dataset. Macro averages over every label that occurs in gold or
    predictions (a label never seen in either has no defined F1 and is left out)."""
    labels = set().union(*gold, *pred) if gold else set()
    tp = sum(len(g & p) for g, p in zip(gold, pred, strict=True))
    fp = sum(len(p - g) for g, p in zip(gold, pred, strict=True))
    fn = sum(len(g - p) for g, p in zip(gold, pred, strict=True))
    per_label = []
    for lab in labels:
        ltp = sum(1 for g, p in zip(gold, pred, strict=True) if lab in g and lab in p)
        lfp = sum(1 for g, p in zip(gold, pred, strict=True) if lab not in g and lab in p)
        lfn = sum(1 for g, p in zip(gold, pred, strict=True) if lab in g and lab not in p)
        per_label.append(2 * ltp / (2 * ltp + lfp + lfn))
    return {
        "micro_precision": tp / (tp + fp) if tp + fp else 0.0,
        "micro_recall": tp / (tp + fn) if tp + fn else 0.0,
        "micro_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "macro_f1": mean(per_label),
        "n_labels": float(len(labels)),
    }


def graded_scores(item: EvalItem, ranked: Sequence[Ranked]) -> dict[str, float]:
    """ACORD's metrics over the ranked *documents* (a document's later chunks do not count again).

    Official (comparable with the paper): only judged documents are ranked, unjudged ones are
    skipped, "their score is unknown", and x-star precision@5 is normalised by min(5, the number of
    documents rated at least x stars). NDCG follows trec_eval: linear gain (grade 0-4), discount
    log2(rank + 1). ``ndcg_all@k`` is the strict variant: an unjudged document counts as irrelevant."""
    grades = {p.source: p.grade or 0 for p in item.gold_passages}
    judged = set(grades) | set(item.judged_irrelevant)
    docs: list[str] = []
    for c in ranked:
        if c.source not in docs:
            docs.append(c.source)
    ideal = sorted(grades.values(), reverse=True)

    def ndcg(ranking: list[str], k: int) -> float:
        dcg = sum(grades.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:k]))
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
        return dcg / idcg if idcg else 0.0

    on_judged = [d for d in docs if d in judged]
    out: dict[str, float] = {}
    for k in GRADED_KS:
        out[f"ndcg@{k}"] = ndcg(on_judged, k)
        out[f"ndcg_all@{k}"] = ndcg(docs, k)
    for stars in STAR_LEVELS:
        viable = sum(1 for g in grades.values() if g + 1 >= stars)
        hits = sum(1 for d in on_judged[:5] if grades.get(d, 0) + 1 >= stars)
        out[f"p{stars}star@5"] = hits / min(5, viable) if viable else 0.0
    return out
