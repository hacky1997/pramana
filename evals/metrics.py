"""
Pure metric functions. No I/O, no models - unit-tested in tests/unit/test_evals.py.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from evals.schema import EvalItem, GoldPassage

KS = (1, 3, 5, 10)


def norm(text: str) -> str:
    """Lower-case, drop markdown emphasis, collapse whitespace."""
    text = re.sub(r"[*_`]+", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(frozen=True)
class Ranked:
    """One retrieved chunk as the metrics see it."""

    source: str
    text: str


def chunk_matches(chunk: Ranked, passage: GoldPassage) -> bool:
    if chunk.source != passage.source:
        return False
    if passage.match == "document":
        return True
    body = norm(chunk.text)
    return any(norm(q) in body for q in passage.quotes)


def retrieval_scores(item: EvalItem, ranked: Sequence[Ranked]) -> dict[str, float]:
    """hit@k, recall@k and reciprocal rank for one item.

    hit@k     - the item is satisfied within the top k ("any": one passage found;
                "all": every passage found).
    recall@k  - fraction of gold passages found within the top k.
    rr        - 1 / rank at which the item first becomes satisfied (0 if never).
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


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1])


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0
