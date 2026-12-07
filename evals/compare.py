"""
Paired comparison of two result files on the same items: the difference in a metric with a 95%
bootstrap interval, so a change is adopted only when it beats the noise. With one file: that run's
own interval.

    uv run python -m evals.compare evals/results/A.json evals/results/B.json \\
        --metric char_recall@8 --metric doc_hit@1

The metric is macro-averaged over groups (each source weighted equally, as the reports do).
Resampling is paired (the same questions for both runs) and stratified by group (each group keeps
its size), with a fixed seed: the interval is reproducible.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95


def _rows(path: str | Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in json.loads(Path(path).read_text(encoding="utf-8"))["items"]}


def paired(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], metric: str) -> dict[str, float]:
    """``b - a`` on ``metric``, macro over groups, with a stratified paired bootstrap interval."""
    if set(a) != set(b):
        raise ValueError(f"the runs cover different items ({len(set(a) ^ set(b))} not in both)")
    groups: dict[str, list[str]] = defaultdict(list)
    for item_id in sorted(a):
        groups[str(a[item_id].get("group") or "all")].append(item_id)
    va = {g: np.array([float(a[i][metric]) for i in ids]) for g, ids in groups.items()}
    vb = {g: np.array([float(b[i][metric]) for i in ids]) for g, ids in groups.items()}

    def macro(x: dict[str, np.ndarray]) -> float:
        return float(np.mean([v.mean() for v in x.values()]))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = np.zeros(BOOTSTRAP_RESAMPLES)
    for g in groups:
        n = len(groups[g])
        idx = rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))
        diffs += (vb[g][idx] - va[g][idx]).mean(axis=1)
    diffs /= len(groups)
    tail = (1 - CONFIDENCE) / 2
    return {
        "a": macro(va), "b": macro(vb), "delta": macro(vb) - macro(va),
        "low": float(np.quantile(diffs, tail)), "high": float(np.quantile(diffs, 1 - tail)),
        "n": float(sum(len(v) for v in groups.values())),
    }  # fmt: skip


def single(a: dict[str, dict[str, Any]], metric: str) -> dict[str, float]:
    """One run's ``metric`` (macro over groups) with a stratified bootstrap interval."""
    zero = {i: {**r, metric: 0.0} for i, r in a.items()}
    r = paired(zero, a, metric)
    return {"value": r["b"], "low": r["low"], "high": r["high"], "n": r["n"]}


def verdict(r: dict[str, float]) -> str:
    if r["low"] > 0:
        return "better"
    if r["high"] < 0:
        return "worse"
    return "no clear difference"


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="reference run")
    ap.add_argument("b", nargs="*", help="run(s) compared with the reference; none: the reference's own interval")
    ap.add_argument("--metric", action="append", required=True)
    args = ap.parse_args(argv)
    ref = _rows(args.a)
    if not args.b:
        for m in args.metric:
            r = single(ref, m)
            print(f"{Path(args.a).name}  {m}: {r['value']:.3f} [{r['low']:.3f}, {r['high']:.3f}]  n={r['n']:.0f}")
    for path in args.b:
        other = _rows(path)
        for m in args.metric:
            r = paired(ref, other, m)
            print(f"{Path(path).name}  {m}: {r['a']:.3f} -> {r['b']:.3f}  delta {r['delta']:+.3f} "
                  f"[{r['low']:+.3f}, {r['high']:+.3f}]  {verdict(r)}")  # fmt: skip


if __name__ == "__main__":
    main()
