"""
Paired comparison of two result files on the same items: the difference in a metric with a 95%
bootstrap interval, so a change is adopted only when it beats the noise. With one file: that run's
own interval.

    uv run python -m evals.compare evals/results/A.json evals/results/B.json \\
        --metric char_recall@8 --metric doc_hit@1
    uv run python -m evals.compare --decide evals/results/dev   # the configuration decision rule

The decision rule (docs/engagement/06-configuration.md) compares every value of the retrieval
sweep (cfg-{lbrag,iltur}-<value>.json) with the reference on the primary and guard metrics: a
value is adopted only if a primary metric is better (interval above zero) and no primary or guard
metric on either dataset is worse (interval below zero).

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
# The decision rule's metrics per dev dataset.
PRIMARY = {"lbrag": ["char_recall@8"], "iltur": ["recall@10"]}
GUARD = {"lbrag": ["doc_hit@1", "char_recall@64"], "iltur": []}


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


def decide(results: Path, reference: str = "base") -> list[dict[str, object]]:
    names = sorted({p.name[len("cfg-lbrag-") : -len(".json")] for p in results.glob("cfg-lbrag-*.json")})
    ref = {ds: _rows(results / f"cfg-{ds}-{reference}.json") for ds in PRIMARY}
    out: list[dict[str, object]] = []
    for name in names:
        if name.startswith(reference):
            continue
        row: dict[str, object] = {"value": name}
        better, worse = False, False
        for ds in PRIMARY:
            path = results / f"cfg-{ds}-{name}.json"
            if not path.is_file():
                row["missing"] = ds
                continue
            other = _rows(path)
            for m in PRIMARY[ds] + GUARD[ds]:
                r = paired(ref[ds], other, m)
                v = verdict(r)
                row[f"{ds} {m}"] = f"{r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}] {v}"
                better |= v == "better" and m in PRIMARY[ds]
                worse |= v == "worse"
        row["decision"] = "adopt" if better and not worse and "missing" not in row else (
            "worse" if worse else "keep (no clear difference)")  # fmt: skip
        out.append(row)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", nargs="?", help="reference run")
    ap.add_argument("b", nargs="*", help="run(s) compared with the reference; none: the reference's own interval")
    ap.add_argument("--metric", action="append")
    ap.add_argument("--decide", metavar="DIR", help="apply the decision rule to the sweep results in DIR")
    ap.add_argument("--reference", default="base", help="with --decide: the reference value")
    args = ap.parse_args(argv)
    if args.decide:
        for row in decide(Path(args.decide), args.reference):
            print(f"\n{row.pop('value')}: {row.pop('decision')}")
            for k, v in row.items():
                print(f"    {k:22s} {v}")
        return
    if not args.a or not args.metric:
        ap.error("a reference run and --metric are required (or --decide DIR)")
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
