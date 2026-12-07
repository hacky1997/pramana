"""
Applies the configuration decision rule (docs/engagement/06-configuration.md) to the retrieval
sweep on the dev splits: every tested value against the reference, on the primary and guard
metrics, with paired bootstrap intervals.

    uv run python -m evals.decide            # reads evals/results/dev/cfg-{lbrag,iltur}-*.json

A value is adopted only if a primary metric is better (interval above zero) and no primary or
guard metric on either dataset is worse (interval below zero).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from evals.compare import _rows, paired, verdict

PRIMARY = {"lbrag": ["char_recall@8"], "iltur": ["recall@10"]}
GUARD = {"lbrag": ["doc_hit@1", "char_recall@64"], "iltur": []}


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
    ap.add_argument("--results", default="evals/results/dev")
    ap.add_argument("--reference", default="base")
    args = ap.parse_args(argv)
    for row in decide(Path(args.results), args.reference):
        print(f"\n{row.pop('value')}: {row.pop('decision')}")
        for k, v in row.items():
            print(f"    {k:22s} {v}")


if __name__ == "__main__":
    main()
