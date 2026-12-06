"""
Quality gate: compare an eval run with the committed baseline; exit 1 on regression.

    uv run python -m evals.gate evals/results/<run>.json                  # check
    uv run python -m evals.gate evals/results/<run>.json --promote        # make it the baseline

Baselines live at evals/results/baseline-<mode>-<retriever>.json. A run is only
comparable with a baseline built from the same dataset file (sha256 must match).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

# metric -> (higher_is_better, allowed absolute regression).
# With ~44 items one flipped item moves a rate by ~0.023; 0.05 tolerates ~2 flips, which covers
# float differences between machines (CI CPU vs. local MPS) but not a real regression.
TOLERANCES: dict[str, tuple[bool, float]] = {
    "hit@1": (True, 0.05),
    "hit@5": (True, 0.05),
    "recall@5": (True, 0.05),
    "rr": (True, 0.05),
    "answer_coverage": (True, 0.05),
    "evidence_hit": (True, 0.05),
    "verified": (True, 0.05),
    "refusal_correct": (True, 0.0),
    "wrongly_refused": (False, 0.02),
}
# Span-labelled datasets (LegalBench-RAG): compared on the per-source macro average. With ~194
# items per source one flipped item moves a source by ~0.005 and the macro by ~0.0013; 0.02
# allows machine-to-machine float noise, not a real regression.
MACRO_TOLERANCES: dict[str, tuple[bool, float]] = {
    "doc_hit@1": (True, 0.02),
    "doc_hit@8": (True, 0.02),
    "char_recall@8": (True, 0.02),
    "char_recall@64": (True, 0.02),
}


def baseline_path(result: dict[str, Any]) -> Path:
    m = result["meta"]
    subset = f"-{Path(m['subset']).stem}" if m.get("subset") else ""
    return Path("evals/results") / f"baseline-{m['mode']}-{m['settings']['retriever']}{subset}.json"


def compare(run: dict[str, Any], base: dict[str, Any], tolerance: float | None = None) -> list[str]:
    """Return human-readable failures (empty list = pass). ``tolerance`` replaces every
    metric's allowance (index promotion: both runs on one machine, so no CI noise to allow for)."""
    rm, bm = run["meta"], base["meta"]
    if not rm.get("valid", True):
        return [f"invalid run: {rm.get('invalid_reason', 'provider errors')}"]
    for key in ("mode", "dataset_sha256", "subset_sha256"):
        if rm.get(key) != bm.get(key):
            return [f"not comparable: {key} differs (run={rm.get(key)!r}, baseline={bm.get(key)!r})"]
    if rm["settings"]["retriever"] != bm["settings"]["retriever"]:
        return ["not comparable: retriever differs"]

    failures = []
    checks = [(run["summary"]["overall"], base["summary"]["overall"], TOLERANCES, "")]
    if "macro_over_groups" in run["summary"] and "macro_over_groups" in base["summary"]:
        checks.append((run["summary"]["macro_over_groups"], base["summary"]["macro_over_groups"], MACRO_TOLERANCES,
                       " (macro over sources)"))  # fmt: skip
    for r_sum, b_sum, table, where in checks:
        for metric, (higher_better, tol) in table.items():
            tol = tol if tolerance is None else tolerance
            if metric not in r_sum or metric not in b_sum:
                continue
            delta = r_sum[metric] - b_sum[metric]
            regressed = delta < -tol if higher_better else delta > tol
            if regressed:
                failures.append(f"{metric}{where}: {b_sum[metric]:.4f} -> {r_sum[metric]:.4f} (tolerance {tol})")
    return failures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--tolerance", type=float, default=None, help="one allowance for all metrics")
    args = ap.parse_args()

    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    base_path = Path(args.baseline) if args.baseline else baseline_path(run)

    if args.promote:
        if not run["meta"].get("valid", True):
            sys.exit(f"refusing to promote an invalid run: {run['meta'].get('invalid_reason')}")
        if run["meta"].get("git_dirty"):
            sys.exit("refusing to promote a run made from a dirty working tree - commit first")
        shutil.copyfile(args.run, base_path)
        print(f"promoted {args.run} -> {base_path}")
        return

    if not base_path.exists():
        sys.exit(f"no baseline at {base_path}; create one with --promote")
    failures = compare(run, json.loads(base_path.read_text(encoding="utf-8")), args.tolerance)
    if failures:
        print("QUALITY GATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print(f"quality gate passed against {base_path}")


if __name__ == "__main__":
    main()
