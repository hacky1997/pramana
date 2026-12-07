"""Paired bootstrap comparison (evals/compare.py)."""

from __future__ import annotations

import pytest

from evals.compare import paired, verdict


def _run(values: dict[str, tuple[str, float]]) -> dict[str, dict]:
    return {i: {"id": i, "group": g, "m": v} for i, (g, v) in values.items()}


def test_macro_over_groups_weights_each_group_equally():
    a = _run({"1": ("x", 0.0), "2": ("x", 0.0), "3": ("x", 0.0), "4": ("y", 0.0)})
    b = _run({"1": ("x", 1.0), "2": ("x", 1.0), "3": ("x", 1.0), "4": ("y", 0.0)})
    r = paired(a, b, "m")
    assert r["delta"] == pytest.approx(0.5)  # not 0.75: group y counts as much as group x


def test_identical_runs_differ_by_exactly_zero_and_a_constant_gain_is_certain():
    a = _run({str(i): ("g", i / 10) for i in range(10)})
    r = paired(a, a, "m")
    assert (r["delta"], r["low"], r["high"]) == (0.0, 0.0, 0.0) and verdict(r) == "no clear difference"
    b = _run({str(i): ("g", i / 10 + 0.1) for i in range(10)})
    r = paired(a, b, "m")
    assert r["low"] == pytest.approx(0.1) and r["high"] == pytest.approx(0.1) and verdict(r) == "better"


def test_noise_is_not_called_a_difference():
    a = _run({str(i): ("g", float(i % 2)) for i in range(20)})
    b = _run({str(i): ("g", float((i + 1) % 2)) for i in range(20)})  # same mean, every item flipped
    assert verdict(paired(a, b, "m")) == "no clear difference"


def test_runs_over_different_items_are_refused():
    with pytest.raises(ValueError, match="different items"):
        paired(_run({"1": ("g", 0.0)}), _run({"2": ("g", 0.0)}), "m")


def test_one_runs_interval_brackets_its_value():
    from evals.compare import single

    a = _run({str(i): ("g", float(i % 2)) for i in range(40)})
    r = single(a, "m")
    assert r["value"] == pytest.approx(0.5) and r["low"] < 0.5 < r["high"]
