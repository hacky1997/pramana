"""Paired bootstrap comparison and the configuration decision rule (evals/compare.py)."""

from __future__ import annotations

import json

import pytest

from evals.compare import decide, paired, verdict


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


def _write(d, ds, name, lb_recall8, lb_doc1=1.0, il_recall10=0.5, n=40):
    if ds == "lbrag":
        items = [{"id": str(i), "group": f"g{i % 2}", "char_recall@8": lb_recall8 + (i % 3) * 0.01,
                  "doc_hit@1": lb_doc1, "char_recall@64": 0.9} for i in range(n)]  # fmt: skip
    else:
        items = [{"id": str(i), "group": "iltur", "recall@10": il_recall10 + (i % 3) * 0.01} for i in range(n)]
    (d / f"cfg-{ds}-{name}.json").write_text(json.dumps({"meta": {}, "items": items}))


def test_rule_adopts_only_a_clear_gain_without_a_clear_loss(tmp_path):
    for name, lb, doc1, il in [("base", 0.4, 1.0, 0.5), ("gain", 0.5, 1.0, 0.5), ("tradeoff", 0.5, 0.8, 0.5),
                               ("same", 0.4, 1.0, 0.5), ("loss", 0.4, 1.0, 0.4)]:  # fmt: skip
        _write(tmp_path, "lbrag", name, lb, doc1)
        _write(tmp_path, "iltur", name, 0, il_recall10=il)
    got = {r["value"]: r["decision"] for r in decide(tmp_path)}
    assert got == {"gain": "adopt", "tradeoff": "worse", "same": "keep (no clear difference)", "loss": "worse"}


def test_a_value_measured_on_one_dataset_only_is_never_adopted(tmp_path):
    _write(tmp_path, "lbrag", "base", 0.4)
    _write(tmp_path, "iltur", "base", 0)
    _write(tmp_path, "lbrag", "half", 0.6)
    assert decide(tmp_path)[0]["decision"] != "adopt"
