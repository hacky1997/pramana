"""The configuration decision rule (evals/decide.py), on synthetic result files."""

from __future__ import annotations

import json

from evals.decide import decide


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
