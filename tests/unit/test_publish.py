"""Publishing eval runs to the experiment trackers (evals/publish.py): the checks before anything is sent.

Fixtures are synthetic rows written by the test; nothing here talks to Langfuse or LangSmith.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evals import publish
from evals.schema import EvalItem, GoldPassage

ITEM = EvalItem(
    id="q1", query="Which clause caps liability? (synthetic)", kind="span_retrieval",
    gold_passages=[GoldPassage(source="legalbench/cuad/a.txt", match="span", spans=[(10, 40)]),
                   GoldPassage(source="legal/b.txt", quotes=["SYNTHETIC QUOTE"])],
    source="synthetic", source_id="s1", annotation_provenance="human:test",
)  # fmt: skip


def _files(tmp_path: Path, **meta: object) -> Path:
    data = tmp_path / "bench.jsonl"
    data.write_text(ITEM.model_dump_json() + "\n", encoding="utf-8")
    row = {"id": "q1", "kind": "span_retrieval", "char_recall@8": 0.5, "doc_hit@1": 1, "latency_s": 0.1,
           "top_sources": ["legalbench/cuad/a.txt"]}  # fmt: skip
    m = {"dataset": str(data), "dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(), "mode": "retrieval",
         "git_sha": "abc1234", "valid": True, "settings": {"retriever": "scoped"}, **meta}  # fmt: skip
    run = tmp_path / "20261207-000000-abc1234-retrieval-scoped-T.json"
    run.write_text(json.dumps({"meta": m, "summary": {}, "items": [row]}), encoding="utf-8")
    return run


def test_a_run_is_loaded_with_the_benchmark_items_it_scored(tmp_path):
    meta, rows, items = publish.load_run(_files(tmp_path))
    assert [r["id"] for r in rows] == ["q1"] and items["q1"].query.startswith("Which clause")
    assert publish.dataset_name(meta) == "bench"
    assert publish.dataset_name({**meta, "subset": "evals/datasets/lbrag_sample_ids.txt"}) == "bench--lbrag_sample_ids"


def test_nothing_is_published_from_a_changed_benchmark_or_an_invalid_run(tmp_path):
    run = _files(tmp_path, dataset_sha256="0" * 64)
    with pytest.raises(publish.PublishError, match="differs from the file the run used"):
        publish.load_run(run)
    with pytest.raises(publish.PublishError, match="marked invalid"):
        publish.load_run(_files(tmp_path, valid=False, invalid_reason="provider errors"))
    with pytest.raises(publish.PublishError, match="not here"):
        publish.load_run(_files(tmp_path, dataset=str(tmp_path / "missing.jsonl"), dataset_sha256=None))


def test_scores_are_the_listed_metrics_only_and_numbers_only(tmp_path):
    _, rows, _ = publish.load_run(_files(tmp_path))
    assert publish.scores(rows[0]) == {"char_recall@8": 0.5, "doc_hit@1": 1.0}  # not latency, not sources
    assert publish.scores({"answered": True, "verdict": "supported"}) == {"answered": 1.0}


def test_gold_quotes_are_text_and_go_only_where_text_may_go():
    without = publish.gold(ITEM, with_text=False)
    assert without == [{"source": "legalbench/cuad/a.txt", "match": "span", "spans": [[10, 40]]},
                       {"source": "legal/b.txt", "match": "quote"}]  # fmt: skip
    assert publish.gold(ITEM, with_text=True)[1]["quotes"] == ["SYNTHETIC QUOTE"]


def test_experiment_metadata_is_flat_strings(tmp_path):
    meta, _, _ = publish.load_run(_files(tmp_path))
    md = publish.run_metadata(meta)
    assert md["git_sha"] == "abc1234" and md["setting.retriever"] == "scoped"
    assert all(isinstance(v, str) for v in md.values())


def test_publishing_needs_the_tool_configured(tmp_path):
    from tests.unit.fakes import make_settings

    run = _files(tmp_path)
    with pytest.raises(publish.PublishError, match="Langfuse is not configured"):
        publish.to_langfuse(run, make_settings())
    with pytest.raises(publish.PublishError, match="LangSmith is not configured"):
        publish.to_langsmith(run, make_settings())
