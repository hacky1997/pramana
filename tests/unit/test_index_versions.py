"""Blue/green index lifecycle: build → eval → promote (quality gate), catch-up, rollback, gc."""

from __future__ import annotations

import json

import chromadb
import pytest

from legal_rag.ingest import versions
from legal_rag.retrieval.registry import IndexConfigError, IndexRegistry
from legal_rag.retrieval.store import open_collection, resolve_index
from tests.unit.fakes import EMB, make_settings


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod
    import legal_rag.retrieval.embeddings as emb_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    monkeypatch.setattr(emb_mod, "load_embedder", lambda *a, **k: EMB)


def _cfg(tmp_path, chunk_size=100, **kw):
    return make_settings(corpus_dir=tmp_path / "corpus", vector_db_dir=tmp_path / "db", chroma_collection_name="t",
                         embedding_model=EMB.model_name, chunking_strategy="fixed", chunk_size=chunk_size,
                         chunk_overlap=0, **kw)  # fmt: skip


def _write(tmp_path, rel, prefix, n=300):
    path = tmp_path / "corpus" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join(f"{prefix}{i}" for i in range(n)))


def _sources(cfg, name):
    col = open_collection(cfg, EMB, name, IndexRegistry(cfg.vector_db_dir).get(name)["fingerprint"], create=False)
    return {m["source"] for m in col.get(include=["metadatas"])["metadatas"]}


def _fake_eval(cfg, name, hit5, sha="d1"):
    """Record an eval result for ``name`` as `index eval` would (without running the evals)."""
    path = cfg.vector_db_dir / f"{name}.json"
    path.write_text(json.dumps({
        "meta": {"mode": "retrieval", "dataset_sha256": sha, "subset_sha256": None,
                 "settings": {"retriever": "hybrid"}},
        "summary": {"overall": {"hit@5": hit5, "hit@1": hit5, "rr": hit5, "recall@5": hit5}},
    }))  # fmt: skip
    reg = IndexRegistry(cfg.vector_db_dir)
    with reg.writer():
        reg.update(name, eval={"path": str(path), "summary": {"hit@5": hit5}})


@pytest.fixture
def live(tmp_path):
    """An active index (chunk size 100) and a newly built one (chunk size 50)."""
    import legal_rag.ingest.pipeline as ingest_mod

    _write(tmp_path, "a.txt", "a")
    old_cfg, new_cfg = _cfg(tmp_path), _cfg(tmp_path, chunk_size=50)
    old = ingest_mod.run_ingest(old_cfg, show_table=False).index
    new = versions.build(new_cfg).index
    return old_cfg, new_cfg, old, new


def test_build_makes_a_new_version_beside_the_live_one(live):
    old_cfg, new_cfg, old, new = live
    reg = IndexRegistry(old_cfg.vector_db_dir)
    assert new != old and reg.active() == old  # serving untouched
    assert reg.get(new)["status"] == "ready" and _sources(new_cfg, new) == {"a.txt"}
    with pytest.raises(IndexConfigError, match="already has these settings"):
        versions.build(old_cfg)


def test_promote_needs_evals_for_both_versions(live):
    old_cfg, new_cfg, old, new = live
    with pytest.raises(IndexConfigError, match=f"index eval {new}"):
        versions.promote(new_cfg, new)
    _fake_eval(new_cfg, new, 0.9)
    with pytest.raises(IndexConfigError, match=f"index eval {old}"):
        versions.promote(new_cfg, new)
    assert IndexRegistry(old_cfg.vector_db_dir).active() == old


def test_a_regressing_version_is_not_promoted(live):
    old_cfg, new_cfg, old, new = live
    _fake_eval(old_cfg, old, 0.90)
    _fake_eval(new_cfg, new, 0.70)
    with pytest.raises(IndexConfigError, match=r"(?s)regresses against .*hit@5: 0\.9000 -> 0\.7000"):
        versions.promote(new_cfg, new)
    assert IndexRegistry(old_cfg.vector_db_dir).active() == old


def test_evals_on_different_datasets_are_not_comparable(live):
    old_cfg, new_cfg, old, new = live
    _fake_eval(old_cfg, old, 0.9, sha="d1")
    _fake_eval(new_cfg, new, 0.9, sha="d2")
    with pytest.raises(IndexConfigError, match="not comparable"):
        versions.promote(new_cfg, new)


def test_promote_catches_up_with_documents_added_during_the_build_then_switches(live, tmp_path):
    old_cfg, new_cfg, old, new = live
    _fake_eval(old_cfg, old, 0.90)
    _fake_eval(new_cfg, new, 0.92)
    _write(tmp_path, "added_later.txt", "z")
    assert versions.promote(new_cfg, new) == old
    reg = IndexRegistry(old_cfg.vector_db_dir)
    assert reg.active() == new and "passed the quality gate" in reg.get(new)["activation_note"]
    assert _sources(new_cfg, new) == {"a.txt", "added_later.txt"}
    assert resolve_index(new_cfg)[0] == new


def test_skipping_the_eval_is_allowed_with_a_recorded_reason(live):
    _, new_cfg, _, new = live
    versions.promote(new_cfg, new, skip_eval_reason="eval set does not cover the new statutes")
    assert "eval skipped: eval set does not cover" in IndexRegistry(new_cfg.vector_db_dir).get(new)["activation_note"]


def test_rollback_returns_to_the_previous_version(live):
    old_cfg, new_cfg, old, new = live
    versions.promote(new_cfg, new, skip_eval_reason="test")
    assert versions.rollback(old_cfg) == old
    assert IndexRegistry(old_cfg.vector_db_dir).active() == old
    assert versions.rollback(old_cfg) == new  # and forward again


def test_rollback_with_no_previous_version_is_refused(tmp_path):
    import legal_rag.ingest.pipeline as ingest_mod

    _write(tmp_path, "a.txt", "a")
    ingest_mod.run_ingest(_cfg(tmp_path), show_table=False)
    with pytest.raises(IndexConfigError, match="No previous"):
        versions.rollback(_cfg(tmp_path))


def test_gc_keeps_the_newest_versions_and_never_the_active_one(live, tmp_path):
    old_cfg, _, old, new = live
    extra = [versions.build(_cfg(tmp_path, chunk_size=size)).index for size in (60, 70)]
    removed = versions.gc(old_cfg, keep=1)
    reg = IndexRegistry(old_cfg.vector_db_dir)
    assert old not in removed and reg.active() == old
    assert set(removed) == {new, extra[0]} and set(reg.load()["versions"]) == {old, extra[1]}
    names = {c.name for c in chromadb.PersistentClient(path=str(old_cfg.vector_db_dir)).list_collections()}
    assert new not in names and extra[0] not in names


def test_eval_records_the_result_in_the_registry(live, monkeypatch):
    import subprocess

    _, new_cfg, _, new = live
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        out = cmd[cmd.index("--out") + 1]
        from pathlib import Path

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"meta": {"dataset_sha256": "d1", "valid": True},
                                         "summary": {"overall": {"hit@5": 0.8}}}))  # fmt: skip
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(versions.subprocess, "run", fake_run)
    record = versions.evaluate(new_cfg, new)
    cmd = seen["cmd"]
    assert cmd[cmd.index("--index") + 1] == new
    assert cmd[cmd.index("--retriever") + 1] == ("scoped" if new_cfg.retriever == "scoped" else "hybrid")
    assert cmd[cmd.index("--dataset") + 1] == new_cfg.index_eval_dataset and "--subset" not in cmd
    assert IndexRegistry(new_cfg.vector_db_dir).get(new)["eval"]["summary"] == {"hit@5": 0.8} == record["summary"]

    real = new_cfg.model_copy(update={"index_eval_dataset": "evals/datasets/external/legalbench_rag.jsonl",
                                      "index_eval_subset": "evals/datasets/legalbench_rag_sample_ids.txt",
                                      "retriever": "legacy"})  # fmt: skip
    versions.evaluate(real, new)
    cmd = seen["cmd"]
    assert cmd[cmd.index("--dataset") + 1] == "evals/datasets/external/legalbench_rag.jsonl"
    assert cmd[cmd.index("--subset") + 1] == "evals/datasets/legalbench_rag_sample_ids.txt"
    assert cmd[cmd.index("--retriever") + 1] == "hybrid"


def test_eval_of_an_unknown_version_is_refused(tmp_path):
    with pytest.raises(IndexConfigError, match="No index version"):
        versions.evaluate(_cfg(tmp_path), "nope")


def test_eval_runner_reports_the_versions_own_settings(live, monkeypatch, tmp_path):
    """evals/run.py --index evaluates that version, labelled with its model and chunking."""
    import sys

    from evals import run as run_mod

    *_, new = live
    out = tmp_path / "r.json"
    monkeypatch.setattr(run_mod, "get_settings", lambda: _cfg(tmp_path), raising=False)
    monkeypatch.setattr("legal_rag.settings.get_settings", lambda: _cfg(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run", "--mode", "retrieval", "--index", new, "--limit", "2", "--out", str(out)])
    run_mod.main()
    meta = json.loads(out.read_text())["meta"]
    assert meta["index"] == new and meta["settings"]["chunk_size"] == 50


def test_cli_index_commands(live, capsys, monkeypatch):
    import argparse

    from legal_rag.cli import cmd_index

    old_cfg, new_cfg, old, new = live
    monkeypatch.setenv("COLUMNS", "250")
    cmd_index(argparse.Namespace(action="list"), old_cfg)
    out = capsys.readouterr().out
    assert old in out and new in out
    with pytest.raises(SystemExit, match="--skip-eval needs --reason"):
        cmd_index(argparse.Namespace(action="promote", name=new, skip_eval=True, reason=None), new_cfg)
    with pytest.raises(SystemExit, match="index promote refused"):
        cmd_index(argparse.Namespace(action="promote", name=new, skip_eval=False, reason=None), new_cfg)


def test_gate_outside_the_repository_says_where_to_run_it(live, monkeypatch, tmp_path):
    """The gate runs the evals package as `python -m evals.gate`, which lives in the repository."""
    old_cfg, new_cfg, old, new = live
    _fake_eval(old_cfg, old, 0.90)
    _fake_eval(new_cfg, new, 0.92)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(IndexConfigError, match="repository root"):
        versions.promote(new_cfg, new)


def test_a_small_drop_within_the_ci_allowance_still_blocks_promotion(live):
    """0.93 -> 0.89 is inside evals/gate.py's 0.05 CI allowance, but a promote compares runs from
    one machine: any drop is a real regression (the bge-base case seen live)."""
    old_cfg, new_cfg, old, new = live
    _fake_eval(old_cfg, old, 0.9318)
    _fake_eval(new_cfg, new, 0.8864)
    with pytest.raises(IndexConfigError, match="regresses"):
        versions.promote(new_cfg, new)
    lenient = new_cfg.model_copy(update={"index_promote_tolerance": 0.05})
    assert versions.promote(lenient, new) == old  # an explicit allowance, if the team chooses one
