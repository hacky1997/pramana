"""Ingestion idempotency and cleanup (fake embedder, temp DB)."""

from __future__ import annotations

import pytest

from legal_rag.retrieval.store import open_collection
from tests.unit.fakes import EMB, make_settings


def test_ingest_is_idempotent_and_removes_stale_chunks(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    doc = corpus / "sub" / "a.txt"
    doc.write_text(" ".join(f"word{i}" for i in range(600)))
    cfg = make_settings(
        corpus_dir=corpus, vector_db_dir=tmp_path / "db", chroma_collection_name="ingest_t", embedding_model="x"
    )

    ingest_mod.run_ingest(cfg, strategy="fixed", chunk_size=100, overlap=10)
    col = open_collection(cfg, EMB)
    first = col.count()
    assert first >= 5
    assert col.get(limit=1)["metadatas"][0]["source"] == "sub/a.txt"

    ingest_mod.run_ingest(cfg, strategy="fixed", chunk_size=100, overlap=10)  # unchanged → no duplicates
    assert col.count() == first

    doc.write_text(" ".join(f"word{i}" for i in range(150)))  # shorter file → stale chunks removed
    ingest_mod.run_ingest(cfg, strategy="fixed", chunk_size=100, overlap=10)
    assert 0 < col.count() < first

    doc.rename(corpus / "b.txt")  # renamed file → old source's chunks removed, new ones indexed
    ingest_mod.run_ingest(cfg, strategy="fixed", chunk_size=100, overlap=10)
    sources = {m["source"] for m in col.get(include=["metadatas"])["metadatas"]}
    assert sources == {"b.txt"}


def _setup(tmp_path, monkeypatch, name):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    corpora = {}
    for corpus, fname in (("main", "contract.txt"), ("other", "ipc/Section_302.txt")):
        path = tmp_path / corpus / fname
        path.parent.mkdir(parents=True)
        path.write_text(" ".join(f"{corpus}{i}" for i in range(300)))
        corpora[corpus] = make_settings(
            corpus_dir=tmp_path / corpus, vector_db_dir=tmp_path / "db", chroma_collection_name=name,
            embedding_model="x",
        )  # fmt: skip
    return ingest_mod, corpora


def test_ingesting_another_corpus_into_the_same_index_is_refused(tmp_path, monkeypatch):
    ingest_mod, corpora = _setup(tmp_path, monkeypatch, "guard_t")
    ingest_mod.run_ingest(corpora["main"], strategy="fixed", chunk_size=100, overlap=0)
    col = open_collection(corpora["main"], EMB)
    before = col.count()

    with pytest.raises(ingest_mod.CorpusMismatchError, match="different corpus"):
        ingest_mod.run_ingest(corpora["other"], strategy="fixed", chunk_size=100, overlap=0)
    assert col.count() == before  # nothing deleted, nothing mixed in
    assert {m["source"] for m in col.get(include=["metadatas"])["metadatas"]} == {"contract.txt"}

    # --force replaces the index deliberately.
    ingest_mod.run_ingest(corpora["other"], strategy="fixed", chunk_size=100, overlap=0, force=True)
    col = open_collection(corpora["other"], EMB)
    assert {m["source"] for m in col.get(include=["metadatas"])["metadatas"]} == {"ipc/Section_302.txt"}


def test_index_built_before_corpus_tags_is_guarded_and_then_tagged(tmp_path, monkeypatch):
    ingest_mod, corpora = _setup(tmp_path, monkeypatch, "legacy_t")
    ingest_mod.run_ingest(corpora["main"], strategy="fixed", chunk_size=100, overlap=0)
    col = open_collection(corpora["main"], EMB)
    # Simulate an index from before chunks recorded their corpus: rebuild the rows without the tag.
    rows = col.get(include=["metadatas", "documents", "embeddings"])
    legacy = [{k: v for k, v in m.items() if k != "corpus_dir"} for m in rows["metadatas"]]
    col.delete(ids=rows["ids"])
    col.add(ids=rows["ids"], documents=rows["documents"], embeddings=rows["embeddings"], metadatas=legacy)
    assert not any("corpus_dir" in m for m in col.get(include=["metadatas"])["metadatas"])

    with pytest.raises(ingest_mod.CorpusMismatchError):
        ingest_mod.run_ingest(corpora["other"], strategy="fixed", chunk_size=100, overlap=0)

    ingest_mod.run_ingest(corpora["main"], strategy="fixed", chunk_size=100, overlap=0)  # same corpus: allowed
    metas = col.get(include=["metadatas"])["metadatas"]
    assert {m["corpus_dir"] for m in metas} == {(tmp_path / "main").as_posix()}


def test_cli_reports_refusal_without_traceback(tmp_path, monkeypatch):
    import argparse

    from legal_rag.cli import cmd_ingest

    _, corpora = _setup(tmp_path, monkeypatch, "cli_t")
    args = argparse.Namespace(strategy="fixed", chunk_size=100, overlap=0, force=False)
    cmd_ingest(args, corpora["main"])
    with pytest.raises(SystemExit, match="ingest refused"):
        cmd_ingest(args, corpora["other"])
