"""Ingestion idempotency and cleanup (fake embedder, temp DB)."""

from __future__ import annotations

from pathlib import Path

import pytest

from legal_rag.retrieval.store import open_collection, resolve_index
from tests.unit.fakes import EMB, make_settings


def active(cfg):
    """The active index version's collection."""
    name, fingerprint = resolve_index(cfg)
    return open_collection(cfg, EMB, name, fingerprint)


def test_ingest_is_idempotent_and_removes_stale_chunks(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    doc = corpus / "sub" / "a.txt"
    doc.write_text(" ".join(f"word{i}" for i in range(600)))
    cfg = make_settings(
        corpus_dir=corpus,
        vector_db_dir=tmp_path / "db",
        chroma_collection_name="ingest_t",
        embedding_model=EMB.model_name,
    )

    ingest_mod.run_ingest(cfg, strategy="fixed", chunk_size=100, overlap=10)
    col = active(cfg)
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
            embedding_model=EMB.model_name,
        )  # fmt: skip
    return ingest_mod, corpora


def test_ingesting_another_corpus_into_the_same_index_is_refused(tmp_path, monkeypatch):
    ingest_mod, corpora = _setup(tmp_path, monkeypatch, "guard_t")
    ingest_mod.run_ingest(corpora["main"], strategy="fixed", chunk_size=100, overlap=0)
    col = active(corpora["main"])
    before = col.count()

    with pytest.raises(ingest_mod.CorpusMismatchError, match="different corpus"):
        ingest_mod.run_ingest(corpora["other"], strategy="fixed", chunk_size=100, overlap=0)
    assert col.count() == before  # nothing deleted, nothing mixed in
    assert {m["source"] for m in col.get(include=["metadatas"])["metadatas"]} == {"contract.txt"}

    # --force replaces the index deliberately.
    ingest_mod.run_ingest(corpora["other"], strategy="fixed", chunk_size=100, overlap=0, force=True)
    col = active(corpora["other"])
    assert {m["source"] for m in col.get(include=["metadatas"])["metadatas"]} == {"ipc/Section_302.txt"}


def test_index_built_before_the_corpus_was_recorded_is_guarded_and_then_recorded(tmp_path, monkeypatch):
    _, corpora = _setup(tmp_path, monkeypatch, "legacy_t")
    import legal_rag.ingest.pipeline as ingest_mod

    # An index from before ingest recorded its corpus: chunks only, no corpus in the collection metadata.
    col = open_collection(corpora["main"], EMB)  # unversioned '<base>--<model>', as before versions
    col.add(ids=["x"], documents=["main0 main1"], embeddings=[EMB.embed_query("main0").tolist()],
            metadatas=[{"source": "contract.txt", "chunk_index": 0}])  # fmt: skip
    assert "corpus_dir" not in (col.metadata or {})

    with pytest.raises(ingest_mod.CorpusMismatchError, match=r"files like 'contract\.txt'"):
        ingest_mod.run_ingest(corpora["other"])

    ingest_mod.run_ingest(corpora["main"])  # same files: allowed
    meta = active(corpora["main"]).metadata  # the legacy index was adopted as the active version
    assert active(corpora["main"]).name == "legacy_t--fake-hash-embedder"
    assert meta["corpus_dir"] == (tmp_path / "main").as_posix()
    assert meta["embedding_model"] == EMB.model_name  # the existing collection metadata is kept


def test_same_corpus_written_as_a_relative_or_absolute_path_is_accepted(tmp_path, monkeypatch):
    ingest_mod, corpora = _setup(tmp_path, monkeypatch, "paths_t")
    monkeypatch.chdir(tmp_path)
    relative = corpora["main"].model_copy(update={"corpus_dir": Path("main")})
    ingest_mod.run_ingest(relative, strategy="fixed", chunk_size=100, overlap=0)
    n = active(relative).count()
    ingest_mod.run_ingest(corpora["main"], strategy="fixed", chunk_size=100, overlap=0)  # absolute: same folder
    assert active(relative).count() == n


def test_moved_repo_keeps_its_index(tmp_path, monkeypatch):
    """Same configured relative path, different absolute location (the repo was moved)."""
    ingest_mod, corpora = _setup(tmp_path, monkeypatch, "moved_t")
    monkeypatch.chdir(tmp_path)
    relative = corpora["main"].model_copy(update={"corpus_dir": Path("main")})
    ingest_mod.run_ingest(relative, strategy="fixed", chunk_size=100, overlap=0)
    col = active(relative)
    meta = {k: v for k, v in col.metadata.items() if not k.startswith("hnsw:")}
    col.modify(metadata={**meta, "corpus_path": "/old/checkout/main"})  # as recorded before the move
    ingest_mod.run_ingest(relative, strategy="fixed", chunk_size=100, overlap=0)


def test_cli_reports_refusal_without_traceback(tmp_path, monkeypatch):
    import argparse

    from legal_rag.cli import cmd_ingest

    _, corpora = _setup(tmp_path, monkeypatch, "cli_t")
    args = argparse.Namespace(strategy="fixed", chunk_size=100, overlap=0, force=False)
    cmd_ingest(args, corpora["main"])
    with pytest.raises(SystemExit, match="ingest refused"):
        cmd_ingest(args, corpora["other"])
