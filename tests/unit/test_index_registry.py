"""Index versions: fingerprint, registry, writer lock, ingest targeting, whole-file skip."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import pytest

from legal_rag.retrieval import registry as reg_mod
from legal_rag.retrieval.registry import (
    IndexBusyError,
    IndexConfigError,
    IndexRegistry,
    fingerprint_id,
    index_fingerprint,
)
from legal_rag.retrieval.store import open_collection, resolve_index
from tests.unit.fakes import EMB, make_settings


def _cfg(tmp_path, **kw):
    base = dict(corpus_dir=tmp_path / "corpus", vector_db_dir=tmp_path / "db", chroma_collection_name="t",
                embedding_model=EMB.model_name, chunking_strategy="fixed", chunk_size=100, chunk_overlap=0)  # fmt: skip
    base.update(kw)
    return make_settings(**base)


def _corpus(tmp_path, files):
    for rel, text in files.items():
        path = tmp_path / "corpus" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


@pytest.fixture
def ingest(monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    return ingest_mod


def _words(prefix, n=300):
    return " ".join(f"{prefix}{i}" for i in range(n))


# ─── fingerprint ──────────────────────────────────────────────────────────────


def test_fingerprint_changes_with_anything_that_changes_vectors_or_chunks(monkeypatch, tmp_path):
    base = index_fingerprint(_cfg(tmp_path))
    for change in ({"embedding_model": "BAAI/bge-base-en-v1.5"}, {"embedding_model_revision": "abc123"},
                   {"chunking_strategy": "recursive"}, {"chunk_size": 200}, {"chunk_overlap": 10}):  # fmt: skip
        assert fingerprint_id(index_fingerprint(_cfg(tmp_path, **change))) != fingerprint_id(base), change
    assert index_fingerprint(_cfg(tmp_path, top_k=9, hybrid_alpha=0.1)) == base  # query-time settings don't
    monkeypatch.setattr(reg_mod, "INDEX_SCHEMA_VERSION", reg_mod.INDEX_SCHEMA_VERSION + 1)
    assert index_fingerprint(_cfg(tmp_path)) != base


# ─── registry file and lock ───────────────────────────────────────────────────


def test_registry_write_is_atomic(tmp_path, monkeypatch):
    reg = IndexRegistry(tmp_path)
    reg.add("v1", {"embedding_model": "m"}, status="ready")
    before = reg.path.read_text()

    def broken_dump(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(reg_mod.json, "dump", broken_dump)
    with pytest.raises(OSError):
        reg.add("v2", {"embedding_model": "m"})
    assert reg.path.read_text() == before  # never a half-written registry
    assert not list(tmp_path.glob(".registry-*"))  # no temp file left behind


def test_activate_keeps_the_previous_version_for_rollback(tmp_path):
    reg = IndexRegistry(tmp_path)
    reg.add("v1", {}, status="ready")
    reg.add("v2", {}, status="ready")
    assert reg.activate("v1") is None
    assert reg.activate("v2") == "v1"
    data = reg.load()
    assert data["active"] == "v2" and data["history"] == ["v2", "v1"] and data["versions"]["v1"]["status"] == "ready"
    with pytest.raises(IndexConfigError):
        reg.remove("v2")


def test_a_second_writer_is_refused_in_another_thread_and_another_process(tmp_path):
    reg = IndexRegistry(tmp_path)
    errors: list[Exception] = []
    with reg.writer():
        with reg.writer():  # the same thread may re-enter (promote → catch-up ingest)
            pass

        def other():
            try:
                with reg.writer():
                    pass
            except IndexBusyError as exc:
                errors.append(exc)

        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert len(errors) == 1

    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys, time, filelock; l = filelock.FileLock(sys.argv[1]); l.acquire(); "
         "print('held', flush=True); time.sleep(5)", str(tmp_path / reg_mod.LOCK_FILE)],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline().strip() == "held"
        t0 = time.monotonic()
        with pytest.raises(IndexBusyError, match="Another ingest"), reg.writer(wait_s=0.2):
            pass
        assert time.monotonic() - t0 < 2
    finally:
        holder.kill()
        holder.wait()
    with reg.writer():  # free again once the other process is gone
        pass


# ─── ingest targets a version ─────────────────────────────────────────────────


def test_first_ingest_creates_and_activates_a_version_and_later_ones_update_it(tmp_path, ingest):
    _corpus(tmp_path, {"a.txt": _words("a")})
    cfg = _cfg(tmp_path)
    report = ingest.run_ingest(cfg, show_table=False)
    reg = IndexRegistry(cfg.vector_db_dir)
    assert report.activated and reg.active() == report.index
    assert report.index.endswith(fingerprint_id(index_fingerprint(cfg)))
    version = reg.get(report.index)
    assert version["status"] == "active" and version["chunks"] > 0 and version["docs"] == 1

    _corpus(tmp_path, {"b.txt": _words("b")})
    again = ingest.run_ingest(cfg, show_table=False)
    assert again.index == report.index and not again.activated
    assert reg.get(report.index)["docs"] == 2


def test_settings_for_a_different_index_are_refused_and_change_nothing(tmp_path, ingest):
    _corpus(tmp_path, {"a.txt": _words("a")})
    cfg = _cfg(tmp_path)
    name = ingest.run_ingest(cfg, show_table=False).index
    before = IndexRegistry(cfg.vector_db_dir).path.read_text()
    for change in ({"embedding_model": "BAAI/bge-base-en-v1.5"}, {"chunk_size": 50}):
        with pytest.raises(IndexConfigError, match="index build"):
            ingest.run_ingest(_cfg(tmp_path, **change), show_table=False)
    assert IndexRegistry(cfg.vector_db_dir).path.read_text() == before
    assert resolve_index(cfg)[0] == name


def test_ingest_waits_for_no_one_while_another_writer_holds_the_lock(tmp_path, ingest):
    _corpus(tmp_path, {"a.txt": _words("a")})
    cfg = _cfg(tmp_path)
    done = threading.Event()
    release = threading.Event()

    def hold():
        with IndexRegistry(cfg.vector_db_dir).writer():
            done.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    done.wait(5)
    try:
        with pytest.raises(IndexBusyError):
            ingest.run_ingest(cfg, show_table=False)
    finally:
        release.set()
        t.join()


def test_unchanged_files_are_not_read_again(tmp_path, ingest, monkeypatch):
    _corpus(tmp_path, {"a.txt": _words("a"), "b.txt": _words("b")})
    cfg = _cfg(tmp_path)
    ingest.run_ingest(cfg, show_table=False)
    reads: list[str] = []
    real = ingest.read_source_text
    monkeypatch.setattr(ingest, "read_source_text", lambda p: reads.append(p) or real(p))

    ingest.run_ingest(cfg, show_table=False)
    assert reads == []  # same bytes: skipped before reading or chunking

    (tmp_path / "corpus" / "a.txt").write_text(_words("a") + " appended")
    ingest.run_ingest(cfg, show_table=False)
    assert [p.rsplit("/", 1)[1] for p in reads] == ["a.txt"]


def test_chunks_indexed_before_doc_hashes_get_one_so_the_next_run_skips_the_file(tmp_path, ingest, monkeypatch):
    _corpus(tmp_path, {"a.txt": _words("a")})
    cfg = _cfg(tmp_path)
    ingest.run_ingest(cfg, show_table=False)
    name, fingerprint = resolve_index(cfg)
    col = open_collection(cfg, EMB, name, fingerprint)
    got = col.get(include=["metadatas", "documents", "embeddings"])
    col.delete(ids=got["ids"])  # re-add as an older ingest wrote them: no doc_hash (update would merge it back)
    col.add(ids=got["ids"], documents=got["documents"], embeddings=got["embeddings"],
            metadatas=[{k: v for k, v in m.items() if k != "doc_hash"} for m in got["metadatas"]])  # fmt: skip
    assert not any("doc_hash" in m for m in col.get(include=["metadatas"])["metadatas"])

    ingest.run_ingest(cfg, show_table=False)  # reads the file once, embeds nothing, records the hash
    assert all("doc_hash" in m for m in col.get(include=["metadatas"])["metadatas"])
    reads: list[str] = []
    monkeypatch.setattr(ingest, "read_source_text", lambda p: reads.append(p) or "")
    ingest.run_ingest(cfg, show_table=False)
    assert reads == []


def test_delete_document_removes_its_chunks(tmp_path, ingest):
    _corpus(tmp_path, {"a.txt": _words("a"), "b.txt": _words("b")})
    cfg = _cfg(tmp_path)
    ingest.run_ingest(cfg, show_table=False)
    col = open_collection(cfg, EMB, *resolve_index(cfg))
    assert ingest.delete_document(col, "a.txt") > 0
    assert {m["source"] for m in col.get(include=["metadatas"])["metadatas"]} == {"b.txt"}


# ─── serving opens the active version ─────────────────────────────────────────


def test_serving_uses_the_active_versions_model_not_the_configured_one(tmp_path, ingest, monkeypatch, caplog):
    import legal_rag.retrieval.embeddings as emb_mod
    from legal_rag.retrieval.store import open_index

    _corpus(tmp_path, {"a.txt": _words("a")})
    ingest.run_ingest(_cfg(tmp_path), show_table=False)
    loaded: list[tuple] = []
    monkeypatch.setattr(emb_mod, "load_embedder", lambda *a, **k: loaded.append(a) or EMB)
    _, col = open_index(_cfg(tmp_path, embedding_model="BAAI/bge-base-en-v1.5"))
    assert loaded[0][0] == EMB.model_name and col.count() > 0
    assert "Settings describe a different index" in caplog.text


def test_fresh_install_boots_on_an_empty_index_without_registering_it(tmp_path, monkeypatch):
    import legal_rag.retrieval.embeddings as emb_mod
    from legal_rag.retrieval.store import open_index

    monkeypatch.setattr(emb_mod, "load_embedder", lambda *a, **k: EMB)
    _, col = open_index(_cfg(tmp_path))
    assert col.count() == 0 and not IndexRegistry(tmp_path / "db").exists()


def test_registry_is_readable_json(tmp_path, ingest):
    _corpus(tmp_path, {"a.txt": _words("a")})
    cfg = _cfg(tmp_path)
    ingest.run_ingest(cfg, show_table=False)
    data = json.loads((tmp_path / "db" / reg_mod.REGISTRY_FILE).read_text())
    assert set(data) == {"active", "history", "versions"}


def test_cli_ingest_reports_a_different_index_without_traceback(tmp_path, ingest):
    import argparse

    from legal_rag.cli import cmd_ingest

    _corpus(tmp_path, {"a.txt": _words("a")})
    args = argparse.Namespace(strategy=None, chunk_size=None, overlap=None, force=False, index=None)
    cmd_ingest(args, _cfg(tmp_path))
    with pytest.raises(SystemExit, match=r"ingest refused: .*index build"):
        cmd_ingest(args, _cfg(tmp_path, embedding_model="BAAI/bge-base-en-v1.5"))


def test_server_start_with_changed_settings_serves_the_index_it_has(tmp_path, ingest, monkeypatch, caplog):
    from legal_rag.api import service as svc_mod

    _corpus(tmp_path, {"a.txt": _words("a")})
    ingest.run_ingest(_cfg(tmp_path), show_table=False)
    changed = _cfg(tmp_path, embedding_model="BAAI/bge-base-en-v1.5", auto_ingest=True)
    monkeypatch.setattr(svc_mod, "get_settings", lambda: changed)
    monkeypatch.setattr("legal_rag.retrieval.embeddings.load_embedder", lambda *a, **k: EMB)
    service = svc_mod.RAGService()
    service.initialize()
    assert service.is_ready and service.collection.count() > 0
    assert "AUTO_INGEST skipped" in caplog.text
