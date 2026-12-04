"""A running server switches index versions without a restart (promote, rollback)."""

from __future__ import annotations

import os
import threading
import time

import pytest

from legal_rag.api import service as svc_mod
from legal_rag.ingest import versions
from legal_rag.retrieval.registry import IndexRegistry
from tests.unit.fakes import EMB, make_settings


def _cfg(tmp_path, chunk_size=100):
    return make_settings(corpus_dir=tmp_path / "corpus", vector_db_dir=tmp_path / "db", chroma_collection_name="t",
                         embedding_model=EMB.model_name, chunking_strategy="fixed", chunk_size=chunk_size,
                         chunk_overlap=0, memory_db_path=tmp_path / "mem.db")  # fmt: skip


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    monkeypatch.setattr("legal_rag.retrieval.embeddings.load_embedder", lambda *a, **k: EMB)
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "a.txt").write_text(" ".join(f"a{i}" for i in range(300)))
    old_cfg, new_cfg = _cfg(tmp_path), _cfg(tmp_path, chunk_size=50)
    old = ingest_mod.run_ingest(old_cfg, show_table=False).index
    new = versions.build(new_cfg).index
    monkeypatch.setattr(svc_mod, "get_settings", lambda: old_cfg)
    service = svc_mod.RAGService()
    service.initialize()
    return service, new_cfg, old, new


def _bump(path):
    """Make sure the registry's mtime moves even on coarse-clock filesystems."""
    st = path.stat()
    os.utime(path, (st.st_atime, st.st_mtime + 1))


def _wait_for(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_promote_elsewhere_is_picked_up_on_the_next_request(setup):
    service, new_cfg, old, new = setup
    assert service.current().index_name == old
    versions.promote(new_cfg, new, skip_eval_reason="test")
    _bump(IndexRegistry(new_cfg.vector_db_dir).path)
    service.current()  # notices the change and starts loading in the background
    assert _wait_for(lambda: service.index_name == new)
    assert service.current().collection.name == new

    versions.rollback(new_cfg)
    _bump(IndexRegistry(new_cfg.vector_db_dir).path)
    service.current()
    assert _wait_for(lambda: service.index_name == old)


def test_requests_keep_the_old_index_while_the_new_one_loads(setup, monkeypatch):
    service, new_cfg, old, new = setup
    gate = threading.Event()
    real_load = service._load

    def slow_load():
        gate.wait(5)
        return real_load()

    monkeypatch.setattr(service, "_load", slow_load)
    versions.promote(new_cfg, new, skip_eval_reason="test")
    _bump(IndexRegistry(new_cfg.vector_db_dir).path)
    assert service.current().index_name == old  # loading started; this request is served by the old one
    assert service.current().index_name == old and not service.reload()  # one reload at a time
    gate.set()
    assert _wait_for(lambda: service.index_name == new)


def test_a_failed_reload_keeps_serving_and_is_not_retried_until_the_registry_changes(setup, monkeypatch, caplog):
    service, new_cfg, old, new = setup
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("model download failed")

    monkeypatch.setattr(service, "_load", broken)
    versions.promote(new_cfg, new, skip_eval_reason="test")
    _bump(IndexRegistry(new_cfg.vector_db_dir).path)
    service.current()
    assert _wait_for(lambda: len(calls) == 1 and not service._reload_lock.locked())
    for _ in range(3):
        assert service.current().index_name == old
    time.sleep(0.05)
    assert len(calls) == 1 and "Index reload failed" in caplog.text


def test_ready_reports_the_index_being_served(setup, monkeypatch):
    from fastapi.testclient import TestClient

    from legal_rag.api import app as app_mod

    service, *_, old, _new = setup
    monkeypatch.setattr(app_mod, "rag_service", service)
    body = TestClient(app_mod.app).get("/ready").json()
    assert body["index"] == old and body["indexed_chunks"] > 0
