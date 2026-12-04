"""Admin API: upload/replace/delete documents through the single ingest worker."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from legal_rag.api import admin as admin_mod
from legal_rag.api import app as app_mod
from legal_rag.api import service as svc_mod
from legal_rag.api.ingest_worker import IngestWorker
from legal_rag.api.ratelimit import TokenBucket
from legal_rag.retrieval.registry import IndexRegistry
from tests.unit.fakes import EMB, make_settings

ADMIN = {"Authorization": "Bearer admin-secret"}
NEW_TEXT = ("Section 999 of the Zebracorn Protection Act: whoever harms a zebracorn shall be punished "
            "with imprisonment of up to seven years. ") * 4  # fmt: skip


def _cfg(tmp_path, **kw):
    base = dict(corpus_dir=tmp_path / "corpus", vector_db_dir=tmp_path / "db", chroma_collection_name="t",
                embedding_model=EMB.model_name, chunking_strategy="fixed", chunk_size=60, chunk_overlap=0,
                memory_db_path=tmp_path / "mem.db", admin_api_keys="admin-secret", auth_mode="api_key",
                api_keys="chat-key")  # fmt: skip
    base.update(kw)
    return make_settings(**base)


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    monkeypatch.setattr("legal_rag.retrieval.embeddings.load_embedder", lambda *a, **k: EMB)
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "contract.txt").write_text(
        "Either party may terminate this Agreement upon 30 days written notice to the other party. " * 6
    )

    def build(**kw):
        cfg = _cfg(tmp_path, **kw)
        ingest_mod.run_ingest(cfg, show_table=False)
        monkeypatch.setattr(svc_mod, "get_settings", lambda: cfg)
        monkeypatch.setattr("legal_rag.api.auth.get_settings", lambda: cfg)
        service = svc_mod.RAGService()
        service.initialize()
        worker = IngestWorker(lambda: cfg)
        monkeypatch.setattr(app_mod, "rag_service", service)
        monkeypatch.setattr(admin_mod, "rag_service", service)
        monkeypatch.setattr(admin_mod, "worker", worker)
        monkeypatch.setattr(app_mod, "limiter", TokenBucket(600, 100))
        return TestClient(app_mod.app), cfg, worker, service

    return build


def _upload(client, name, data, headers=ADMIN):
    return client.post("/admin/documents", files={"file": (name, data, "text/plain")}, headers=headers)


def _sources(service):
    return {m["source"] for m in service.current().collection.get(include=["metadatas"])["metadatas"]}


def test_admin_routes_do_not_exist_without_admin_keys(make_client):
    client, *_ = make_client(admin_api_keys="")
    assert _upload(client, "a.txt", b"hello").status_code == 404
    assert client.get("/admin/documents", headers=ADMIN).status_code == 404


def test_a_chat_key_cannot_use_admin_routes(make_client):
    client, *_ = make_client()
    assert _upload(client, "a.txt", NEW_TEXT.encode(), headers={"Authorization": "Bearer chat-key"}).status_code == 401
    assert _upload(client, "a.txt", NEW_TEXT.encode(), headers={}).status_code == 401


def test_upload_is_indexed_in_the_background_and_answerable(make_client):
    client, cfg, worker, service = make_client()
    r = _upload(client, "zebracorn act.txt", NEW_TEXT.encode())
    assert r.status_code == 202, r.text
    job_id, document = r.json()["job_id"], r.json()["document"]
    assert document == "uploads/zebracorn_act.txt"
    assert worker.wait_idle()
    job = client.get(f"/admin/jobs/{job_id}", headers=ADMIN).json()
    assert job["status"] == "done" and job["chunks_added"] > 0 and job["index"] == service.index_name
    assert document in _sources(service)  # queryable now, no restart

    listed = {d["document"]: d for d in client.get("/admin/documents", headers=ADMIN).json()["documents"]}
    assert listed[document]["uploaded_by"].startswith("admin:") and listed[document]["doc_hash"]
    assert IndexRegistry(cfg.vector_db_dir).get(service.index_name)["docs"] == 2

    answer = client.post("/chat", json={"query": "What is the punishment for harming a zebracorn?"},
                         headers={"Authorization": "Bearer chat-key"}).json()  # fmt: skip
    assert document in {c["source"] for c in answer["citations"]}


def test_same_content_again_is_unchanged_and_new_content_replaces_it(make_client):
    client, _, worker, service = make_client()
    assert _upload(client, "act.txt", NEW_TEXT.encode()).status_code == 202
    worker.wait_idle()
    again = _upload(client, "act.txt", NEW_TEXT.encode())
    assert again.status_code == 200 and again.json()["status"] == "unchanged"

    replaced = _upload(client, "act.txt", b"Section 1000 replaces it entirely. " * 10)
    assert replaced.status_code == 202
    worker.wait_idle()
    texts = service.current().collection.get(where={"source": "uploads/act.txt"}, include=["documents"])["documents"]
    assert texts and all("zebracorn" not in t.lower() for t in texts)


@pytest.mark.parametrize(
    "name,data,code",
    [
        ("tool.exe", b"MZ\x90\x00", 415),  # type not allowed
        ("fake.pdf", b"just text, not a pdf", 415),  # content does not match the extension
        ("fake.docx", b"%PDF-1.7 not a docx", 415),
        ("binary.txt", b"abc\x00\x01\x02def", 415),
        ("empty.txt", b"", 415),
    ],
)
def test_bad_files_are_rejected_before_anything_is_stored(make_client, tmp_path, name, data, code):
    client, *_ = make_client()
    assert _upload(client, name, data).status_code == code
    leftovers = (
        [p.name for p in (tmp_path / "corpus" / "uploads").iterdir()]
        if (tmp_path / "corpus" / "uploads").exists()
        else []
    )
    assert leftovers == []


def test_an_oversized_upload_is_refused_and_leaves_no_file(make_client, tmp_path):
    client, *_ = make_client(max_upload_bytes=2048)
    assert _upload(client, "big.txt", b"a" * 5000).status_code == 413
    assert not any((tmp_path / "corpus" / "uploads").iterdir())


@pytest.mark.parametrize("name,expected", [
    ("../../etc/passwd.txt", "passwd.txt"), ("..\\..\\win.ini.md", "win.ini.md"), (".hidden.txt", "hidden.txt"),
    ("Re port (final).PDF", "Re_port_final.pdf"), ("", "document"),
])  # fmt: skip
def test_filenames_are_sanitised(name, expected):
    assert admin_mod.safe_filename(name) == expected


def test_path_traversal_in_the_filename_stays_in_the_uploads_folder(make_client, tmp_path):
    client, _, worker, _ = make_client()
    r = _upload(client, "../../outside.txt", NEW_TEXT.encode())
    assert r.status_code == 202 and r.json()["document"] == "uploads/outside.txt"
    assert not (tmp_path / "outside.txt").exists()
    worker.wait_idle()


def test_delete_removes_the_file_and_its_chunks(make_client, tmp_path):
    client, _, worker, service = make_client()
    _upload(client, "act.txt", NEW_TEXT.encode())
    worker.wait_idle()
    r = client.delete("/admin/documents/uploads/act.txt", headers=ADMIN)
    assert r.status_code == 202
    worker.wait_idle()
    assert client.get(f"/admin/jobs/{r.json()['job_id']}", headers=ADMIN).json()["chunks_removed"] > 0
    assert "uploads/act.txt" not in _sources(service)
    assert not (tmp_path / "corpus" / "uploads" / "act.txt").exists()


def test_delete_outside_the_corpus_is_refused(make_client):
    client, *_ = make_client()
    assert client.delete("/admin/documents/..%2F..%2Fsecrets.txt", headers=ADMIN).status_code in (400, 404)
    assert client.delete("/admin/documents/../../secrets.txt", headers=ADMIN).status_code in (400, 404)


def test_upload_waits_for_another_writer_and_fails_cleanly_if_it_does_not_finish(make_client):
    client, cfg, worker, _ = make_client(ingest_lock_wait_s=0.2)
    with IndexRegistry(cfg.vector_db_dir).writer():
        # The worker thread can't take the lock held here by another thread/process.
        import threading

        result = {}

        def upload():
            result["r"] = _upload(client, "act.txt", NEW_TEXT.encode())

        t = threading.Thread(target=upload)
        t.start()
        t.join()
        assert worker.wait_idle()
    job = client.get(f"/admin/jobs/{result['r'].json()['job_id']}", headers=ADMIN).json()
    assert job["status"] == "failed" and "IndexBusyError" in job["error"]


def test_a_full_queue_answers_503(make_client, monkeypatch):
    client, *_ = make_client(ingest_queue_size=1)
    from legal_rag.api.ingest_worker import QueueFullError

    def full(*a, **k):
        raise QueueFullError("1 ingest jobs are already waiting")

    monkeypatch.setattr(admin_mod.worker, "submit", full)
    r = _upload(client, "act.txt", NEW_TEXT.encode())
    assert r.status_code == 503 and r.headers["retry-after"] == "30"


def test_upload_into_an_empty_install_creates_the_first_index(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    monkeypatch.setattr("legal_rag.retrieval.embeddings.load_embedder", lambda *a, **k: EMB)
    cfg = _cfg(tmp_path)
    (tmp_path / "corpus" / "uploads").mkdir(parents=True)
    (tmp_path / "corpus" / "uploads" / "first.txt").write_text(NEW_TEXT)
    worker = IngestWorker(lambda: cfg)
    job = worker.submit("index", "uploads/first.txt", "admin:x")
    assert worker.wait_idle()
    assert job.status == "done" and IndexRegistry(cfg.vector_db_dir).active() == job.index
