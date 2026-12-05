"""Whole-collection reads are paged (Chroma fails on one unbounded read of a real corpus)."""

from __future__ import annotations

import chromadb
import pytest

from legal_rag.retrieval.store import scan
from tests.unit.fakes import EMB, make_settings


@pytest.fixture()
def bounded_reads(monkeypatch):
    """Make any collection.get() that could return the whole collection fail, as Chroma does at scale."""
    from chromadb.api.models.Collection import Collection

    real = Collection.get

    def get(self, ids=None, where=None, limit=None, offset=None, where_document=None, include=None):
        if ids is None and where is None and limit is None:
            raise AssertionError("unbounded collection.get()")
        return real(self, ids=ids, where=where, limit=limit, offset=offset, where_document=where_document,
                    include=include if include is not None else ["metadatas", "documents"])  # fmt: skip

    monkeypatch.setattr(Collection, "get", get)


def test_scan_pages_through_everything():
    col = chromadb.EphemeralClient().get_or_create_collection("scan_t")
    n = range(23)
    col.add(ids=[f"c{i}" for i in n], documents=[f"doc {i}" for i in n],
            metadatas=[{"source": f"s{i % 4}.txt"} for i in n], embeddings=[[float(i), 1.0] for i in n])  # fmt: skip
    rows = list(scan(col, ("documents", "metadatas"), page=5))
    assert sorted(r[0] for r in rows) == sorted(f"c{i}" for i in range(23))  # no row lost or repeated
    assert {r[2]["source"] for r in rows} == {"s0.txt", "s1.txt", "s2.txt", "s3.txt"}
    assert list(scan(chromadb.EphemeralClient().get_or_create_collection("scan_empty"), page=5)) == []


def test_ingest_provision_lookup_and_admin_listing_never_read_unbounded(tmp_path, monkeypatch, bounded_reads):
    import legal_rag.ingest.pipeline as ingest_mod
    from legal_rag.agent.tools import ProvisionIndex
    from legal_rag.retrieval.store import open_collection, resolve_index

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    corpus = tmp_path / "corpus"
    (corpus / "ipc").mkdir(parents=True)
    for n in (302, 420, 34):
        (corpus / "ipc" / f"Section_{n}.txt").write_text(f"Section {n} of the Indian Penal Code. " + "word " * 300)
    cfg = make_settings(corpus_dir=corpus, vector_db_dir=tmp_path / "db", chroma_collection_name="scan_i",
                        embedding_model=EMB.model_name, chunk_size=60, chunk_overlap=0, scan_page_size=2)  # fmt: skip
    monkeypatch.setattr("legal_rag.retrieval.store.get_settings", lambda: cfg)
    ingest_mod.run_ingest(cfg, show_table=False)
    (corpus / "ipc" / "Section_34.txt").unlink()  # the orphan sweep reads every chunk
    ingest_mod.run_ingest(cfg, show_table=False)
    name, fp = resolve_index(cfg)
    col = open_collection(cfg, EMB, name, fp)
    assert {m["source"] for _, _, m in scan(col)} == {"ipc/Section_302.txt", "ipc/Section_420.txt"}
    hits = ProvisionIndex(col).find("420", limit=5)
    assert hits and all(h.metadata["source"] == "ipc/Section_420.txt" for h in hits)
