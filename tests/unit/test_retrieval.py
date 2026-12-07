"""Retrieval scoring, ids, store guard and paged reads, provision lookup."""

from __future__ import annotations

import chromadb
import pytest

import legal_rag.retrieval.search as search
from legal_rag.agent.tools import ProvisionIndex
from legal_rag.retrieval.store import EmbeddingMismatchError, collection_name, open_collection, scan
from tests.unit.fakes import DIM, DOCS, EMB, FakeEmbedder, make_settings


def test_exact_reference_uses_word_boundaries():
    f = search._contains_exact_legal_reference
    assert not f("What is section 3?", "Section 30 deals with wagering.")
    assert f("What is section 3?", "Section 3 describes communication.")
    assert f("IPC 302 punishment", "Under Section 302 the punishment is ...")


def test_bm25_minmax_is_normalised():
    scores = search._bm25_minmax("notice termination", [t for ts in DOCS.values() for t in ts])
    assert scores.min() >= 0.0 and scores.max() <= 1.0 and scores.max() == pytest.approx(1.0)


def test_retrieve_returns_real_chroma_ids(collection):
    chunks = search.retrieve("terminate agreement notice", collection, EMB, top_k=3)
    assert len({c.id for c in chunks}) == len(chunks) == 3
    assert all("::" in c.id for c in chunks)


def test_hybrid_scores_are_comparable(collection):
    chunks = search.hybrid_retrieve(
        "personal data erasure", collection, EMB, top_k=3, alpha=0.6, exact_boost=0.15, candidates=15
    )
    assert chunks and all(-1.0 <= c.score <= 1.5 for c in chunks)
    assert chunks[0].metadata["source"] == "legal/privacy.txt"


def test_retrieval_can_be_filtered_by_metadata(collection):
    where = {"source": "legal/privacy.txt"}
    dense = search.retrieve("terminate agreement notice", collection, EMB, top_k=3, where=where)
    hybrid = search.hybrid_retrieve(
        "terminate agreement notice", collection, EMB, top_k=3, alpha=0.6, exact_boost=0.15, candidates=15,
        where=where,
    )  # fmt: skip
    assert dense and hybrid
    assert {c.metadata["source"] for c in dense + hybrid} == {"legal/privacy.txt"}


def test_empty_collection_returns_nothing():
    col = chromadb.EphemeralClient().get_or_create_collection("empty_t")
    assert search.retrieve("anything", col, EMB, top_k=5) == []


def test_collection_is_named_per_model_and_guards_mismatch(tmp_path):
    cfg = make_settings(vector_db_dir=tmp_path / "db", chroma_collection_name="base")
    col = open_collection(cfg, EMB)
    assert col.name == collection_name("base", EMB.model_name) == "base--fake-hash-embedder"

    class OtherDim(FakeEmbedder):
        dim = DIM * 2

    with pytest.raises(EmbeddingMismatchError):
        open_collection(cfg, OtherDim())


def test_provision_lookup_matches_list_style_citations(collection):
    idx = ProvisionIndex(collection)
    hits = idx.find("420", limit=5)
    assert [h.metadata["source"] for h in hits] == ["legal/cases.txt"]  # "Sections 384, 419, 420 of the IPC"
    assert idx.find("42", limit=5) == [] and idx.find("4200", limit=5) == []
    assert idx.find("420", statute="Indian Penal Code", limit=5) and not idx.find(
        "420", statute="Companies Act", limit=5
    )
    assert [h.id for h in idx.find("30", limit=5)] == ["legal/contract.txt::1"]  # not "30 days" (no "section" word)


# ── Whole-collection reads are paged (Chroma fails on one unbounded read of a real corpus) ──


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
