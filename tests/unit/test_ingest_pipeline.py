"""Ingestion idempotency and cleanup (fake embedder, temp DB)."""

from __future__ import annotations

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
