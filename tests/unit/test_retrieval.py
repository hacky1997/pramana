"""Retrieval scoring, ids, store guard, provision lookup."""

from __future__ import annotations

import chromadb
import pytest

import legal_rag.retrieval.search as search
from legal_rag.agent.tools import ProvisionIndex
from legal_rag.retrieval.store import EmbeddingMismatchError, collection_name, open_collection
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
