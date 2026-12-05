"""The optional cross-encoder rerank stage orders the fused candidates by its scores."""

from __future__ import annotations

from legal_rag.retrieval import retriever as mod
from legal_rag.retrieval.lexical import open_lexical
from tests.unit.fakes import EMB
from tests.unit.test_retriever import kb  # noqa: F401  (fixture)


class FakeCrossEncoder:
    def predict(self, pairs, **_):
        return [1.0 if "Section 302" in text else 0.0 for _, text in pairs]


def test_rerank_orders_candidates_by_the_cross_encoder(kb, monkeypatch):  # noqa: F811
    cfg, col, _, _ = kb
    monkeypatch.setattr(mod, "_cross_encoder", lambda name, device: FakeCrossEncoder())
    base = cfg.model_copy(update={"route_doc_types": False})
    lexical = open_lexical(base, col, EMB)

    on = mod.Retriever(base.model_copy(update={"rerank_model": "fake/reranker"}), col, EMB, lexical)
    hits = on.search("punishment for an offence", 3)
    assert hits[0].metadata["source"] == "ipc/Section_302.txt" and hits[0].score == 1.0

    off = mod.Retriever(base, col, EMB, lexical)
    assert all(h.score < 1.0 for h in off.search("punishment for an offence", 3))  # RRF scores: no rerank
