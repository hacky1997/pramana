"""The scoped retriever, its rerank stage and its lexical sidecar (retrieval/retriever.py, retrieval/lexical.py)."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from legal_rag.retrieval import retriever as mod
from legal_rag.retrieval.lexical import LexicalIndex, fts_query, open_lexical, title_of
from legal_rag.retrieval.retriever import Explain, Retriever
from legal_rag.retrieval.search import RetrievedChunk, reciprocal_rank_fusion
from tests.unit.fakes import EMB, make_settings

# Two near-identical NDAs (as in a real contract corpus) and two statutes.
NDA = ("The Receiving Party shall hold Confidential Information in strict confidence and use it solely for the "
       "Purpose. Obligations survive termination for three years. ")  # fmt: skip
DOCS = {
    "legalbench/contractnli/Acme Corp NDA.txt": "Mutual NDA between Acme Corp and Beta LLC. " + NDA * 4,
    "legalbench/contractnli/Zeta Holdings NDA.txt": "Mutual NDA between Zeta Holdings and Omega Inc. " + NDA * 4,
    "ipc/Section_420.txt": "Section 420 of the Indian Penal Code. Cheating and dishonestly inducing delivery of "
    "property: whoever cheats shall be punished with imprisonment up to seven years and fine.",
    "ipc/Section_302.txt": "Section 302 of the Indian Penal Code. Punishment for murder: whoever commits murder "
    "shall be punished with death or imprisonment for life.",
}


@pytest.fixture()
def kb(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod
    from legal_rag.retrieval.store import open_collection, resolve_index

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    corpus = tmp_path / "kb"
    for rel, text in DOCS.items():
        (corpus / rel).parent.mkdir(parents=True, exist_ok=True)
        (corpus / rel).write_text(text, encoding="utf-8")
    cfg = make_settings(corpus_dir=corpus, vector_db_dir=tmp_path / "db", chroma_collection_name="kb_t",
                        embedding_model=EMB.model_name, chunk_size=32, chunk_overlap=0, retriever="scoped",
                        doc_route_margin=0.0, scope_docs=1)  # fmt: skip
    ingest_mod.run_ingest(cfg, show_table=False)
    name, fp = resolve_index(cfg)
    col = open_collection(cfg, EMB, name, fp)
    return cfg, col, corpus, ingest_mod


def test_fts_query_quotes_every_word_so_user_input_is_never_fts_syntax():
    q = fts_query('NEAR(cheat* "fraud") OR -x AND the Section 420', max_terms=10)
    assert q == '"near" OR "cheat" OR "fraud" OR "section" OR "420"'  # single letters carry no signal
    assert fts_query("the of and", max_terms=5) == ""


def test_titles_come_from_file_names():
    assert title_of("legalbench/maud/Leaf Group Ltd._Graham Holdings Company.txt") == (
        "Leaf Group Ltd. Graham Holdings Company"
    )


def _written(cfg, col) -> LexicalIndex:
    """The sidecar exactly as ingest left it (open_lexical would repair it, hiding a missed sync)."""
    from legal_rag.retrieval.lexical import sidecar_path

    return LexicalIndex(sidecar_path(cfg.vector_db_dir, col.name), head_chars=cfg.doc_head_chars,
                        max_terms=cfg.lexical_max_terms)  # fmt: skip


def test_ingest_builds_the_sidecar_and_keeps_it_in_step(kb):
    cfg, col, corpus, ingest_mod = kb
    lex = _written(cfg, col)
    assert lex.count() == col.count()
    cat = {d["source"]: d for d in lex.documents()}
    assert cat["ipc/Section_420.txt"]["doc_type"] == "penal_code" and cat["ipc/Section_420.txt"]["doc_hash"]
    assert {h.metadata["source"] for h in lex.search("cheating dishonestly", 5)} == {"ipc/Section_420.txt"}

    # Same number of chunks, different words: only an incremental sync can notice.
    (corpus / "ipc/Section_420.txt").write_text("Section 420. Forgery of a valuable security.", encoding="utf-8")
    ingest_mod.run_ingest(cfg, show_table=False)
    lex = _written(cfg, col)
    assert lex.count() == col.count()
    assert lex.search("cheating dishonestly", 5) == []  # the old text is gone
    assert {h.metadata["source"] for h in lex.search("forgery", 5)} == {"ipc/Section_420.txt"}

    # A removed file leaves the catalogue and the index - also when another file of the same size
    # arrives in the same run, so the chunk count alone can't tell anything changed.
    (corpus / "ipc/Section_302.txt").unlink()
    (corpus / "ipc/Section_34.txt").write_text("Section 34. Acts done by several persons in furtherance of common "
                                               "intention.", encoding="utf-8")  # fmt: skip
    ingest_mod.run_ingest(cfg, show_table=False)
    lex = _written(cfg, col)
    assert "ipc/Section_302.txt" not in {d["source"] for d in lex.documents()}
    assert lex.search("murder", 5) == [] and lex.count() == col.count()
    assert {h.metadata["source"] for h in lex.search("common intention", 5)} == {"ipc/Section_34.txt"}


def test_a_missing_out_of_step_or_old_sidecar_is_rebuilt(kb):
    cfg, col, _, _ = kb
    lex = open_lexical(cfg, col, EMB)
    path = lex.path
    lex.close()
    with sqlite3.connect(path) as db:  # out of step: a chunk row lost
        db.execute("DELETE FROM chunks WHERE rowid = (SELECT min(rowid) FROM chunks)")
    assert open_lexical(cfg, col, EMB).count() == col.count()
    path.unlink()  # an older layout: the catalogue table without its provenance column
    with sqlite3.connect(path) as db:
        db.executescript("CREATE TABLE docs(source TEXT PRIMARY KEY, doc_type TEXT, title TEXT, head TEXT, "
                         "chunks INTEGER, card BLOB); PRAGMA user_version = 0;")  # fmt: skip
    rebuilt = open_lexical(cfg, col, EMB)
    assert rebuilt.count() == col.count() and all("doc_hash" in d for d in rebuilt.documents())


def test_a_question_naming_one_of_two_lookalike_contracts_gets_that_contract(kb):
    cfg, col, _, _ = kb
    r = Retriever(cfg, col, EMB, open_lexical(cfg, col, EMB))
    hits = r.search("In the NDA between Zeta Holdings and Omega, how long do obligations survive?", 4)
    assert r.last_explain.resolved == ["legalbench/contractnli/Zeta Holdings NDA.txt"]
    assert hits[0].metadata["source"] == "legalbench/contractnli/Zeta Holdings NDA.txt"
    acme = r.search("In the NDA between Zeta Holdings and Omega, how long do obligations survive?", 4,
                    sources=["legalbench/contractnli/Acme Corp NDA.txt"])  # fmt: skip
    assert {h.metadata["source"] for h in acme} == {"legalbench/contractnli/Acme Corp NDA.txt"}  # explicit filter


def test_routing_restricts_to_a_clearly_closer_document_type_only(kb):
    cfg, col, _, _ = kb
    r = Retriever(cfg, col, EMB, open_lexical(cfg, col, EMB))
    hits = r.search("whoever commits murder is punished with imprisonment under the penal code", 4)
    assert r.last_explain.routed_type == "penal_code"
    assert {h.metadata["doc_type"] for h in hits} == {"penal_code"}
    strict = Retriever(cfg.model_copy(update={"doc_route_margin": 0.99}), col, EMB, r.lexical)
    strict.search("whoever commits murder is punished", 4)
    assert strict.last_explain.routed_type is None  # not clearly closer: nothing restricted


def test_route_picks_the_closest_type_centroid():
    cfg = make_settings(doc_route_margin=0.1)
    lex = LexicalIndex(None, head_chars=100, max_terms=8)
    lex.cards = lambda: (["a", "b", "c"], ["contract", "contract", "statute"],  # type: ignore[method-assign]
                         np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32))  # fmt: skip
    r = Retriever(cfg, None, EMB, lex)
    ex = Explain()
    assert r._route(np.array([0.2, 0.98]), ex) == ["statute"] and ex.type_margin and ex.type_margin > 0.1
    assert r._route(np.array([0.7, 0.7]), Explain()) is None  # equidistant: no route


def test_rrf_rewards_agreement_between_lists():
    a = [RetrievedChunk(id=x, text=x, score=0.0, metadata={}) for x in ("p", "q", "r")]
    b = [RetrievedChunk(id=x, text=x, score=0.0, metadata={}) for x in ("r", "q", "s")]
    fused = reciprocal_rank_fusion([a, b], k=60)
    # r: 1/61 + 1/63, q: 2/62 (just below), p: 1/61, s: 1/63 - found by both lists beats ranked first once.
    assert [c.id for c in fused] == ["r", "q", "p", "s"] and fused[0].rank == 1


def test_legacy_mode_is_the_prototype_retrieval(kb):
    from legal_rag.retrieval.search import hybrid_retrieve

    cfg, col, _, _ = kb
    legacy = cfg.model_copy(update={"retriever": "legacy"})
    r = Retriever(legacy, col, EMB, None)
    q = "how long do obligations survive termination"
    want = hybrid_retrieve(q, col, EMB, top_k=3, alpha=legacy.hybrid_alpha, exact_boost=legacy.exact_ref_boost,
                           candidates=legacy.candidate_pool(3))  # fmt: skip
    assert [c.id for c in r.search(q, 3)] == [c.id for c in want]


def test_agent_tools_scope_to_a_document_and_find_provisions_by_full_text(kb):
    from legal_rag.agent.tools import ToolBox

    cfg, col, _, _ = kb
    tb = ToolBox(cfg, Retriever(cfg, col, EMB, open_lexical(cfg, col, EMB)))
    res = tb.run(
        "search_corpus", {"query": "obligations survive", "document": "legalbench/contractnli/Acme Corp NDA.txt"}, []
    )
    assert res.n_results and all(c.metadata["source"].endswith("Acme Corp NDA.txt") for c in res.pool)
    prov = tb.run("lookup_provision", {"number": "420", "kind": "section"}, [])
    assert prov.n_results and {c.metadata["source"] for c in prov.pool} == {"ipc/Section_420.txt"}


def test_a_changed_doc_head_chars_rebuilds_the_stored_heads(kb, monkeypatch):
    """Document heads and cards are stored in the sidecar: a new DOC_HEAD_CHARS must take effect."""
    cfg, col, _, _ = kb
    lex = open_lexical(cfg, col, EMB)
    assert lex.built_head_chars() == cfg.doc_head_chars
    lex.close()
    small = cfg.model_copy(update={"doc_head_chars": 100})
    again = open_lexical(small, col, EMB)
    assert again.built_head_chars() == 100
    with sqlite3.connect(again.path) as db:
        assert max(len(h) for (h,) in db.execute("SELECT head FROM docs")) <= 100


def test_the_sidecar_ingest_wrote_is_not_rebuilt_on_open(kb, monkeypatch):
    cfg, col, _, _ = kb
    _written(cfg, col).close()
    monkeypatch.setattr(LexicalIndex, "rebuild", lambda *a, **k: pytest.fail("rebuilt an up-to-date sidecar"))
    assert open_lexical(cfg, col, EMB).count() == col.count()


# ── The optional cross-encoder rerank stage ──


class FakeCrossEncoder:
    def predict(self, pairs, **_):
        return [1.0 if "Section 302" in text else 0.0 for _, text in pairs]


def test_rerank_orders_candidates_by_the_cross_encoder(kb, monkeypatch):
    cfg, col, _, _ = kb
    monkeypatch.setattr(mod, "_cross_encoder", lambda name, device: FakeCrossEncoder())
    base = cfg.model_copy(update={"route_doc_types": False})
    lexical = open_lexical(base, col, EMB)

    on = mod.Retriever(base.model_copy(update={"rerank_model": "fake/reranker"}), col, EMB, lexical)
    hits = on.search("punishment for an offence", 3)
    assert hits[0].metadata["source"] == "ipc/Section_302.txt" and hits[0].score == 1.0

    off = mod.Retriever(base, col, EMB, lexical)
    assert all(h.score < 1.0 for h in off.search("punishment for an offence", 3))  # RRF scores: no rerank


# ── statute classifier (retrieval/statutes.py) ───────────────────────────────
# Real court cases from IL-TUR's train split (the facts as the judgments state them, labelled with
# the sections the court cited), read from the local Hugging Face cache: no network, nothing
# committed. Two distinct offences with many single-label cases: Section 302 (murder) and
# Section 376 (rape). The first 30 of each train the model; the next 10 of each are held out.
SECTIONS = ("Section 302", "Section 376")
SECTION_DOCS = [["ipc/Section_302.txt"], ["ipc/Section_376.txt"]]


@pytest.fixture(scope="module")
def iltur_cases():
    import json

    pq = pytest.importorskip("pyarrow.parquet")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from evals.external.iltur_lsi import REPO

    try:
        path = hf_hub_download(REPO, "lsi/train-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("IL-TUR train split not in the local cache (python -m evals.external.iltur_lsi downloads it)")
    table = pq.read_table(path, columns=["text", "labels"])
    names = json.loads(pq.read_schema(path).metadata[b"huggingface"])["info"]["features"]["labels"][0]["names"]
    wanted = [names.index(s) for s in SECTIONS]
    by_label: dict[int, list[str]] = {0: [], 1: []}
    for text, labels in zip(table.column("text").to_pylist(), table.column("labels").to_pylist(), strict=True):
        if len(labels) == 1 and labels[0] in wanted and len(by_label[wanted.index(labels[0])]) < 40:
            by_label[wanted.index(labels[0])].append(" ".join(text))
    train = [(t, y) for y in (0, 1) for t in by_label[y][:30]]
    held_out = [(t, y) for y in (0, 1) for t in by_label[y][30:40]]
    return train, held_out


@pytest.fixture(scope="module")
def classifier(iltur_cases, tmp_path_factory):
    from legal_rag.retrieval import statutes

    train, _ = iltur_cases
    path = tmp_path_factory.mktemp("clf") / "statutes.joblib"
    statutes.save(statutes.train([t for t, _ in train], [[y] for _, y in train], SECTION_DOCS, c=4.0), path)
    return path


def test_the_classifier_ranks_the_section_the_court_cited_on_unseen_cases(iltur_cases, classifier):
    from legal_rag.retrieval.statutes import load

    _, held_out = iltur_cases
    clf = load(classifier)
    right = sum(clf.predict(text, 1).sources == SECTION_DOCS[y] for text, y in held_out)
    assert right >= 16, f"{right}/20 held-out cases ranked the cited section first"
    assert load(classifier) is clf  # loaded once per file version


def test_a_sure_classifier_adds_its_sections_and_an_unsure_one_adds_nothing(kb, iltur_cases, classifier):
    cfg, col, _, _ = kb
    facts = next(text for text, y in iltur_cases[1] if y == 0)  # a held-out murder case
    on = cfg.model_copy(update={"statute_classifier": True, "statute_classifier_path": classifier,
                                "statute_min_probability": 0.5, "statute_sections": 1})  # fmt: skip
    r = Retriever(on, col, EMB, open_lexical(on, col, EMB))
    hits = r.search(facts, 10)  # fused with the other lists: whether it ranks high enough is measured, not tested
    assert r.last_explain.lists["statutes"] == 1 and r.last_explain.statute_probability > 0.5
    assert "ipc/Section_302.txt" in {h.metadata["source"] for h in hits}

    def rank_of_302(cfg_):
        r_ = Retriever(cfg_, col, EMB, open_lexical(cfg_, col, EMB))
        got = [h.metadata["source"] for h in r_.search(facts, 20)]
        return got.index("ipc/Section_302.txt")

    scoped = on.model_copy(update={"statute_scope": True})  # the predicted statutes are searched within too
    assert rank_of_302(scoped) <= rank_of_302(on)

    unsure = on.model_copy(update={"statute_min_probability": 1.0})
    r = Retriever(unsure, col, EMB, open_lexical(unsure, col, EMB))
    r.search(facts, 4)
    assert r.last_explain.lists["statutes"] == 0

    off = cfg  # the default: the classifier is not consulted at all
    r = Retriever(off, col, EMB, open_lexical(off, col, EMB))
    r.search(facts, 4)
    assert "statutes" not in r.last_explain.lists and r.last_explain.statute_probability is None


def test_first_chunks_follow_the_order_asked_and_skip_unknown_documents(kb):
    cfg, col, _, _ = kb
    lex = open_lexical(cfg, col, EMB)
    got = lex.first_chunks(["ipc/Section_302.txt", "ipc/missing.txt", "ipc/Section_420.txt"])
    assert [h.metadata["source"] for h in got] == ["ipc/Section_302.txt", "ipc/Section_420.txt"]
    assert got[0].text.startswith("Section 302")
