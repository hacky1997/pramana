"""Chunks carry their exact place in the source (start_char/end_char) and verbatim text."""

from __future__ import annotations

import itertools

import pytest

from legal_rag.ingest.chunking import CHUNKING_STRATEGIES, align_chunks, get_chunker
from tests.unit.fakes import EMB, make_settings

# Contract-like text: headings, numbered clauses, irregular spacing, blank lines, and the same
# boilerplate sentence repeated (as real agreements do), so the alignment must keep the order.
BOILER = "The Receiving Party shall keep all Confidential Information strictly confidential."
CONTRACT = "\n".join(
    [
        "MUTUAL NON-DISCLOSURE AGREEMENT",
        "",
        "ARTICLE I  DEFINITIONS",
        "1.1   \"Confidential Information\" means any information disclosed by either party.  " + BOILER,
        "",
        "",
        "Section 4.2 Term.\tThis Agreement remains in force for three (3) years.",
        *[f"{i}.{j} Clause {i}.{j} applies to deliverables of phase {i}. " + BOILER for i in range(5, 12)
          for j in range(1, 6)],
        "IN WITNESS WHEREOF the parties have signed this Agreement.",
    ]
)  # fmt: skip


@pytest.mark.parametrize("strategy", [s for s in CHUNKING_STRATEGIES if s not in {"sentence", "semantic"}])
def test_every_chunk_maps_to_the_verbatim_source_passage(strategy):
    chunks = get_chunker(strategy)(CONTRACT, 40, 8)
    spans = align_chunks(CONTRACT, chunks)
    assert len(spans) == len(chunks) and all(s is not None for s in spans)
    for chunk, (start, end) in zip(chunks, spans, strict=True):  # type: ignore[misc]
        assert CONTRACT[start:end].split() == chunk.split()  # same words, original whitespace
    starts = [s[0] for s in spans if s]
    assert starts == sorted(starts)  # repeated boilerplate is placed in document order


@pytest.mark.parametrize("strategy", ["sentence", "semantic"])
def test_sentence_based_strategies_align_where_they_keep_the_words(strategy):
    pytest.importorskip("nltk")
    try:
        chunks = get_chunker(strategy)(CONTRACT, 40, 8)
    except LookupError:
        pytest.skip("nltk sentence model not available offline")
    spans = align_chunks(CONTRACT, chunks)
    placed = [(c, s) for c, s in zip(chunks, spans, strict=True) if s]
    assert placed, "no chunk could be placed"
    assert all(CONTRACT[s[0] : s[1]].split() == c.split() for c, s in placed)


def test_overlapping_chunks_get_overlapping_spans():
    chunks = get_chunker("fixed")(CONTRACT, 30, 10)
    spans = align_chunks(CONTRACT, chunks)
    for (a0, a1), (b0, _) in itertools.pairwise(spans):  # type: ignore[misc]
        assert a0 < b0 < a1  # the next chunk starts inside the previous one


def test_text_whose_words_were_changed_is_not_placed():
    assert align_chunks("alpha beta gamma", ["alpha beta", "delta"]) == [(0, 10), None]
    assert align_chunks("", ["x"]) == [None]


def test_ingest_stores_offsets_verbatim_text_and_document_type(tmp_path, monkeypatch):
    import legal_rag.ingest.pipeline as ingest_mod
    from legal_rag.retrieval.store import open_collection, resolve_index

    monkeypatch.setattr(ingest_mod, "load_embedder", lambda *a, **k: EMB)
    corpus = tmp_path / "corpus"
    for rel in ("legalbench/cuad/acme.txt", "ipc/Section_420.txt", "notes/x.txt"):
        (corpus / rel).parent.mkdir(parents=True, exist_ok=True)
        (corpus / rel).write_text(CONTRACT, encoding="utf-8")
    cfg = make_settings(corpus_dir=corpus, vector_db_dir=tmp_path / "db", chroma_collection_name="off_t",
                        embedding_model=EMB.model_name, chunking_strategy="recursive", chunk_size=40,
                        chunk_overlap=8, ingest_write_batch=3)  # fmt: skip
    ingest_mod.run_ingest(cfg, show_table=False)
    name, fp = resolve_index(cfg)
    col = open_collection(cfg, EMB, name, fp)
    got = col.get(include=["documents", "metadatas"])
    n_per_file = len(get_chunker("recursive")(CONTRACT, 40, 8))
    assert len(got["ids"]) == 3 * n_per_file  # written in batches of 3, nothing lost
    types = {}
    for doc, meta in zip(got["documents"], got["metadatas"], strict=True):
        assert doc == CONTRACT[meta["start_char"] : meta["end_char"]]  # stored text is the source slice
        types[meta["source"]] = meta["doc_type"]
    assert types == {
        "legalbench/cuad/acme.txt": "contract", "ipc/Section_420.txt": "penal_code", "notes/x.txt": "notes"
    }  # fmt: skip


def test_doc_type_uses_the_longest_matching_prefix():
    from legal_rag.ingest.pipeline import doc_type_of

    rules = {"legalbench": "benchmark", "legalbench/maud": "merger_agreement"}
    assert doc_type_of("legalbench/maud/a.txt", rules) == "merger_agreement"
    assert doc_type_of("legalbench/cuad/a.txt", rules) == "benchmark"
    assert doc_type_of("legalbenchx/a.txt", rules) == "legalbenchx"  # a prefix is a folder, not a string
    assert doc_type_of("top.txt", rules) == ""


def test_identical_repeated_passages_get_their_own_offsets():
    para = "Each party shall bear its own costs and expenses in connection with this Agreement."
    text = f"{para}\n\n{para}\n\n{para}"
    spans = align_chunks(text, [para, para, para])
    assert spans == [(0, len(para)), (len(para) + 2, 2 * len(para) + 2), (2 * len(para) + 4, len(text))]


def test_a_chunk_out_of_order_is_still_placed():
    text = "alpha beta gamma delta epsilon"
    assert align_chunks(text, ["delta epsilon", "alpha beta"]) == [(17, 30), (0, 10)]
