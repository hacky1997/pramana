"""Span-level ground truth (LegalBench-RAG): schema, character precision/recall, the converter."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from evals.metrics import Ranked, retrieval_scores, span_scores
from evals.schema import EvalItem, GoldPassage


def _item(spans: dict[str, list[tuple[int, int]]]) -> EvalItem:
    return EvalItem(
        id="lb1", query="Consider the NDA between A and B; is there a non-compete?", kind="span_retrieval",
        gold_passages=[GoldPassage(source=s, match="span", spans=sp) for s, sp in spans.items()],
        passage_match="all", source="t", source_id="lb1", annotation_provenance="human:test", group="legalbench/cuad",
    )  # fmt: skip


def test_schema_checks_spans():
    with pytest.raises(ValueError, match="at least one span"):
        GoldPassage(source="a", match="span")
    with pytest.raises(ValueError, match="start < end"):
        GoldPassage(source="a", match="span", spans=[(10, 10)])
    with pytest.raises(ValueError, match="only span-matched"):
        GoldPassage(source="a", match="document", spans=[(0, 5)])
    with pytest.raises(ValueError, match="must not carry quotes"):
        GoldPassage(source="a", match="span", spans=[(0, 5)], quotes=["a distinctive quote here"])


def test_character_precision_and_recall_by_hand():
    item = _item({"d.txt": [(100, 200)]})  # 100 gold characters
    ranked = [
        Ranked("other.txt", "x" * 100, 100, 200),  # same offsets, wrong document: covers nothing
        Ranked("d.txt", "x" * 100, 150, 250),  # covers 50 gold chars of its 100
        Ranked("d.txt", "x" * 100, 0, 100),  # adjacent, covers nothing
    ]
    s = span_scores(item, ranked, ks=(1, 2, 3))
    assert s["char_recall@1"] == 0.0 and s["doc_hit@1"] == 0.0
    assert s["char_recall@2"] == pytest.approx(0.5) and s["char_precision@2"] == pytest.approx(50 / 200)
    assert s["doc_hit@2"] == 1.0
    assert s["char_precision@3"] == pytest.approx(50 / 300)


def test_overlapping_chunks_do_not_count_gold_twice():
    item = _item({"d.txt": [(0, 100)]})
    ranked = [Ranked("d.txt", "", 0, 80), Ranked("d.txt", "", 40, 120)]  # chunks overlap on 40..80
    s = span_scores(item, ranked, ks=(2,))
    assert s["char_recall@2"] == pytest.approx(1.0)  # not 1.4, as summing over pairs would give
    assert s["char_precision@2"] == pytest.approx(100 / 120)


def test_a_span_across_a_chunk_boundary_is_covered_by_both_chunks():
    item = _item({"d.txt": [(90, 130)]})
    first = [Ranked("d.txt", "", 0, 100)]
    both = [Ranked("d.txt", "", 0, 100), Ranked("d.txt", "", 100, 200)]
    assert span_scores(item, first, ks=(1,))["char_recall@1"] == pytest.approx(10 / 40)
    assert span_scores(item, both, ks=(2,))["char_recall@2"] == pytest.approx(1.0)
    assert retrieval_scores(item, both)["hit@1"] == 1.0  # overlap of any gold character is a hit


def test_chunks_without_offsets_cover_nothing_but_cost_precision():
    item = _item({"d.txt": [(0, 10)]})
    s = span_scores(item, [Ranked("d.txt", "x" * 30), Ranked("d.txt", "", 0, 10)], ks=(2,))
    assert s["char_recall@2"] == 1.0 and s["char_precision@2"] == pytest.approx(10 / 40)


def test_run_retrieval_reports_by_group_and_macro_average():
    from evals.run import _summarise, run_retrieval

    a = _item({"d.txt": [(0, 10)]})
    b = _item({"e.txt": [(0, 10)]}).model_copy(update={"id": "lb2", "group": "legalbench/maud"})
    c = _item({"e.txt": [(0, 10)]}).model_copy(update={"id": "lb3", "group": "legalbench/maud"})
    rows = run_retrieval([a, b, c], lambda q: [Ranked("d.txt", "", 0, 10)])
    assert rows[0]["char_recall@1"] == 1.0 and rows[1]["char_recall@1"] == 0.0
    summary = _summarise(rows, ["char_recall@1"])
    assert summary["by_group"]["legalbench/cuad"]["char_recall@1"] == 1.0
    assert summary["overall"]["char_recall@1"] == pytest.approx(1 / 3, abs=1e-4)  # per item (rounded to 4 places)
    assert summary["macro_over_groups"]["char_recall@1"] == pytest.approx(0.5, abs=1e-4)  # per source


def test_run_full_scores_grounding_against_gold_spans():
    from evals.run import run_full

    item = _item({"legalbench/cuad/acme.txt": [(100, 200)]})
    chunk = lambda src, s, e: NS(metadata={"source": src, "start_char": s, "end_char": e}, text="x" * (e - s))  # noqa: E731
    final = {
        "generation": "Yes [1].", "verdict": "supported", "path": "agent",
        "citations": [{"n": 1, "source": "legalbench/cuad/acme.txt"}, {"n": 2, "source": "legalbench/cuad/zeta.txt"}],
        "evidence": [chunk("legalbench/cuad/acme.txt", 100, 200), chunk("legalbench/cuad/zeta.txt", 0, 100)],
        "usage": {"llm_calls": 4, "prompt_tokens": 900, "completion_tokens": 60,
                  "by_model": {"cerebras:m": {"prompt_tokens": 900, "completion_tokens": 60}}},
        "budget_note": "", "llm_provider": "cerebras",
    }  # fmt: skip
    (row,) = run_full([item], lambda q: final, sleep=0)
    assert row["evidence_char_recall"] == 1.0 and row["evidence_doc_hit"] == 1.0
    assert row["cited_char_recall"] == 1.0 and row["cited_char_precision"] == pytest.approx(0.5)
    assert row["cited_wrong_document"] == 1.0  # one citation points into another contract
    assert row["prompt_tokens"] == 900 and row["tokens_by_model"] == {"cerebras:m": 960}


# ─── the LegalBench-RAG converter, on a fixture in the archive's real schema ───


@pytest.fixture()
def archive_root(tmp_path):
    root = tmp_path / "extracted"
    (root / "corpus" / "cuad").mkdir(parents=True)
    (root / "benchmarks").mkdir()
    text = "PREAMBLE. " * 5 + "The Distributor shall not compete with the Company." + " TAIL." * 5
    (root / "corpus" / "cuad" / "acme.txt").write_text(text, encoding="utf-8")
    s = text.index("The Distributor")
    e = s + len("The Distributor shall not compete with the Company.")
    good = {"file_path": "cuad/acme.txt", "span": [s, e], "answer": text[s:e]}
    tests = [
        {"query": "Consider the Distribution Agreement of Acme; is there a non-compete?", "snippets": [good]},
        {"query": "same question, duplicated", "snippets": [good]},
        {"query": "same question, duplicated", "snippets": [good]},
        {"query": "a span that does not match its text", "snippets": [{**good, "span": [s + 1, e]}]},
        {"query": "a file that is missing", "snippets": [{**good, "file_path": "cuad/nope.txt"}]},
    ]
    (root / "benchmarks" / "cuad.json").write_text(json.dumps({"tests": tests}), encoding="utf-8")
    return root, s, e


def test_converter_keeps_verified_spans_only(archive_root):
    from evals.external.legalbench_rag import convert

    root, s, e = archive_root
    items, stats = convert(root, "cuad")
    assert stats == {"tests": 5, "kept": 2, "bad_span": 1, "missing_file": 1, "duplicate": 1}
    first = items[0]
    assert first.kind == "span_retrieval" and first.group == "legalbench/cuad"
    assert first.gold_passages[0].source == "legalbench/cuad/acme.txt"  # corpus-relative in the KB
    assert first.gold_passages[0].spans == [(s, e)]
    assert first.annotation_provenance == "human:legalbench-rag-cuad-annotations"


def test_sampling_is_stratified_and_reproducible(archive_root):
    from evals.external.legalbench_rag import sample

    items = [
        _item({"d.txt": [(0, 5)]}).model_copy(update={"id": f"{g}:{i}", "group": g})
        for g in ("legalbench/cuad", "legalbench/maud") for i in range(10)
    ]  # fmt: skip
    a, b = sample(items, 3), sample(list(reversed(items)), 3)
    assert a == b and len(a) == 6
    assert sum(x.startswith("legalbench/cuad") for x in a) == 3


def test_archive_checksum_is_enforced(tmp_path):
    from evals.external import legalbench_rag

    (tmp_path / "LegalBench-RAG.zip").write_bytes(b"not the archive")
    with pytest.raises(SystemExit, match="not the verified archive"):
        legalbench_rag.fetch(tmp_path)


def test_answers_on_licensed_datasets_stay_out_of_committed_results():
    from evals.run import redact_answers

    rows = [{"id": "a", "answer": "The Distributor shall not compete [1]."}, {"id": "b", "verdict": "x"}]
    assert redact_answers([dict(r) for r in rows], "evals/datasets/derived.jsonl") == {}
    out = [dict(r) for r in rows]
    answers = redact_answers(out, "evals/datasets/external/legalbench_rag.jsonl")
    assert answers == {"a": "The Distributor shall not compete [1]."}
    assert "answer" not in out[0] and out[0]["answer_chars"] == 38 and out[1] == {"id": "b", "verdict": "x"}


def test_same_document_but_no_gold_characters_is_not_a_hit():
    item = _item({"d.txt": [(100, 200)]})
    assert retrieval_scores(item, [Ranked("d.txt", "", 0, 100), Ranked("d.txt", "", 200, 300)])["hit@3"] == 0.0
    assert retrieval_scores(item, [Ranked("d.txt", "no offsets")])["hit@3"] == 0.0


def test_report_shows_real_knowledge_base_tables(tmp_path, monkeypatch):
    from evals import report

    groups = {f"legalbench/{s}": {"char_recall@8": 0.5} for s in ("contractnli", "cuad", "maud", "privacy_qa")}
    span = {"meta": {"mode": "retrieval", "dataset": "evals/datasets/external/legalbench_rag.jsonl",
                     "settings": {"retriever": "scoped", "indexed_chunks": 9}},
            "summary": {"overall": {"latency_p50_s": 0.3}, "by_group": groups,
                        "macro_over_groups": {"doc_hit@1": 0.9, "doc_hit@8": 0.95, "char_recall@8": 0.5,
                                              "char_recall@64": 0.9, "char_precision@8": 0.031}}}  # fmt: skip
    e2e = {"meta": {"mode": "full", "dataset": "evals/datasets/external/legalbench_rag.jsonl",
                    "settings": {"llm_provider": "cerebras", "llm_model": "q"}},
           "summary": {"overall": {"n": 60, "evidence_doc_hit": 0.8, "evidence_char_recall": 0.4,
                                   "cited_wrong_document": 0.1, "answered": 0.9, "budget_stop": 0.2,
                                   "prompt_tokens": 18000, "llm_calls": 10, "latency_p50_s": 9,
                                   "latency_p95_s": 30}}}  # fmt: skip
    (tmp_path / "x-span.json").write_text(json.dumps(span))
    (tmp_path / "y-e2e.json").write_text(json.dumps(e2e))
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    text = report.build()
    assert "| `x-span` | scoped | 9 | 90% | 95% | 50% | 90% | 3.1% | 50% / 50% / 50% / 50% | 0.30s |" in text
    assert "| `y-e2e` | 60 | cerebras: q | – | – | 80% | 40% | 10% | 90% | 20% | 18.0k | 10.0 | 9.0s / 30.0s |" in text


def test_gate_catches_a_regression_in_span_metrics():
    from evals.gate import compare

    def run(recall8: float) -> dict:
        return {"meta": {"mode": "retrieval", "dataset_sha256": "d", "subset_sha256": "s", "valid": True,
                         "settings": {"retriever": "scoped"}},
                "summary": {"overall": {"hit@1": 0.9},
                            "macro_over_groups": {"doc_hit@1": 0.9, "doc_hit@8": 0.95, "char_recall@8": recall8,
                                                  "char_recall@64": 0.9}}}  # fmt: skip

    assert compare(run(0.50), run(0.50)) == []
    assert compare(run(0.49), run(0.50)) == []  # within the 0.02 noise allowance
    (failure,) = compare(run(0.45), run(0.50))
    assert failure.startswith("char_recall@8 (macro over sources): 0.5000 -> 0.4500")
    assert compare(run(0.495), run(0.50), tolerance=0.0)  # index promotion: no drop allowed


def test_resume_keeps_good_rows_and_reruns_only_provider_failures():
    from evals.run import resume_plan

    settings = {"llm_provider": "gemini", "llm_model": "m", "retriever": "hybrid", "embedding_model": "e",
                "collection": "c"}  # fmt: skip
    meta = {"git_sha": "abc", "src_tree": "t1", "dataset_sha256": "d", "subset_sha256": "s", "mode": "full",
            "git_dirty": False, "settings": settings}  # fmt: skip
    items = [_item({"d.txt": [(0, 5)]}).model_copy(update={"id": f"q{i}"}) for i in range(4)]
    prev = {"meta": dict(meta), "items": [{"id": "q0", "provider_error": False}, {"id": "q1", "provider_error": True},
                                          {"id": "q3", "provider_error": False}]}  # fmt: skip
    kept, todo = resume_plan(prev, meta, items)
    assert [r["id"] for r in kept] == ["q0", "q3"] and [i.id for i in todo] == ["q1", "q2"]
    for key, value in (("src_tree", "t2"), ("dataset_sha256", "x")):
        with pytest.raises(SystemExit, match=f"cannot resume: {key}"):
            resume_plan({**prev, "meta": {**prev["meta"], key: value}}, meta, items)
    with pytest.raises(SystemExit, match="setting llm_model"):
        resume_plan({**prev, "meta": {**prev["meta"], "settings": {**settings, "llm_model": "other"}}}, meta, items)
    with pytest.raises(SystemExit, match="dirty"):
        resume_plan(prev, {**meta, "git_dirty": True}, items)
