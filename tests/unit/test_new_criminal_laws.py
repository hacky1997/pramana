"""The deterministic parts of the new-criminal-laws connector: reading the correspondence table's IPC
cells, IL-TUR label keys, the one-to-one rule and the CrPC exclusion, and splitting an Act into
sections. (PDF layout parsing is checked against the real files when the connector runs: section
counts must equal the Acts'.)"""

from __future__ import annotations

from pathlib import Path

from evals.external import new_criminal_laws as m
from evals.schema import EvalItem, GoldPassage, load_dataset, write_dataset


def test_ipc_cells_expand_ranges_and_stop_at_text():
    assert m._ipc_tokens("230 to 232, 489A") == ["230", "231", "232", "489A"]
    assert m._ipc_tokens("376(1) & 376(2)") == ["376(1)", "376(2)"]
    assert m._ipc_tokens("233 / 234 / 489D") == ["233", "234", "489D"]
    assert m._ipc_tokens("171-I") == ["171I"]
    assert m._ipc_tokens("New") == []
    assert m._ipc_tokens("498A Explanat ion") == ["498A"]  # summary text running into the column


def test_iltur_label_keys():
    assert m.ipc_key("ipc/Section_376_2.txt") == "376(2)"
    assert m.ipc_key("ipc/Section_294_b.txt") == "294(b)"
    assert m.ipc_key("ipc/Section_120B.txt") == "120B"


def test_only_labels_mapped_to_exactly_one_bns_section_count():
    table = {"376": {64, 65}, "376(2)": {64}, "302": {103}, "323": {115}, "324": {118}, "326": {118}}
    assert m.bns_gold(["ipc/Section_376_2.txt"], table) == [64]  # the table names the sub-section
    assert m.bns_gold(["ipc/Section_376.txt"], table) is None  # several
    assert m.bns_gold(["ipc/Section_302.txt", "ipc/Section_143.txt"], table) is None  # one has no row
    assert m.bns_gold(["ipc/Section_324.txt", "ipc/Section_326.txt"], table) == [118]  # merged, once


def _item(qid: str, *sections: str) -> EvalItem:
    return EvalItem(
        id=f"iltur-lsi:{qid}", query="facts", kind="statute_id", passage_match="all", source="IL-TUR",
        source_id=qid, annotation_provenance="human:iltur-lsi-court-citations", group="iltur/lsi",
        gold_passages=[GoldPassage(source=f"ipc/Section_{s}.txt", match="document") for s in sections],
    )  # fmt: skip


def test_restated_cases_drop_crpc_labels_and_unmapped_ones(tmp_path: Path, monkeypatch):
    src, out, ids = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "ids.txt"
    write_dataset(src, [_item("a", "302"), _item("b", "302", "438"), _item("c", "376"), _item("d", "324", "326")])
    monkeypatch.setattr(m, "ILTUR", {src: (out, ids)})
    table = {"302": {103}, "438": {327}, "376": {64, 65}, "324": {118}, "326": {118}}

    report = m.restate_iltur(table)

    assert report["in.jsonl"] == {"kept": 2, "excluded_crpc_label": 1, "excluded_not_one_to_one": 1}
    items = {i.source_id: i for i in load_dataset(out)}
    assert [p.source for p in items["a"].gold_passages] == ["bns/Section_103.txt"]
    assert [p.source for p in items["d"].gold_passages] == ["bns/Section_118.txt"]
    assert items["a"].id == "iltur-lsi-bns:a" and items["a"].query == "facts"
    assert ids.read_text().split() == ["iltur-lsi-bns:a", "iltur-lsi-bns:d"]
    # each code's gold names the other code's section stating the same provision; never for CrPC labels
    assert items["d"].gold_passages[0].equivalent == ["ipc/Section_324.txt", "ipc/Section_326.txt"]
    ipc = {i.source_id: i for i in load_dataset(src)}
    assert [p.equivalent for p in ipc["b"].gold_passages] == [["bns/Section_103.txt"], []]
    assert [p.equivalent for p in ipc["c"].gold_passages] == [["bns/Section_64.txt", "bns/Section_65.txt"]]


def test_sections_are_found_in_order_and_headings_between_them_dropped():
    lines = [(t, None) for t in (
        "1. Short title.\u2014(1) This Act", "may be called X.", "2. Definitions.\u2014In this", "(a) “act” means",
        "3. is not a section start", "CHAPTER II", "OF PUNISHMENTS", "3. Punishments.\u2014The punishments",
    )]  # fmt: skip
    sections = m._split(lines)
    assert [n for n, _ in sections] == [1, 2, 3]
    first = ["2. Definitions.\u2014In this", "(a) “act” means", "3. is not a section start"]
    assert [t for t, _ in sections[1][1]] == first
    assert [t for t, _ in sections[2][1]] == ["3. Punishments.\u2014The punishments"]
