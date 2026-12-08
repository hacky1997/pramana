"""
The new criminal laws (in force from 1 July 2024) in the knowledge base, and IL-TUR's statute
identification task restated in them.

    uv run python -m evals.external.new_criminal_laws

Sources: downloaded by hand (India Code's CDN refuses scripted clients) into data/external/bns/,
checked here by sha256; nothing from them is committed:

* BNS, Act 45 of 2023: India Code, consolidated text "as on the 6th October, 2025".
* BNSS, Act 46 of 2023: Gazette of India Extraordinary, 25 December 2023 (CG-DL-E-25122023-250884).
* BSA, Act 47 of 2023: Gazette of India Extraordinary, 25 December 2023 (CG-DL-E-25122023-250882).
* IPC -> BNS correspondence table: "Correspondence table and comparison summary of the BNS to the
  IPC", A. K. Yadav, IPS, Director, Central Academy for Police Training, Bhopal (BPR&D); the copy
  hosted by Kerala Prisons. Written by a person, not an LLM (AGENTS.md §9).

Each section becomes a document (data/kb/{bns,bnss,bsa}/Section_<n>.txt), as the IPC sections are.
Schedules are not included.

Run after evals.external.iltur_lsi: it also records on the IPC datasets, in place, each label's BNS
counterpart (``equivalent``).

IL-TUR restated: a case keeps its court-cited IPC sections as labels only if every one of them maps
to exactly one BNS section in the table, and none is one of the CrPC sections IL-TUR mislabels as IPC
(CRPC_LABELS); every other case is excluded and counted. The facts (the
query) are unchanged. Offences committed before 1 July 2024 are still tried under the IPC (BNS
s. 358(2)), so this asks a different question of the same facts: which provisions of the law now in
force do they engage.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.schema import EvalItem, GoldPassage, load_dataset, write_dataset

RAW = Path("data/external/bns")
KB = Path("data/kb")
FILES = {  # role: (file name, sha256)
    "bns": ("BNS 2023.pdf", "ff92dcc72778944011807644b6033b1140ddbe6d7e9f82ac32fd419dae03aa86"),
    "bnss": ("250884.pdf", "5e60e2afe30d0fe7eca4f8126301146b76c86a444e690581f81eb564843517fe"),
    "bsa": ("250882.pdf", "31ee68ea57b5303bf6697b5d8cb2004b9eb9180d7e9cbcbbdbf5bccab7cda5c1"),
    "table": ("comparison_summary_BNS_to_IPC.pdf", "3ad875b6162deb9d6a722244c537b1ffa72ee20e025f08a32d272f2612cf9a25"),
}
NAMES = {
    "bns": "the Bharatiya Nyaya Sanhita, 2023",
    "bnss": "the Bharatiya Nagarik Suraksha Sanhita, 2023",
    "bsa": "the Bharatiya Sakshya Adhiniyam, 2023",
}
SECTIONS = {"bns": 358, "bnss": 531, "bsa": 170}  # the Acts' section counts

ILTUR = {  # IL-TUR dataset (built by evals.external.iltur_lsi) -> restated dataset, ids
    Path("evals/datasets/external/iltur_lsi_test.jsonl"): (
        Path("evals/datasets/external/iltur_lsi_bns_test.jsonl"), Path("evals/datasets/iltur_lsi_bns_test_ids.txt")),
    Path("evals/datasets/external/iltur_lsi_dev.jsonl"): (
        Path("evals/datasets/external/iltur_lsi_bns_dev.jsonl"), Path("evals/datasets/iltur_lsi_bns_dev_ids.txt")),
}  # fmt: skip
# court-cited IPC sections (human), carried to the BNS by the correspondence table (human), deterministically
PROVENANCE = "derived:iltur-lsi-court-citations-via-capt-bhopal-ipc-bns-table"
# IL-TUR masks the Act in its case text ("under <SECTION> of the <ACT>") and labels these numbers as
# IPC sections, but in its cases they are Code of Criminal Procedure sections: 438 (anticipatory
# bail; 13 of 14 cases say so, none mentions mischief by fire), 482 (quashing, 7 of 10), 437 (bail,
# 5 of 6), 200 (complaint, 3 of 3), 161/164 (statements; IPC 161 and 164 were repealed in 1988),
# 13 (repealed in 1950). Restated as BNS they would be wrong gold, so cases citing them are dropped.
CRPC_LABELS = frozenset({"13", "161", "164", "200", "437", "438", "482"})


@dataclass(frozen=True)
class Section:
    number: int
    title: str
    text: str


def _checked(role: str, raw: Path = RAW) -> Path:
    name, sha = FILES[role]
    path = raw / name
    if not path.is_file():
        raise SystemExit(f"missing {path}, see the module docstring for the source")
    if (got := hashlib.sha256(path.read_bytes()).hexdigest()) != sha:
        raise SystemExit(f"{path}: sha256 {got} is not the verified file {sha}")
    return path


def _lines(path: Path) -> list[tuple[int, float, float, float, float, str]]:
    """Every text line as (page, y1, x0, x1, font size, text), in reading order."""
    from collections import Counter

    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LAParams, LTChar, LTFigure, LTTextBox, LTTextLine

    def boxes(elements: Any) -> Any:  # text inside figures too (the Gazette's first page is one)
        for e in elements:
            if isinstance(e, LTTextBox):
                yield e
            elif isinstance(e, LTFigure):
                yield from boxes(e)

    out = []
    for pno, page in enumerate(extract_pages(str(path), laparams=LAParams(all_texts=True))):
        for box in boxes(page):
            for ln in box:
                text = " ".join(ln.get_text().split()) if isinstance(ln, LTTextLine) else ""
                if text:
                    sizes = Counter(round(c.size) for c in ln if isinstance(c, LTChar))
                    out.append((pno, ln.y1, ln.x0, ln.x1, sizes.most_common(1)[0][0] if sizes else 0, text))
    return sorted(out, key=lambda r: (r[0], -r[1], r[2]))


def _split(lines: list[tuple[str, Any]]) -> list[tuple[int, list[tuple[str, Any]]]]:
    """Group body lines (text, position) into sections by finding "1.", "2.", ... in order at the
    start of a line. A chapter (or part) heading and its title, between two sections, belong to
    neither."""
    sections: list[tuple[int, list[tuple[str, Any]]]] = []
    heading = False
    for line in lines:
        n = len(sections) + 1
        if re.match(rf"{n}\.\s*[\u2014–-]*\s*[(“\"A-Z]", line[0]):
            sections.append((n, [line]))
            heading = False
        elif re.fullmatch(r"(CHAPTER|PART) [IVXL]+", line[0]):
            heading = True
        elif sections and not heading:
            sections[-1][1].append(line)
    return sections


def bns_sections(path: Path) -> list[Section]:
    """India Code layout: body text 11 pt, footnotes 9 pt, "103. Punishment for murder.-(1) ..."."""
    rows = _lines(path)
    begin = next(i for i, r in enumerate(rows) if r[5].startswith("BE it enacted"))
    end = next(i for i, r in enumerate(rows) if r[5] == "STATEMENT OF OBJECTS AND REASONS")  # the Bill's, appended
    # 11 pt body; drops 9 pt footnotes, 12 pt headings and the page numbers at the foot
    body = [(r[5], r) for r in rows[begin + 1 : end] if 10 <= r[4] < 12 and not (r[1] < 70 and r[5].isdigit())]
    out = []
    for n, lines in _split(body):
        text = "\n".join(t for t, _ in lines)
        head = re.match(rf"{n}\.\s*[\u2014–-]*\s*(.+?)\.?\s*[\u2014–]{{1,2}}", text, re.S)
        out.append(Section(n, " ".join(head.group(1).split()) if head else "", text))
    return out


def gazette_sections(path: Path) -> list[Section]:
    """Gazette layout: body lines start between x=110 and x=485; each section's title is a marginal note
    level with its first line; Act citations ("2 of 1974.") also sit in the margin."""
    rows = _lines(path)
    begin = next(i for i, r in enumerate(rows) if r[5].startswith("BE it enacted"))
    body, margin = [], []
    for r in rows[begin + 1 :]:
        page, y, x0, _, _, text = r
        if re.fullmatch(r"THE (FIRST )?SCHEDULE", text):
            break
        if x0 < 110 or x0 >= 485:  # body lines start at x>=118; notes at x~55 or x>=485
            if not re.fullmatch(r"\d+ of \d{4}\.?", text):
                margin.append(r)
        elif y <= 770 and not set(text) <= set("_ "):  # above: running header, page number
            body.append(r)
    out = []
    for n, lines in _split([(r[5], r) for r in body]):
        page, y = lines[0][1][0], lines[0][1][1]
        # the marginal note: level with the section's first line, running down while the lines are
        # no more than one line apart
        note: list[str] = []
        last = y
        for m in margin:
            if m[0] != page or m[1] > y + 8:
                continue
            if (not note and y - m[1] > 8) or (note and last - m[1] > 14):
                break
            note.append(m[5])
            last = m[1]
            if m[5].endswith("."):  # a note ends with a full stop; the next one may follow closely
                break
        out.append(Section(n, " ".join(note).rstrip(".").replace("- ", "-"), "\n".join(t for t, _ in lines)))
    return out


def correspondence(path: Path) -> dict[str, set[int]]:
    """IPC provision -> BNS sections, from the table's four columns (BNS | subject | IPC | summary).
    Keys are the IPC tokens as printed ("376(2)", "120B") and their section number ("376")."""
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTChar, LTTextBox, LTTextLine

    cols = ((0, 100, "bns"), (100, 300, "subject"), (300, 345, "ipc"), (345, 1e9, "summary"))
    segs = []
    for pno, page in enumerate(extract_pages(str(path))):
        for box in page:
            for ln in box if isinstance(box, LTTextBox) else ():
                if not isinstance(ln, LTTextLine):
                    continue
                by_col: dict[str, list[Any]] = defaultdict(list)
                for ch in ln:
                    if isinstance(ch, LTChar):
                        by_col[next(n for lo, hi, n in cols if lo <= ch.x0 < hi)].append(ch)
                for col, chars in by_col.items():
                    text, last = "", None
                    for ch in chars:
                        text += (" " if last is not None and ch.x0 - last > 1.5 else "") + ch.get_text()
                        last = ch.x1
                    anchor = col == "bns" and bool(re.match(r"\d", text.strip()))
                    # a cell printed slightly above its row's BNS number still belongs to that row
                    segs.append((pno, -(ln.y1 if anchor else ln.y1 - 3.5), col, " ".join(text.split()), anchor))
    rows: list[dict[str, Any]] = []
    for _, _, col, text, anchor in sorted(segs):
        if anchor:
            rows.append({"bns": int(re.match(r"\d+", text).group()), "ipc": []})  # type: ignore[union-attr]
        elif rows and col == "ipc":
            rows[-1]["ipc"].append(text)
    out: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        for token in _ipc_tokens(" ".join(row["ipc"])):
            out[token].add(row["bns"])
            out[re.match(r"\d+[A-Z]*", token).group()].add(row["bns"])  # type: ignore[union-attr]
    return dict(out)


def _ipc_tokens(cell: str) -> list[str]:
    """'230 to 232, 489A' -> ['230', '231', '232', '489A']; stops at the first word that is not a
    provision ('New', '-', summary text that runs into the column)."""
    cell = re.sub(r"\s*\(\s*", "(", cell.replace("171-I", "171I"))
    words = cell.replace(",", " ").replace("&", " ").replace("/", " ").split()
    out: list[str] = []
    expand = False
    for w in words:
        if w == "and":
            continue
        if w == "to":
            expand = True
            continue
        if not re.fullmatch(r"\d+[A-Z]*(\(\w+\))*", w):
            break
        if expand and out and out[-1].isdigit() and w.isdigit():
            out += [str(k) for k in range(int(out[-1]) + 1, int(w) + 1)]
        else:
            out.append(w)
        expand = False
    return out


def ipc_key(source: str) -> str:
    """'ipc/Section_376_2.txt' -> '376(2)' (IL-TUR's 'Section 376(2)')."""
    number, *subs = Path(source).stem.removeprefix("Section_").split("_")
    return number + "".join(f"({s})" for s in subs)


def bns_gold(ipc_sources: list[str], table: dict[str, set[int]]) -> list[int] | None:
    """BNS sections for a case's IPC labels, or None if any label is not mapped to exactly one."""
    out = set()
    for source in ipc_sources:
        key = ipc_key(source)
        bns = table.get(key) or table.get(re.match(r"\d+[A-Z]*", key).group(), set())  # type: ignore[union-attr]
        if len(bns) != 1:
            return None
        out |= bns
    return sorted(out)


def install(kb: Path = KB, raw: Path = RAW) -> dict[str, int]:
    counts = {}
    for role in SECTIONS:
        path = _checked(role, raw)
        sections = bns_sections(path) if role == "bns" else gazette_sections(path)
        if [s.number for s in sections] != list(range(1, SECTIONS[role] + 1)):
            raise SystemExit(f"{path}: parsed {len(sections)} sections, the Act has {SECTIONS[role]}")
        (kb / role).mkdir(parents=True, exist_ok=True)
        for s in sections:
            title = f" \u2014 {s.title}" if s.title else ""
            text = f"Section {s.number} of {NAMES[role]}{title}\n\n{s.text}\n"
            (kb / role / f"Section_{s.number}.txt").write_text(text, encoding="utf-8")
        counts[role] = len(sections)
    return counts


def bns_of(source: str, table: dict[str, set[int]]) -> set[int]:
    """The BNS sections an IL-TUR IPC label corresponds to (none for the CrPC labels)."""
    key = ipc_key(source)
    if key in CRPC_LABELS:
        return set()
    return table.get(key) or table.get(re.match(r"\d+[A-Z]*", key).group(), set())  # type: ignore[union-attr]


def restate_iltur(table: dict[str, set[int]]) -> dict[str, dict[str, int]]:
    """Writes the BNS datasets, and records on both the IPC and the BNS gold the other code's
    section(s) stating the same provision (``GoldPassage.equivalent``, for the recall_eq metrics)."""
    report = {}
    for src, (dataset, ids) in ILTUR.items():
        ipc_items, items, crpc, unmapped = [], [], 0, 0
        for item in load_dataset(src):
            sources = [p.source for p in item.gold_passages]
            ipc_items.append(EvalItem.model_validate({**item.model_dump(), "gold_passages": [
                {**p.model_dump(), "equivalent": [f"bns/Section_{n}.txt" for n in sorted(bns_of(p.source, table))]}
                for p in item.gold_passages]}))  # fmt: skip
            if any(ipc_key(s) in CRPC_LABELS for s in sources):
                crpc += 1
                continue
            gold = bns_gold(sources, table)
            if gold is None:
                unmapped += 1
                continue
            items.append(EvalItem.model_validate({**item.model_dump(),
                "id": item.id.replace("iltur-lsi", "iltur-lsi-bns", 1),
                "gold_passages": [GoldPassage(source=f"bns/Section_{n}.txt", match="document",
                                              equivalent=sorted(s for s in sources if n in bns_of(s, table)))
                                  for n in gold],
                "annotation_provenance": PROVENANCE, "group": "iltur/lsi-bns",
            }))  # fmt: skip
        write_dataset(src, ipc_items)  # same items, now with their BNS equivalents
        write_dataset(dataset, items)
        ids.write_text("\n".join(i.id for i in items) + "\n", encoding="utf-8")
        report[src.name] = {"kept": len(items), "excluded_crpc_label": crpc, "excluded_not_one_to_one": unmapped}
    return report


def main() -> None:
    print(install())
    table = correspondence(_checked("table"))
    print(json.dumps(restate_iltur(table), indent=1))


if __name__ == "__main__":
    main()
