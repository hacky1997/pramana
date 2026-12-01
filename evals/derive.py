"""
Deterministic eval items derived from the corpus by fixed regex rules.

No model is involved, so these labels are reproducible ground truth for what
they cover - section lookups and case → provisions facts. They do NOT cover
reasoning, comparison or multi-hop questions; those need human annotation
(evals/annotate.py).

    uv run python -m evals.derive            # writes evals/datasets/derived.jsonl
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from evals.schema import EvalItem, GoldPassage, write_dataset

RULE_VERSION = "v1"

_SECTION_RE = re.compile(r"^SECTION (\d+): (.+)$", re.M)
_TITLE_RE = re.compile(r"^TITLE: (.+)$", re.M)
_LEGAL_CASE_RE = re.compile(r"^\*\*Case Name:\*\*\s*(.+?)\s*$", re.M)
_LEGAL_PROV_RE = re.compile(r"^\*\*Relevant Provisions:\*\*\s*(.+?)\s*$", re.M)
_SYN_CASE_RE = re.compile(r"^CASE \d+: (.+?)\s*$", re.M)
_SYN_PROV_RE = re.compile(r"^Relevant Provisions: (.+?)\s*$", re.M)

_REF_SEGMENT_RE = re.compile(r"\b(?:Sections?|Articles?|Regulations?)\s+(.+?)(?=\s+of\b|;|$|\s\((?![0-9a-z]+\)))")
_PROVISION_NUM_RE = re.compile(r"\b\d+[A-Z]*(?:\([0-9A-Za-z]+\))*")
_LEADING_REF_RE = re.compile(r"^(?:IPC\s+|IT Act\s+)?(?:Sections?|Articles?|Regulations?)\b.*?\bof\s+(?:the\s+)?", re.I)


def _line_no(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _first_sentence(text: str) -> str:
    body = " ".join(text.split())
    return re.split(r"(?<=[.!?])\s+", body, maxsplit=1)[0][:200]


def answer_points_from_provisions(line: str) -> list[str]:
    """Provision numbers and statute names named in a 'Relevant Provisions' line.

    Numbers keep sub-clauses ("13(1)(ia)", "19(1)(a)"); statute names drop years
    and bracketed abbreviations ("Indian Penal Code (IPC), 1860" -> "Indian Penal Code").
    """
    numbers: list[str] = []
    for seg in _REF_SEGMENT_RE.finditer(line):
        numbers.extend(m.group(0) for m in _PROVISION_NUM_RE.finditer(seg.group(1)))
    # "IPC Sections 279, 338" / "IT Act Sections 43, 66C" put the statute first.
    for seg in re.finditer(r"\b(?:IPC|IT Act)\s+Sections?\s+([^;]+)", line):
        numbers.extend(m.group(0) for m in _PROVISION_NUM_RE.finditer(seg.group(1)))

    statutes: list[str] = []
    for part in line.split(";"):
        part = part.strip().rstrip(".")
        m = re.match(r"^(IPC|IT Act)\s+Sections?\b", part)
        if m:
            statutes.append(m.group(1))
            continue
        if re.match(r"^(?:Sections?|Articles?|Regulations?)\b", part, re.I):
            if not re.search(r"\bof\b", part):
                continue
            part = _LEADING_REF_RE.sub("", part)
        name = re.sub(r",?\s*\d{4}\b.*$", "", part)
        name = re.sub(r"\s*\([A-Z][A-Za-z]*\)", "", name).strip(" ,.")
        if len(name) >= 3:
            statutes.append(name)
    return list(dict.fromkeys(statutes + numbers))


def derive_section_lookups(corpus: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for path in sorted(corpus.rglob("*.txt")):
        text = path.read_text(encoding="utf-8")
        title_m = _TITLE_RE.search(text)
        sections = list(_SECTION_RE.finditer(text))
        if not title_m or not sections:
            continue
        rel = path.relative_to(corpus).as_posix()
        for i, m in enumerate(sections):
            end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
            body = text[m.end() : end].strip()
            heading = m.group(2).strip()
            quotes = [f"SECTION {m.group(1)}: {heading}"]
            first = _first_sentence(body)
            if len(first) >= 12:
                quotes.append(first)
            items.append(
                EvalItem(
                    id=f"derived:section:{rel}:{m.group(1)}",
                    query=f"What does the section on {heading} say in the notes on {title_m.group(1).strip()}?",
                    kind="lookup",
                    gold_passages=[GoldPassage(source=rel, quotes=quotes)],
                    source=rel,
                    source_id=f"{rel}#L{_line_no(text, m.start())}",
                    annotation_provenance=f"derived:regex_section_heading@{RULE_VERSION}",
                )
            )
    return items


def derive_case_provisions(corpus: Path) -> tuple[list[EvalItem], list[str]]:
    """One item per distinct case name. Names whose occurrences list different
    provisions are ambiguous and skipped (returned for reporting)."""
    occurrences: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for path in sorted(corpus.rglob("*.txt")):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(corpus).as_posix()
        for case_re, prov_re in ((_LEGAL_CASE_RE, _LEGAL_PROV_RE), (_SYN_CASE_RE, _SYN_PROV_RE)):
            for m in case_re.finditer(text):
                prov = prov_re.search(text, m.end())
                nxt = case_re.search(text, m.end())
                if not prov or (nxt and prov.start() > nxt.start()):
                    continue
                occurrences[m.group(1).strip()].append((rel, _line_no(text, m.start()), prov.group(1).strip()))

    items: list[EvalItem] = []
    skipped: list[str] = []
    for name, occ in sorted(occurrences.items()):
        provisions = {p for _, _, p in occ}
        if len(provisions) != 1 or len(name) < 12:
            skipped.append(name)
            continue
        prov = provisions.pop()
        by_source: dict[str, list[int]] = defaultdict(list)
        for rel, line, _ in occ:
            by_source[rel].append(line)
        first_rel, first_line, _ = occ[0]
        items.append(
            EvalItem(
                id=f"derived:case:{name}",
                query=f"Which legal provisions were invoked in {name}?",
                kind="factual",
                gold_passages=[GoldPassage(source=rel, quotes=[name]) for rel in sorted(by_source)],
                passage_match="any",
                gold_answer_points=answer_points_from_provisions(prov),
                source=first_rel,
                source_id=f"{first_rel}#L{first_line}",
                annotation_provenance=f"derived:regex_case_provisions@{RULE_VERSION}",
            )
        )
    return items, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default="evals/datasets/derived.jsonl")
    args = ap.parse_args()

    corpus = Path(args.corpus)
    sections = derive_section_lookups(corpus)
    cases, skipped = derive_case_provisions(corpus)
    n = write_dataset(args.out, sections + cases)
    print(f"wrote {n} items to {args.out}: {len(sections)} section lookups, {len(cases)} case-provision facts")
    if skipped:
        print(f"skipped {len(skipped)} ambiguous case names (same name, different provisions): {skipped}")


if __name__ == "__main__":
    main()
