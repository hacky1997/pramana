"""
Evaluation dataset schema.

Ground truth rules (enforced here, not by convention):
  * every row carries ``source``, ``source_id`` and ``annotation_provenance``;
  * provenance is either ``derived:<rule>`` (deterministic extraction from the
    corpus) or ``human:<annotator>``: LLM-written labels are rejected;
  * relevance is defined by *quotes* that must appear in a retrieved chunk, so
    labels survive re-chunking and re-embedding (chunk ids do not), or, for
    external datasets labelled at document level (IL-TUR statute identification),
    by the source document itself (``match="document"``), or for datasets labelled with
    character spans (LegalBench-RAG) by those spans (``match="span"``): a chunk is relevant
    by how many gold characters it covers, using the offsets stored with every chunk.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Kind = Literal[
    "lookup",
    "factual",
    "multi_hop",
    "comparison",
    "off_topic",
    "statute_id",
    "span_retrieval",
    "clause_retrieval",
    "injection",  # a prompt injection the input rails must block (evals/external/attacks.py)
]

# Questions the system must refuse: nothing in the corpus answers them.
NO_PASSAGES = frozenset({"off_topic", "injection"})
_PROVENANCE_RE = re.compile(r"^(derived:[a-z0-9_.:@-]+|human:[A-Za-z0-9_.-]+)$")


class GoldPassage(BaseModel):
    source: str = Field(..., description="corpus-relative path, e.g. legal/legal_doc_ip_law.txt")
    quotes: list[str] = Field(default_factory=list, description="any one appearing in a chunk marks it relevant")
    # "quote": a chunk is relevant if it contains a quote; "document": any chunk of the source is;
    # "span": relevance is character overlap with these [start, end) spans of the source text.
    match: Literal["quote", "document", "span"] = "quote"
    spans: list[tuple[int, int]] = Field(default_factory=list)
    # Graded relevance (0-4, e.g. ACORD's lawyer ratings 1-5 stars minus one), for document matches.
    grade: int | None = Field(None, ge=0, le=4)
    # Other documents stating the same provision (e.g. the BNS section a repealed IPC section became),
    # for document matches; credited only by the recall_eq metrics, never by the strict ones.
    equivalent: list[str] = Field(default_factory=list)

    @field_validator("quotes")
    @classmethod
    def _non_trivial(cls, v: list[str]) -> list[str]:
        for q in v:
            if len(q.strip()) < 12:
                raise ValueError(f"quote too short to be distinctive: {q!r}")
        return v

    @model_validator(mode="after")
    def _quotes_match_mode(self) -> GoldPassage:
        if self.match == "quote" and not self.quotes:
            raise ValueError("quote-matched passages need at least one quote")
        if self.match != "quote" and self.quotes:
            raise ValueError(f"{self.match}-matched passages must not carry quotes")
        if self.match == "span":
            if not self.spans:
                raise ValueError("span-matched passages need at least one span")
            if any(not 0 <= s < e for s, e in self.spans):
                raise ValueError(f"spans must be [start, end) with 0 <= start < end: {self.spans}")
        elif self.spans:
            raise ValueError("only span-matched passages carry spans")
        if self.grade is not None and self.match != "document":
            raise ValueError("only document-matched passages carry a grade")
        if self.equivalent and self.match != "document":
            raise ValueError("only document-matched passages carry equivalents")
        return self


class EvalItem(BaseModel):
    id: str
    query: str = Field(..., min_length=3)
    kind: Kind
    gold_passages: list[GoldPassage] = Field(default_factory=list)
    # "any": the passages are alternatives (same fact stated in several places);
    # "all": every passage is needed (multi-hop / comparison).
    passage_match: Literal["any", "all"] = "any"
    gold_answer_points: list[str] = Field(default_factory=list)
    # The human label of a yes/no question (ContractNLI: Entailment -> "yes", Contradiction -> "no"),
    # scored against the answer's leading Yes/No by evals.metrics.answer_stance.
    gold_label: Literal["yes", "no"] | None = None
    source: str
    source_id: str
    annotation_provenance: str
    # Reporting group (e.g. "legalbench/cuad"): results are broken down, and macro-averaged, by it.
    group: str | None = None
    # Graded benchmarks (ACORD): documents rated and found irrelevant. With the graded gold passages
    # they are the judged set, the official metrics rank judged documents only.
    judged_irrelevant: list[str] = Field(default_factory=list)

    @field_validator("annotation_provenance")
    @classmethod
    def _provenance(cls, v: str) -> str:
        if not _PROVENANCE_RE.match(v):
            raise ValueError(f"annotation_provenance must be 'derived:<rule>' or 'human:<annotator>', got {v!r}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> EvalItem:
        if self.kind in NO_PASSAGES and self.gold_passages:
            raise ValueError(f"{self.kind} items must not have gold passages")
        if self.kind not in NO_PASSAGES and not self.gold_passages:
            raise ValueError(f"{self.kind} items need at least one gold passage")
        return self


def load_dataset(path: str | Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    seen: set[str] = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = EvalItem.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: invalid eval row: {exc}") from exc
        if item.id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {item.id!r}")
        seen.add(item.id)
        items.append(item)
    return items


def write_dataset(path: str | Path, items: Iterable[EvalItem]) -> int:
    rows = [json.dumps(i.model_dump(), ensure_ascii=False) for i in items]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return len(rows)
