"""
Evaluation dataset schema.

Ground truth rules (enforced here, not by convention):
  * every row carries ``source``, ``source_id`` and ``annotation_provenance``;
  * provenance is either ``derived:<rule>`` (deterministic extraction from the
    corpus) or ``human:<annotator>`` - LLM-written labels are rejected;
  * relevance is defined by *quotes* that must appear in a retrieved chunk, so
    labels survive re-chunking and re-embedding (chunk ids do not) - or, for
    external datasets labelled at document level (IL-TUR statute identification),
    by the source document itself (``match="document"``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Kind = Literal["lookup", "factual", "multi_hop", "comparison", "off_topic", "statute_id"]

_PROVENANCE_RE = re.compile(r"^(derived:[a-z0-9_.:@-]+|human:[A-Za-z0-9_.-]+)$")


class GoldPassage(BaseModel):
    source: str = Field(..., description="corpus-relative path, e.g. legal/legal_doc_ip_law.txt")
    quotes: list[str] = Field(default_factory=list, description="any one appearing in a chunk marks it relevant")
    # "quote": a chunk is relevant if it contains a quote; "document": any chunk of the source is.
    match: Literal["quote", "document"] = "quote"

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
        if self.match == "document" and self.quotes:
            raise ValueError("document-matched passages must not carry quotes")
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
    source: str
    source_id: str
    annotation_provenance: str

    @field_validator("annotation_provenance")
    @classmethod
    def _provenance(cls, v: str) -> str:
        if not _PROVENANCE_RE.match(v):
            raise ValueError(f"annotation_provenance must be 'derived:<rule>' or 'human:<annotator>', got {v!r}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> EvalItem:
        if self.kind == "off_topic" and self.gold_passages:
            raise ValueError("off_topic items must not have gold passages")
        if self.kind != "off_topic" and not self.gold_passages:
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
