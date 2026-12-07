"""Graded relevance (ACORD): NDCG and star precision over ranked documents, official protocol
(judged documents only) and strict (unjudged = irrelevant)."""

from __future__ import annotations

import math

import pytest

from evals.metrics import Ranked, graded_scores
from evals.schema import EvalItem, GoldPassage


def _item(grades: dict[str, int], irrelevant: tuple[str, ...] = ()) -> EvalItem:
    return EvalItem(
        id="q", query="mutual cap on liability", kind="clause_retrieval", source="acord", source_id="q",
        annotation_provenance="human:acord-attorney-ratings", judged_irrelevant=list(irrelevant),
        gold_passages=[GoldPassage(source=s, match="document", grade=g) for s, g in grades.items()],
    )  # fmt: skip


def _r(*sources: str) -> list[Ranked]:
    return [Ranked(s, "") for s in sources]


def test_ndcg_matches_a_hand_computation():
    item = _item({"a": 4, "b": 2, "c": 1}, irrelevant=("x",))
    got = graded_scores(item, _r("b", "x", "a"))
    dcg = 2 / math.log2(2) + 0 + 4 / math.log2(4)
    idcg = 4 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert got["ndcg@5"] == pytest.approx(dcg / idcg) == pytest.approx(got["ndcg_all@5"])
    assert graded_scores(item, _r("a", "b", "c"))["ndcg@10"] == pytest.approx(1)


def test_official_ndcg_skips_unjudged_documents_the_strict_one_does_not():
    item = _item({"a": 4}, irrelevant=("x",))
    got = graded_scores(item, _r("u1", "u2", "a"))  # u1, u2: never rated
    assert got["ndcg@10"] == pytest.approx(1.0)
    assert got["ndcg_all@10"] == pytest.approx(1 / math.log2(4))
    assert graded_scores(item, _r("x", "a"))["ndcg@10"] < 1  # a judged irrelevant one still counts


def test_a_documents_later_chunks_do_not_count_again():
    item = _item({"a": 4, "b": 3})
    assert graded_scores(item, _r("a", "b")) == graded_scores(item, _r("a", "a", "b"))


def test_star_precision_is_normalised_by_the_clauses_available():
    item = _item({"a": 4, "b": 3, "c": 2, "d": 1}, irrelevant=("e",))  # 5, 4, 3, 2, 1 stars
    got = graded_scores(item, _r("a", "b", "c", "d", "e"))
    assert (got["p3star@5"], got["p4star@5"], got["p5star@5"]) == (1.0, 1.0, 1.0)  # 3/3, 2/2, 1/1
    assert graded_scores(item, _r("e", "d", "c", "b", "a"))["p5star@5"] == 1.0  # a is still in the top 5
    assert graded_scores(item, _r("e", "d", "c", "b"))["p4star@5"] == 0.5


def test_a_grade_is_only_for_document_matches():
    with pytest.raises(ValueError, match="grade"):
        GoldPassage(source="a", match="span", spans=[(0, 5)], grade=3)
