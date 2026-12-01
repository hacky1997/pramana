"""Query understanding: answer style, short answers, verdict parsing, routing."""

from __future__ import annotations

import pytest

from legal_rag.agent.common import parse_yes_no
from legal_rag.agent.fast_path import _infer_answer_style, _normalise_short_answer, _parse_domain
from legal_rag.agent.router import planner_route, rule_route


@pytest.mark.parametrize(
    "query,expected",
    [
        ("What is the notice period for contract termination?", "normal"),
        ("What does the Act say about the rule of law?", "normal"),
        ("Which section of the IPC deals with murder?", "short"),
        ("Give me only the section number for theft", "short"),
        ("Explain wagering agreements in one sentence", "one_sentence"),
        ("Is this contract void? Answer in one word", "one_word"),
    ],
)
def test_answer_style_detection(query, expected):
    assert _infer_answer_style(query, "default_qa") == expected


def test_short_answer_only_extracts_requested_reference():
    q = "Which section covers wagering agreements?"
    assert _normalise_short_answer("It is covered by Section 30 of the Act.", q, "short") == "Section 30"
    q2 = "What is the notice period? Answer in one sentence"
    ans = "The notice period is 30 days. It must be in writing."
    assert _normalise_short_answer(ans, q2, "one_sentence") == "The notice period is 30 days."
    assert _normalise_short_answer("Not found in the provided context.", q, "short").startswith("Not found")


@pytest.mark.parametrize(
    "text,expected",
    [("YES", "YES"), ("Yes.", "YES"), ("NO, although yes appears later", "NO"), ("", "NO"), (None, "NO")],
)
def test_parse_yes_no(text, expected):
    assert parse_yes_no(text) == expected


def test_parse_domain():
    assert _parse_domain("OFF_TOPIC") == "OFF_TOPIC"
    assert _parse_domain("LEGAL") == "LEGAL"
    assert _parse_domain("") == "LEGAL"


@pytest.mark.parametrize(
    "query,template,style,expected",
    [
        ("Which section covers theft? Only the section number", "default_qa", "short", "fast"),
        ("Compare force majeure and frustration of purpose", "default_qa", "normal", "agent"),
        ("What is the difference between a patent and a trademark?", "default_qa", "normal", "agent"),
        ("Summarise these", "compare_clauses", "structured", "agent"),
        ("Explain Section 420 and Section 120B of the IPC", "default_qa", "normal", "agent"),
        ("What did the court decide in Ananya Rajput v. Rohan Rajput?", "default_qa", "normal", "fast"),
        ("What does Section 125 CrPC provide?", "default_qa", "normal", "fast"),
        ("What is a non-compete agreement?", "default_qa", "normal", None),
    ],
)
def test_rule_route(query, template, style, expected):
    assert rule_route(query, template, style)[0] == expected


def test_planner_route():
    assert planner_route("COMPLEX")[0] == "agent"
    assert planner_route("simple")[0] == "fast"
    assert planner_route(None) == ("fast", "planner unavailable; default fast")
