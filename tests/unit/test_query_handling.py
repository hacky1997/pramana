"""Provision references, long questions, and fitting evidence into the context by rank."""

from __future__ import annotations

import pytest

from legal_rag.agent.common import LLMCaller, fit_evidence, numbered_context
from legal_rag.retrieval.search import RetrievedChunk, _contains_exact_legal_reference, query_refs


@pytest.mark.parametrize(
    "query,refs",
    [
        ("What does Section 4.2 say?", [("section", "4.2")]),
        ("punishment u/s 420 IPC", [("section", "420")]),
        ("s. 120-B read with Sec. 34", [("section", "120-b"), ("section", "34")]),
        ("Article IV of the Agreement", [("article", "iv")]),
        ("Clause 12.3(b) on termination", [("clause", "12.3(b)")]),
        ("section 13(1)(ia) of the Act", [("section", "13(1)(ia)")]),
        ("§ 230 immunity", [("section", "230")]),
        ("the rules. 5 people attended", []),
        ("Reg. 7 of the GDPR", [("regulation", "7")]),
    ],
)
def test_references_in_practitioners_forms(query, refs):
    assert query_refs(query) == refs


@pytest.mark.parametrize(
    "query,text,expected",
    [
        ("Section 4.2", "Section 4.2 Term. Three years.", True),
        ("Section 4.2", "Section 4.21 Fees", False),
        ("Section 4.2", "Section 4.2.1 Notice", False),
        ("Section 4", "Section 4.2 Term", False),
        ("u/s 420", "an offence under Section 420 of the IPC", True),
        ("Section 420", "section 4201", False),
        ("Article IV", "ARTICLE IV DEFINITIONS", True),
        ("Article IV", "ARTICLE IVA", False),
    ],
)
def test_exact_reference_match_respects_where_numbers_end(query, text, expected):
    assert _contains_exact_legal_reference(query, text) is expected


def test_routing_calls_see_a_trimmed_question_the_answer_sees_all(monkeypatch):
    seen: dict[str, str] = {}

    def fake(messages, max_tokens, temperature, task=None):
        seen[task] = messages[-1][1]
        return "LEGAL"

    monkeypatch.setattr("legal_rag.agent.common.generate_answer", fake)
    templates = {
        "agent_domain_checker": {"system_prompt": "s", "user_template": "{question}"},
        "default_qa": {"system_prompt": "s", "user_template": "{context}\n{question}"},
    }
    facts = "FACTS-START " + "the accused " * 2000 + " FACTS-END"
    llm = LLMCaller(templates, 0.0, 50_000, control_query_chars=600)
    llm("guard", "agent_domain_checker", facts)
    llm("answer", "default_qa", facts, "ctx")
    assert len(seen["agent_domain_checker"]) < 700
    assert seen["agent_domain_checker"].startswith("FACTS-START") and seen["agent_domain_checker"].endswith("FACTS-END")
    assert facts in seen["default_qa"]


def _chunk(i: int, n: int) -> RetrievedChunk:
    return RetrievedChunk(id=f"id{i}", text=f"chunk {i} " + "x" * n, score=1.0 / (i + 1), metadata={"source": f"d{i}"})


def test_evidence_is_fitted_by_rank_whole_chunks_only():
    ranked = [_chunk(i, 900) for i in range(8)]
    kept = fit_evidence(ranked, 3500)
    assert [c.id for c in kept] == ["id0", "id1", "id2"]  # the lowest-ranked are dropped, not the middle
    assert all(c.text == r.text for c, r in zip(kept, ranked, strict=False))
    ctx = numbered_context(kept)
    assert ctx.startswith("[1] d0") and "[3] d2" in ctx and "[4]" not in ctx  # numbers match what is cited


def test_a_single_oversized_chunk_is_shortened_not_dropped():
    (only,) = fit_evidence([_chunk(0, 10_000)], 2000)
    assert len(only.text) <= 2000 and only.id == "id0"
    assert fit_evidence([], 1000) == []


@pytest.mark.parametrize(
    "answer,question,expected",
    [
        (
            "The term is set out in Section 4.2 [1].",
            "Which section sets the term? Answer with only the section.",
            "Section 4.2",
        ),
        (
            "Cheating is covered by Section 420 of the IPC [2].",
            "Which IPC section applies to cheating?",
            "IPC Section 420",
        ),
        ("See Section 13(1)(ia) [1].", "Which section gives this ground?", "Section 13(1)(ia)"),
    ],
)
def test_short_answers_keep_the_whole_provision_number(answer, question, expected):
    from legal_rag.agent.fast_path import _normalise_short_answer

    assert _normalise_short_answer(answer, question, "short") == expected


def test_fitting_stops_at_the_first_chunk_that_does_not_fit():
    ranked = [_chunk(0, 900), _chunk(1, 3000), _chunk(2, 50), _chunk(3, 50)]
    assert [c.id for c in fit_evidence(ranked, 1500)] == ["id0"]  # a smaller, lower-ranked chunk never jumps ahead


def test_the_answer_step_fits_its_evidence_into_the_context(config, collection):
    from legal_rag.agent.graph import create_agentic_rag_graph, run_query
    from legal_rag.agent.state import build_initial_state
    from legal_rag.llm.prompts import load_prompt_templates
    from tests.unit.fakes import EMB

    small = config.model_copy(update={"max_context_chars": 500, "generator_top_n": 3})
    app = create_agentic_rag_graph(small, collection, EMB, load_prompt_templates())
    final = run_query(app, build_initial_state("How can a party terminate the agreement?"), small)
    assert 1 <= len(final["evidence"]) < 3
    assert sum(len(c.text) + 120 for c in final["evidence"]) <= 500 or len(final["evidence"]) == 1
