"""Session memory: which queries get the previous question attached for retrieval."""

from __future__ import annotations

import pytest

from legal_rag.memory.store import MemoryManager, _is_follow_up_question


@pytest.mark.parametrize(
    "query",
    [
        "What does Section 302 IPC say?",  # short but self-contained
        "What is the limitation period for filing a civil suit in a commercial dispute?",  # 'it' inside words
        "Which provisions deal with liability for a writ petition?",
        "Name a clause that allows termination without notice.",  # conjunction 'that'
        "Explain promissory estoppel.",
    ],
)
def test_standalone_questions_are_not_follow_ups(query):
    assert not _is_follow_up_question(query)


@pytest.mark.parametrize(
    "query",
    [
        "What about Section 26?",
        "And the penalty?",
        "Is it punishable?",
        "What did that case decide on custody?",
        "Summarise the previous answer.",
        "How do those remedies compare?",
    ],
)
def test_back_references_are_follow_ups(query):
    assert _is_follow_up_question(query)


def test_resolve_query_attaches_context_only_to_follow_ups(tmp_path):
    m = MemoryManager(str(tmp_path / "m.db"), "p", recent_turns=4, max_facts=5, session_id="s1")
    m.record_user_and_assistant_turn("What is Section 13 of the Hindu Marriage Act?", "Divorce grounds [1].")

    assert m.resolve_query("What does Section 302 IPC say?") == "What does Section 302 IPC say?"
    resolved = m.resolve_query("What about cruelty under it?")
    assert resolved.startswith("What about cruelty under it?")
    assert "Section 13 of the Hindu Marriage Act" in resolved


def test_history_text_lists_the_sessions_recent_turns(tmp_path):
    m = MemoryManager(str(tmp_path / "m.db"), "p", recent_turns=2, max_facts=5, session_id="s1")
    assert m.history_text() == ""
    m.record_user_and_assistant_turn("Q1?", "A1 [1].")
    m.record_user_and_assistant_turn("Q2?", "A2 [1].")
    assert m.history_text() == "User: Q2?\nAssistant: A2 [1]."  # only the last `recent_turns` turns
