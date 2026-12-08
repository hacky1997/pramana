"""Offline test doubles: fake embedder, corpus, settings factory, scripted LLM."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from legal_rag.llm import usage
from legal_rag.llm.providers import AssistantTurn, LLMError, MockProvider, ToolCall
from legal_rag.settings import Settings

DIM = 64

DOCS = {
    "legal/contract.txt": [
        "Either party may terminate this Agreement upon 30 days written notice to the other party.",
        "Section 30 of the Contract Act deals with wagering agreements, which are void.",
        "Section 3 describes communication, acceptance and revocation of proposals.",
    ],
    "legal/privacy.txt": [
        "Personal data must be processed lawfully, fairly and in a transparent manner.",
        "Data subjects have the right to erasure of personal data without undue delay.",
    ],
    "legal/cases.txt": [
        "Case Name: State v. Rajesh Verma. Relevant Provisions: Sections 384, 419, 420 of the Indian Penal Code.",
        "The accused impersonated bank officials and extorted money from victims over the phone.",
        "Case Name: Ananya Rajput v. Rohan Rajput. Relevant Provisions: Section 125 of the CrPC; maintenance.",
    ],
}


def fake_embed(texts: Sequence[str]) -> np.ndarray:
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-9, None)


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (no model download)."""

    model_name = "fake-hash-embedder"
    dim = DIM

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return fake_embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return fake_embed([text])[0]


EMB = FakeEmbedder()


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = dict(
        device="cpu", max_rewrite_loops=1, web_search_enabled=False, top_k=3, hybrid_alpha=0.6,
        generator_top_n=3, exact_ref_boost=0.15, max_new_tokens=64, temperature=0.0,
        max_context_chars=4000, llm_provider="mock", max_agent_steps=4, max_verify_attempts=2,
    )  # fmt: skip
    base.update(overrides)
    return Settings(_env_file=None, **base)


class ScriptedProvider:
    """MockProvider with overrides.

    ``replies``  task -> str | callable(user_text) -> str   (raise LLMError via "!raise");
                 a reply given here is used even with ``fail_all``
    ``agent``    list of turns; each a list of (tool, args) or a str (plain reply = stop).
                 The last turn repeats if the agent keeps going.
    """

    name = "scripted"

    def __init__(
        self,
        replies: dict[str, str | Callable[[str], str]] | None = None,
        agent: list[list[tuple[str, dict[str, Any]]] | str] | None = None,
        fail_all: bool = False,
    ) -> None:
        self.replies = replies or {}
        self.agent = agent
        self.fail_all = fail_all
        self.calls: list[str] = []
        self._mock = MockProvider()
        self._turn = 0

    def complete(self, messages: Any, max_tokens: int, temperature: float, task: str | None = None) -> str:
        self.calls.append(task or "")
        r = self.replies.get(task or "")
        if r is None and not self.fail_all:
            return self._mock.complete(messages, max_tokens, temperature, task)  # records its own usage
        usage.record(10, 5)
        if r is None or r == "!raise":
            raise LLMError(f"forced failure on {task}")
        return r(messages[-1][1]) if callable(r) else str(r)

    def stream(self, messages: Any, max_tokens: int, temperature: float, task: str | None = None) -> Iterator[str]:
        yield self.complete(messages, max_tokens, temperature, task)

    def complete_with_tools(self, messages: Any, tools: Any, max_tokens: int, temperature: float) -> AssistantTurn:
        self.calls.append("agent")
        if self.agent is None and not self.fail_all:
            return self._mock.complete_with_tools(messages, tools, max_tokens, temperature)
        usage.record(10, 5)
        if self.fail_all:
            raise LLMError("forced failure")
        assert self.agent is not None
        turn = self.agent[min(self._turn, len(self.agent) - 1)]
        self._turn += 1
        if isinstance(turn, str):
            return AssistantTurn(turn)
        return AssistantTurn("", [ToolCall(f"t{self._turn}-{i}", n, a) for i, (n, a) in enumerate(turn)])
