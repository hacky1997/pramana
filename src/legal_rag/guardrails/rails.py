"""
NeMo Guardrails around the agent (docs/adr/0003-guardrails.md).

NeMo runs the rails (its library flows, configured in ``config.yml``); the LLM calls they need go
through this app's own provider layer (``ProviderLLM``, NeMo's ``LLMModel`` protocol). So a rail's
call counts against the question's budget, is paced and falls back like every other call, uses the
model the user picked, and shows in the traces. NeMo's IORails engine does not accept a custom
model, so NeMo runs these rails with its LLMRails engine.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from legal_rag.llm import usage
from legal_rag.llm.prompts import shrink_text_middle
from legal_rag.llm.providers import LLMError, get_provider
from legal_rag.obs.logging import get_logger

# NeMo sends anonymous usage statistics unless this is set; nothing about this app's traffic leaves it.
os.environ.setdefault("NEMO_GUARDRAILS_NO_USAGE_STATS", "1")

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.context import llm_call_info_var
from nemoguardrails.exceptions import LLMCallException
from nemoguardrails.rails.llm.options import RailStatus, RailType
from nemoguardrails.types import ChatMessage, LLMResponse, LLMResponseChunk

logger = get_logger(__name__)

CONFIG_DIR = Path(__file__).parent


class ProviderLLM:
    """NeMo's ``LLMModel`` protocol over ``llm.providers.get_provider()``: the provider chosen for
    this request, else the configured one with its fallbacks. ``max_tokens`` caps every rail reply
    (a verdict is one word); NeMo's own default of 1024 would let a chatty model run on."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens

    @property
    def model_name(self) -> str:
        p = get_provider()
        return str(getattr(p, "model", p.name))

    @property
    def provider_name(self) -> str | None:
        return get_provider().name

    @property
    def provider_url(self) -> str | None:
        return None

    async def generate_async(
        self, prompt: str | list[ChatMessage], *, stop: list[str] | None = None, **kwargs: Any
    ) -> LLMResponse:
        why = usage.exhausted()
        if why:
            raise LLMError(why)
        if isinstance(prompt, str):
            messages = [("user", prompt)]
        else:
            messages = [(str(getattr(m.role, "value", m.role)), str(m.content or "")) for m in prompt]
        info = llm_call_info_var.get()
        task = info.task if info and info.task else "guardrail"
        # to_thread copies this context: the request's chosen provider and budget scope go with it.
        text = await asyncio.to_thread(get_provider().complete, messages, self.max_tokens, 0.0, task)
        return LLMResponse(content=text, model=self.model_name)

    async def stream_async(
        self, prompt: str | list[ChatMessage], *, stop: list[str] | None = None, **kwargs: Any
    ) -> AsyncIterator[LLMResponseChunk]:
        """The protocol requires it; rails never stream, so this yields one chunk."""
        response = await self.generate_async(prompt, stop=stop, **kwargs)
        yield LLMResponseChunk(delta_content=response.content, model=response.model)


@dataclass(frozen=True)
class Verdict:
    """One rail check. ``status``: passed, blocked, or error (the rail could not run; the caller
    fails closed). ``rail``: the flow that blocked. ``detail``: the error, never the user's text."""

    status: Literal["passed", "blocked", "error"]
    rail: str | None
    seconds: float
    detail: str = ""


_RAILS: dict[int, Guardrails] = {}
_RAILS_LOCK = threading.Lock()


def _rails(max_tokens: int) -> Guardrails:
    """The rails, built once per process (about a second) and shared: a check keeps no state."""
    with _RAILS_LOCK:
        if max_tokens not in _RAILS:
            config = RailsConfig.from_path(str(CONFIG_DIR))
            _RAILS[max_tokens] = Guardrails(config, llm=ProviderLLM(max_tokens), use_iorails=False)
        return _RAILS[max_tokens]


class InputGuard:
    """The input rails for one question: NeMo's self check input, given the latest message and
    the end of the conversation before it, so a follow-up ("then what is the clause of that?")
    is judged with the topic it follows."""

    def __init__(self, max_tokens: int, max_chars: int) -> None:
        self.max_chars = max_chars
        self._rails = _rails(max_tokens)

    def _input(self, question: str, history: str) -> str:
        latest = f'Latest message: "{shrink_text_middle(question, self.max_chars)}"'
        history = history.strip()
        if not history:
            return latest
        return f"Earlier conversation (most recent last):\n{history[-self.max_chars :]}\n\n{latest}"

    def check(self, question: str, history: str = "") -> Verdict:
        t0 = time.perf_counter()
        messages = [{"role": "user", "content": self._input(question, history)}]
        try:
            result = self._rails.check(messages, rail_types=[RailType.INPUT])
        except LLMCallException as exc:  # NeMo's wrapper for any error from the model call
            logger.error("Input rail failed: %s: %s", type(exc).__name__, exc)
            return Verdict("error", None, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}")
        seconds = time.perf_counter() - t0
        if result.status == RailStatus.BLOCKED:
            return Verdict("blocked", result.rail, seconds)
        return Verdict("passed", None, seconds)
