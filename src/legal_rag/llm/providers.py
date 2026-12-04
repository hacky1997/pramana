"""
Pluggable LLM backends.

  * GroqProvider      - hosted API (default when GROQ_API_KEY is set).
  * OpenAICompatProvider - any OpenAI-compatible API (Cerebras, Gemini, Mistral, OpenAI).
  * LocalQwenProvider - local Hugging Face checkpoint (offline, slow on CPU).
  * MockProvider      - deterministic stand-in so the app boots and tests run
                        without credentials. Its answers are always labelled.

Every provider raises ``LLMError`` on failure (never returns an error string as
if it were output) and records token usage into the current run scope.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from legal_rag.llm import usage
from legal_rag.obs.logging import get_logger
from legal_rag.settings import Settings, get_settings

logger = get_logger(__name__)

Message = tuple[str, str]
ChatMessage = dict[str, Any]

MOCK_PREFIX = "[MOCK LLM - no GROQ_API_KEY or local model configured]"


class LLMError(RuntimeError):
    """Raised when an LLM backend fails to produce a completion."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    error: str | None = None  # set when the model emitted unparsable arguments


@dataclass
class AssistantTurn:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)

    def as_message(self) -> ChatMessage:
        msg: ChatMessage = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in self.tool_calls
            ]
        return msg


class LLMProvider(Protocol):
    name: str

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str: ...

    def stream(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> Iterator[str]: ...

    def complete_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]], max_tokens: int, temperature: float
    ) -> AssistantTurn: ...


_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S)


def strip_reasoning(text: str) -> str:
    """Remove inline reasoning blocks some models emit: closed, unclosed (truncated),
    or an orphan closing tag whose opening tag was in the prompt template."""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


_OPEN, _CLOSE = "<think>", "</think>"


def _partial_tag_len(text: str, tag: str) -> int:
    """Length of the longest proper prefix of ``tag`` that ``text`` ends with."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


def _drop_think(deltas: Iterator[str]) -> Iterator[str]:
    """Drop inline <think>…</think> blocks from a stream of text deltas.

    Tags may arrive anywhere: several in one delta, or split across deltas ("<thi", "nk>").
    Text outside the blocks is passed through unchanged; only a possible partial tag at the
    end of a delta is held back until the next delta shows what it is.
    """
    buf, in_think = "", False
    for delta in deltas:
        buf += delta
        out: list[str] = []
        while buf:
            if in_think:
                i = buf.find(_CLOSE)
                if i < 0:
                    buf = buf[len(buf) - _partial_tag_len(buf, _CLOSE) :]
                    break
                buf, in_think = buf[i + len(_CLOSE) :], False
            else:
                i = buf.find(_OPEN)
                if i < 0:
                    keep = _partial_tag_len(buf, _OPEN)
                    out.append(buf[: len(buf) - keep])
                    buf = buf[len(buf) - keep :]
                    break
                out.append(buf[:i])
                buf, in_think = buf[i + len(_OPEN) :], True
        text = "".join(out)
        if text:
            yield text
    if buf and not in_think:
        yield buf  # a held-back fragment that turned out not to be a tag


def _to_chat(messages: Sequence[Message]) -> list[ChatMessage]:
    return [{"role": role, "content": content} for role, content in messages]


def _parse_tool_calls(raw: Sequence[Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for c in raw:
        try:
            args = json.loads(c.function.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            calls.append(ToolCall(c.id, c.function.name, args))
        except (json.JSONDecodeError, ValueError) as exc:
            calls.append(ToolCall(c.id, c.function.name, {}, error=f"invalid arguments: {exc}"))
    return calls


# ─────────────────────────────── Groq ─────────────────────────────────────────


class GroqProvider:
    name = "groq"

    def __init__(self, api_key: str, model: str, timeout: float = 60.0) -> None:
        from groq import Groq

        self.model = model
        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=2)

    def _create(self, **kwargs: Any) -> Any:
        import groq

        try:
            return self._client.chat.completions.create(model=self.model, **kwargs)
        except groq.APIError as exc:
            raise LLMError(f"Groq request failed ({type(exc).__name__}): {exc}") from exc
        except TypeError as exc:
            # SDK/parameter mismatch: surface as an LLM failure so the graph still terminates.
            logger.exception("Groq client rejected the request parameters")
            raise LLMError(f"Groq client error: {exc}") from exc

    @staticmethod
    def _record(resp: Any) -> None:
        u = getattr(resp, "usage", None)
        usage.record(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        resp = self._create(messages=_to_chat(messages), max_tokens=int(max_tokens), temperature=float(temperature))
        self._record(resp)
        text = strip_reasoning(resp.choices[0].message.content or "") if resp.choices else ""
        if not text:
            raise LLMError("Groq returned an empty completion.")
        return text

    def stream(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> Iterator[str]:
        import groq

        resp = self._create(
            messages=_to_chat(messages), max_tokens=int(max_tokens), temperature=float(temperature), stream=True
        )

        def deltas() -> Iterator[str]:
            for chunk in resp:
                # Groq reports token usage on the last chunk, under x_groq.usage.
                x_groq = getattr(chunk, "x_groq", None)
                if x_groq is not None and getattr(x_groq, "usage", None) is not None:
                    self._record(x_groq)
                if chunk.choices:
                    yield chunk.choices[0].delta.content or ""

        try:
            yield from _drop_think(deltas())
        except groq.APIError as exc:
            raise LLMError(f"Groq stream failed ({type(exc).__name__}): {exc}") from exc

    def complete_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]], max_tokens: int, temperature: float
    ) -> AssistantTurn:
        resp = self._create(
            messages=list(messages), tools=list(tools), tool_choice="auto",
            max_tokens=int(max_tokens), temperature=float(temperature),
        )  # fmt: skip
        self._record(resp)
        msg = resp.choices[0].message
        return AssistantTurn(strip_reasoning(msg.content or ""), _parse_tool_calls(msg.tool_calls or []))


# ─────────────────────────── OpenAI-compatible ────────────────────────────────


class OpenAICompatProvider:
    """Any endpoint that speaks the OpenAI chat-completions API with tool calling
    (Cerebras, Gemini, Mistral, OpenAI, …). Endpoint, model and reasoning effort
    come from settings; see ``Settings.compat_endpoint``."""

    def __init__(
        self, name: str, base_url: str, api_key: str, model: str,
        reasoning_effort: str | None = None, timeout: float = 60.0,
        max_retries: int = 2, rpm: int | None = None,
    ) -> None:  # fmt: skip
        from openai import OpenAI

        self.name = name
        self.model = model
        self._extra: dict[str, Any] = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries)
        self._interval = 60.0 / rpm if rpm else 0.0
        self._next_at = 0.0
        self._pace_lock = threading.Lock()

    def _pace(self) -> None:
        """Client-side pacing so a free tier's requests/minute limit is not hit in bursts."""
        if not self._interval:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait = self._next_at - now
            self._next_at = max(now, self._next_at) + self._interval
        if wait > 0:
            time.sleep(wait)

    def _create(self, **kwargs: Any) -> Any:
        import openai

        self._pace()
        try:
            return self._client.chat.completions.create(model=self.model, **self._extra, **kwargs)
        except openai.APIError as exc:
            raise LLMError(f"{self.name} request failed ({type(exc).__name__}): {exc}") from exc
        except TypeError as exc:
            logger.exception("%s client rejected the request parameters", self.name)
            raise LLMError(f"{self.name} client error: {exc}") from exc

    @staticmethod
    def _record(u: Any) -> None:
        if u is not None:
            usage.record(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        resp = self._create(messages=_to_chat(messages), max_tokens=int(max_tokens), temperature=float(temperature))
        self._record(resp.usage)
        text = strip_reasoning(resp.choices[0].message.content or "") if resp.choices else ""
        if not text:
            raise LLMError(f"{self.name} returned an empty completion.")
        return text

    def stream(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> Iterator[str]:
        import openai

        resp = self._create(
            messages=_to_chat(messages), max_tokens=int(max_tokens), temperature=float(temperature),
            stream=True, stream_options={"include_usage": True},
        )  # fmt: skip

        final_usage: list[Any] = [None]

        def deltas() -> Iterator[str]:
            for chunk in resp:
                # Some providers (Cerebras) send usage on the last chunk only; others (Gemini)
                # send the running total on every chunk. Keep the last one, record it once.
                if getattr(chunk, "usage", None) is not None:
                    final_usage[0] = chunk.usage
                if chunk.choices:
                    yield chunk.choices[0].delta.content or ""

        try:
            yield from _drop_think(deltas())
        except openai.APIError as exc:
            raise LLMError(f"{self.name} stream failed ({type(exc).__name__}): {exc}") from exc
        finally:
            self._record(final_usage[0])  # one call, even if the consumer stopped early

    def complete_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]], max_tokens: int, temperature: float
    ) -> AssistantTurn:
        resp = self._create(
            messages=list(messages), tools=list(tools), tool_choice="auto",
            max_tokens=int(max_tokens), temperature=float(temperature),
        )  # fmt: skip
        self._record(resp.usage)
        if not resp.choices:
            raise LLMError(f"{self.name} returned no choices.")
        msg = resp.choices[0].message
        return AssistantTurn(strip_reasoning(msg.content or ""), _parse_tool_calls(msg.tool_calls or []))


COMPAT_PROVIDERS = ("cerebras", "gemini", "mistral", "openai")


# ─────────────────────────────── Local Qwen ───────────────────────────────────


class LocalQwenProvider:
    """Local chat model. Tool calling uses the model's chat template; streaming
    yields the full completion at once (no token streaming)."""

    name = "local"

    def __init__(self, model_dir: str, device: str, max_input_tokens: int = 8192) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(model_dir).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Local model directory not found: {model_dir}")
        self.device = device
        self.max_input_tokens = max_input_tokens
        self._lock = threading.Lock()  # generate() is not safe to run concurrently on one model

        logger.info("Loading local model from: %s", path)
        tokenizer: Any = AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        on_gpu = (device.startswith("cuda") and torch.cuda.is_available()) or (
            device.startswith("mps") and torch.backends.mps.is_available()
        )
        model: Any = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, low_cpu_mem_usage=True,
            torch_dtype=torch.float16 if on_gpu else torch.float32,
        )  # fmt: skip
        self._model = model.to(device).eval()
        self._tokenizer = tokenizer

    def _generate(self, chat: list[ChatMessage], max_tokens: int, temperature: float, **template_kw: Any) -> str:
        import torch

        tok = self._tokenizer
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **template_kw)
        encoded = tok(prompt, return_tensors="pt")
        n = int(encoded["input_ids"].shape[-1])
        if n > self.max_input_tokens:
            raise LLMError(f"Prompt is {n} tokens; limit is {self.max_input_tokens}.")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        kw: dict[str, Any] = {"max_new_tokens": int(max_tokens), "pad_token_id": tok.pad_token_id,
                              "do_sample": temperature > 0.0}  # fmt: skip
        if temperature > 0.0:
            kw.update(temperature=float(temperature), top_p=0.9)
        try:
            with self._lock, torch.inference_mode():
                out = self._model.generate(**encoded, **kw)
        except (RuntimeError, ValueError) as exc:
            raise LLMError(f"Local generation failed: {exc}") from exc
        usage.record(n, int(out.shape[-1]) - n)
        return strip_reasoning(str(tok.decode(out[0][n:], skip_special_tokens=True)))

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        text = self._generate(_to_chat(messages), max_tokens, temperature)
        if not text:
            raise LLMError("Local model returned an empty completion.")
        return text

    def stream(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> Iterator[str]:
        yield self.complete(messages, max_tokens, temperature, task)

    def complete_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]], max_tokens: int, temperature: float
    ) -> AssistantTurn:
        text = self._generate(list(messages), max_tokens, temperature, tools=list(tools))
        calls = []
        # Qwen chat templates emit <tool_call>{"name": ..., "arguments": {...}}</tool_call>
        for i, m in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)):
            try:
                obj = json.loads(m.group(1))
                calls.append(ToolCall(f"local-{i}", str(obj["name"]), dict(obj.get("arguments") or {})))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                calls.append(ToolCall(f"local-{i}", "unknown", {}, error=f"invalid tool call: {exc}"))
        content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
        return AssistantTurn(content, calls)


# ─────────────────────────────── Mock ─────────────────────────────────────────


class MockProvider:
    """Deterministic, offline stand-in.

    * control tasks (domain, routing, grading, verifying) get valid control tokens;
    * the agent searches once with the user's question, then finishes with every
      chunk it saw;
    * answers are extractive, labelled, and cite [1].
    """

    name = "mock"

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        usage.record(sum(len(c) for _, c in messages) // 4, 20)
        user = messages[-1][1] if messages else ""
        question = _field(user, ("Query", "Original Query", "Question"))
        if task == "agent_domain_checker":
            return "LEGAL"
        if task == "agent_planner":
            return "SIMPLE"
        if task in {"agent_grader", "web_grader"}:
            return "YES"
        if task == "agent_verifier":
            return "SUPPORTED"
        if task in {"agent_rewriter", "agent_contextualizer"}:
            return question or user
        m = re.search(r"^\[1\][^\n]*\n(.+?)(?:\n\[2\]|\Z)", user, flags=re.S | re.M)
        snippet = " ".join((m.group(1) if m else user).split())[:300]
        return f"{MOCK_PREFIX} Based on the top source: {snippet} [1]"

    def stream(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> Iterator[str]:
        for word in self.complete(messages, max_tokens, temperature, task).split(" "):
            yield word + " "

    def complete_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]], max_tokens: int, temperature: float
    ) -> AssistantTurn:
        usage.record(sum(len(str(m.get("content", ""))) for m in messages) // 4, 20)
        tool_results = [m for m in messages if m.get("role") == "tool"]
        if not tool_results:
            question = next((str(m["content"]) for m in messages if m.get("role") == "user"), "")
            return AssistantTurn("", [ToolCall("mock-1", "search_corpus", {"query": question, "k": 5})])
        ids = re.findall(r"^\[(c\d+)\]", "\n".join(str(m.get("content", "")) for m in tool_results), flags=re.M)
        return AssistantTurn("", [ToolCall("mock-2", "finish", {"evidence": list(dict.fromkeys(ids))})])


def _field(text: str, labels: Sequence[str]) -> str:
    for label in labels:
        m = re.search(rf"^{re.escape(label)}:\s*(.+)$", text, flags=re.MULTILINE)
        if m:
            return m.group(1).strip()
    return ""


# ─────────────────────────────── factory ──────────────────────────────────────

_provider: LLMProvider | None = None
_provider_lock = threading.Lock()


def build_provider(config: Settings) -> LLMProvider:
    choice = config.llm_provider
    if choice == "mock":
        return MockProvider()
    if choice == "groq" or (choice == "auto" and config.groq_key):
        if not config.groq_key:
            raise LLMError("LLM_PROVIDER=groq but GROQ_API_KEY is not set.")
        logger.info("LLM provider: Groq (%s)", config.groq_model)
        return GroqProvider(config.groq_key, config.groq_model, config.groq_timeout)
    if choice in COMPAT_PROVIDERS:
        base_url, key, model, effort = config.compat_endpoint(choice)
        if not key:
            env = "GOOGLE_API_KEY" if choice == "gemini" else f"{choice.upper()}_API_KEY"
            raise LLMError(f"LLM_PROVIDER={choice} but {env} is not set.")
        logger.info("LLM provider: %s (%s)", choice, model)
        return OpenAICompatProvider(
            choice, base_url, key, model, effort, config.llm_timeout,
            max_retries=config.llm_max_retries, rpm=getattr(config, f"{choice}_rpm"),
        )  # fmt: skip
    model_dir = config.local_qwen_model_dir.expanduser()
    if choice == "local" or (choice == "auto" and model_dir.exists()):
        return LocalQwenProvider(str(model_dir), config.device, config.max_input_tokens)
    logger.warning("No GROQ_API_KEY and no local model found - using MOCK LLM provider.")
    return MockProvider()


def get_provider(config: Settings | None = None) -> LLMProvider:
    """Return the process-wide provider, building it on first use."""
    global _provider
    with _provider_lock:
        if _provider is None:
            _provider = build_provider(config or get_settings())
        return _provider


def set_provider(provider: LLMProvider | None) -> None:
    """Override (or reset with None) the process-wide provider. Used by tests and evals."""
    global _provider
    with _provider_lock:
        _provider = provider
