"""
Pluggable LLM backends.

  * GroqProvider: hosted API (default when GROQ_API_KEY is set).
  * OpenAICompatProvider, any OpenAI-compatible API (Cerebras, Gemini, Mistral, OpenAI).
  * LocalQwenProvider, local Hugging Face checkpoint (offline, slow on CPU).
  * MockProvider: deterministic stand-in so the app boots and tests run
                        without credentials. Its answers are always labelled.
  * FallbackProvider: tries LLM_FALLBACK_PROVIDERS in order when one fails.

Hosted APIs share one set of guardrails (``_HostedChatAPI``): attempts bounded by the
run's deadline, transient-only retries, and optional parameters dropped if a model
rejects them.

Every provider raises ``LLMError`` on failure (never returns an error string as
if it were output) and runs each call inside ``meter.llm_call``, which accounts for it
(budget, metrics, trace) however the call ends.
"""

from __future__ import annotations

import contextvars
import json
import re
import threading
import time
import typing
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

from legal_rag.llm import meter, usage
from legal_rag.obs import metrics
from legal_rag.obs.logging import get_logger
from legal_rag.settings import HostedProvider, Settings, get_settings

logger = get_logger(__name__)

Message = tuple[str, str]
T = TypeVar("T")
ChatMessage = dict[str, Any]

MOCK_PREFIX = "[MOCK LLM, no GROQ_API_KEY or local model configured]"


class LLMError(RuntimeError):
    """Raised when an LLM backend fails to produce a completion.

    ``transient``: an outage, timeout or rate limit, where another provider may succeed
    (``FallbackProvider`` then rests the failing one for a while).
    ``unavailable``: the account cannot use the provider at all, bad key, no credit, no access
    (HTTP 401/402/403). Retrying won't help and every call would fail the same way, so the
    fallback chain rests it too."""

    def __init__(self, message: str, *, transient: bool = False, unavailable: bool = False) -> None:
        super().__init__(message)
        self.transient = transient
        self.unavailable = unavailable


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    error: str | None = None  # set when the model emitted unparsable arguments
    # Provider-specific fields of the call, returned unchanged on the next turn. Gemini requires
    # its "extra_content.google.thought_signature" back on every function call (HTTP 400 otherwise).
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AssistantTurn:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)

    def as_message(self) -> ChatMessage:
        msg: ChatMessage = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {**c.extra, "id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in self.tool_calls
            ]  # fmt: skip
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
    or an orphan closing tag whose opening tag was in the prompt template.

    A backstop only: each provider is configured not to return reasoning in the first place
    (Groq ``reasoning_effort``/``reasoning_format``, compatible APIs ``reasoning_effort``, the
    local model ``enable_thinking``). This catches models or endpoints without such a switch."""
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
        extra = {k: v for k, v in (getattr(c, "model_extra", None) or {}).items() if v is not None}
        try:
            args = json.loads(c.function.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            calls.append(ToolCall(c.id, c.function.name, args, extra=extra))
        except (json.JSONDecodeError, ValueError) as exc:
            calls.append(ToolCall(c.id, c.function.name, {}, error=f"invalid arguments: {exc}", extra=extra))
    return calls


# ──────────────────────── hosted APIs: shared guardrails ──────────────────────


_TRANSIENT_STATUS = {408, 409, 429}  # plus every 5xx: the statuses the vendor SDKs themselves retry
# The account can't use the provider (bad key, payment required, forbidden): not worth a retry.
_ACCOUNT_STATUS = {401, 402, 403}


def _retry_after(exc: BaseException | None) -> float | None:
    """Seconds the server asked us to wait (Retry-After, in seconds), if it said."""
    response = getattr(exc, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None  # an HTTP date: fall back to backoff


class _HostedChatAPI:
    """Guardrails shared by every hosted chat-completions API (Groq and each OpenAI-compatible
    endpoint), so a provider or model added later gets them without extra code:

    * **Deadline.** Each attempt's timeout is the configured one cut to the run's remaining
      time, and no retry starts that could not finish before the run's deadline.
    * **Retries** (tenacity) only for transient failures: connection errors, timeouts, 408, 409,
      429 and 5xx, as the vendor SDKs do. Retry-After is honoured; a server asking for a longer
      wait than LLM_RETRY_MAX_WAIT_S fails fast so a fallback provider can answer instead.
      The SDK clients are built with ``max_retries=0``: their own retries would ignore the deadline.
    * **Optional parameters** (the reasoning switches): if a model rejects them with HTTP 400,
      the request is repeated without them and they stay off for this process, with a warning.
      Switching to a model that lacks them therefore degrades instead of failing every call.
    * **Errors.** Every failure, including a connection lost mid-stream, becomes ``LLMError``,
      marked ``transient`` when another attempt or another provider may succeed.
    """

    name: str
    model: str

    def __init__(
        self, sdk: Any, client: Any, optional: dict[str, Any], timeout: float, max_retries: int,
        retry_max_wait: float,
    ) -> None:  # fmt: skip
        from tenacity import wait_random_exponential

        self._sdk = sdk  # groq and openai share one exception hierarchy (same SDK generator)
        self._client = client
        self._optional = {k: v for k, v in optional.items() if v}
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_max_wait = retry_max_wait
        self._backoff = wait_random_exponential(multiplier=0.5, max=retry_max_wait)

    # ── policy ──

    def _transient(self, exc: BaseException) -> bool:
        if isinstance(exc, self._sdk.APIConnectionError):  # includes APITimeoutError
            return True
        if isinstance(exc, self._sdk.APIStatusError):
            return exc.status_code in _TRANSIENT_STATUS or exc.status_code >= 500
        return False

    def _wait(self, state: Any) -> float:
        hint = _retry_after(state.outcome.exception() if state.outcome else None)
        return hint if hint is not None else float(self._backoff(state))

    def _stop(self) -> Any:
        from tenacity import stop_after_attempt, stop_any, stop_before_delay

        retry_max_wait = self._retry_max_wait
        stops: list[Any] = [stop_after_attempt(self._max_retries + 1), lambda s: s.upcoming_sleep > retry_max_wait]
        left = usage.time_left()
        if left is not None:
            stops.append(stop_before_delay(left))  # the retry would not finish before the run's deadline
        return stop_any(*stops)

    def _attempt_timeout(self) -> float:
        left = usage.time_left()
        if left is None:
            return self._timeout
        if left <= 0:
            raise LLMError(f"{self.name}: time budget reached")
        return min(self._timeout, left)

    # ── requests ──

    def _send(self, optional: dict[str, Any], kwargs: dict[str, Any]) -> Any:
        timeout = self._attempt_timeout()
        try:
            resp = self._client.chat.completions.create(model=self.model, **optional, **kwargs, timeout=timeout)
        except self._sdk.APITimeoutError:
            metrics.LLM_ATTEMPTS.labels(self.name, "timeout").inc()
            raise
        except self._sdk.APIConnectionError:
            metrics.LLM_ATTEMPTS.labels(self.name, "connection").inc()
            raise
        except self._sdk.APIStatusError as exc:
            metrics.LLM_ATTEMPTS.labels(self.name, str(exc.status_code)).inc()
            raise
        metrics.LLM_ATTEMPTS.labels(self.name, "ok").inc()
        return resp

    def _attempt(self, kwargs: dict[str, Any]) -> Any:
        optional = self._optional
        try:
            return self._send(optional, kwargs)
        except self._sdk.BadRequestError as exc:
            error = exc
        # Drop the options each error names (Groq names one per error), or all if it names
        # none, until the request goes through. If it never does, they were not the cause.
        # Only options an error named are dropped for good: an error that names none (a
        # malformed tool call, say) may not be about them, so later requests still send them.
        kept, blamed = dict(optional), False
        while kept:
            named = [k for k in kept if k in str(error)]
            blamed = blamed or bool(named)
            kept = {k: v for k, v in kept.items() if k not in named} if named else {}
            try:
                resp = self._send(kept, kwargs)
            except self._sdk.BadRequestError as exc:
                error = exc
                continue
            if not blamed:
                return resp
            logger.warning(
                "%s model %s rejected %s; sending requests without them from now on (%s)",
                self.name, self.model, sorted(set(optional) - set(kept)), error,
            )  # fmt: skip
            self._optional = kept
            return resp
        raise error

    def _create(self, call: meter.Call, **kwargs: Any) -> Any:
        from tenacity import Retrying, retry_if_exception

        def log_retry(state: Any) -> None:
            exc = state.outcome.exception() if state.outcome else None
            logger.warning("%s attempt %d failed (%s); retrying in %.1fs", self.name, state.attempt_number,
                           type(exc).__name__, state.upcoming_sleep)  # fmt: skip

        retrying = Retrying(
            stop=self._stop(), wait=self._wait, retry=retry_if_exception(self._transient),
            before_sleep=log_retry, reraise=True,
        )  # fmt: skip
        try:
            return retrying(self._attempt, kwargs)
        except self._sdk.APIError as exc:
            status = getattr(exc, "status_code", None)
            raise LLMError(
                f"{self.name} request failed ({type(exc).__name__}): {exc}",
                transient=self._transient(exc),
                unavailable=status in _ACCOUNT_STATUS,
            ) from exc
        except TypeError as exc:
            # SDK/parameter mismatch: surface as an LLM failure so the graph still terminates.
            logger.exception("%s client rejected the request parameters", self.name)
            raise LLMError(f"{self.name} client error: {exc}") from exc
        finally:
            call.attempts = int(retrying.statistics.get("attempt_number", 0))

    def _guard_stream(self, resp: Any, deltas: Iterator[str]) -> Iterator[str]:
        """Text deltas without reasoning blocks. Errors while reading (the SDKs do not wrap
        transport errors raised mid-stream) become LLMError; the run's deadline stops it."""
        import httpx

        try:
            for text in _drop_think(deltas):
                if usage.time_left() == 0:  # each read waits at most the time that was left
                    raise LLMError(f"{self.name}: time budget reached while streaming")
                yield text
        except (self._sdk.APIError, httpx.HTTPError) as exc:
            raise LLMError(f"{self.name} stream failed ({type(exc).__name__}): {exc}", transient=True) from exc
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _first_message(resp: Any, name: str) -> Any:
        if not getattr(resp, "choices", None):
            raise LLMError(f"{name} returned no choices.")
        return resp.choices[0].message

    def _text(self, resp: Any) -> str:
        text = strip_reasoning(self._first_message(resp, self.name).content or "")
        if not text:
            raise LLMError(f"{self.name} returned an empty completion.")
        return text

    def _usage_of_chunk(self, chunk: Any) -> Any:
        """Usage carried by a stream chunk, if any (OpenAI-style: on the last chunk, or a running
        total on every chunk; the last one seen wins)."""
        return getattr(chunk, "usage", None)

    def _stream_options(self) -> dict[str, Any]:
        return {"stream_options": {"include_usage": True}}

    # ── the three call shapes, each metered ──

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        chat = _to_chat(messages)
        with meter.llm_call(self.name, self.model, "complete", chat, task=task) as call:
            resp = self._create(call, messages=chat, max_tokens=int(max_tokens), temperature=float(temperature))
            call.set_usage(getattr(resp, "usage", None))
            call.finish_reason = _finish_reason(resp)
            text = self._text(resp)
            call.add_text(text)
            return text

    def stream(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> Iterator[str]:
        chat = _to_chat(messages)
        with meter.llm_call(self.name, self.model, "stream", chat, task=task) as call:
            resp = self._create(
                call, messages=chat, max_tokens=int(max_tokens), temperature=float(temperature), stream=True,
                **self._stream_options(),
            )  # fmt: skip

            def deltas() -> Iterator[str]:
                for chunk in resp:
                    call.set_usage(self._usage_of_chunk(chunk))
                    if chunk.choices:
                        choice = chunk.choices[0]
                        call.finish_reason = getattr(choice, "finish_reason", None) or call.finish_reason
                        text = choice.delta.content or ""
                        call.add_text(text)
                        yield text

            yield from self._guard_stream(resp, deltas())

    def complete_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]], max_tokens: int, temperature: float
    ) -> AssistantTurn:
        with meter.llm_call(self.name, self.model, "tools", messages, tools, task="agent") as call:
            resp = self._create(
                call, messages=list(messages), tools=list(tools), tool_choice="auto",
                max_tokens=int(max_tokens), temperature=float(temperature),
            )  # fmt: skip
            call.set_usage(getattr(resp, "usage", None))
            call.finish_reason = _finish_reason(resp)
            msg = self._first_message(resp, self.name)
            turn = AssistantTurn(strip_reasoning(msg.content or ""), _parse_tool_calls(msg.tool_calls or []))
            call.add_text(turn.content + json.dumps([vars(c) for c in turn.tool_calls], default=str))
            return turn


def _finish_reason(resp: Any) -> str | None:
    choices = getattr(resp, "choices", None)
    return getattr(choices[0], "finish_reason", None) if choices else None


# ─────────────────────────────── Groq ─────────────────────────────────────────


class GroqProvider(_HostedChatAPI):
    name = "groq"

    def __init__(
        self, api_key: str, model: str, timeout: float = 60.0,
        reasoning_effort: str | None = None, reasoning_format: str | None = None,
        max_retries: int = 2, retry_max_wait: float = 10.0,
    ) -> None:  # fmt: skip
        import groq

        self.model = model
        optional = {"reasoning_effort": reasoning_effort, "reasoning_format": reasoning_format}
        client = groq.Groq(api_key=api_key, timeout=timeout, max_retries=0)
        super().__init__(groq, client, optional, timeout, max_retries, retry_max_wait)

    def _usage_of_chunk(self, chunk: Any) -> Any:
        # Groq reports a stream's usage on its last chunk, under x_groq.usage.
        x_groq = getattr(chunk, "x_groq", None)
        return getattr(x_groq, "usage", None) if x_groq is not None else None

    def _stream_options(self) -> dict[str, Any]:
        return {}


# ─────────────────────────── OpenAI-compatible ────────────────────────────────


class OpenAICompatProvider(_HostedChatAPI):
    """Any endpoint that speaks the OpenAI chat-completions API with tool calling
    (Cerebras, Gemini, Mistral, OpenAI, …). Endpoint, model and reasoning effort
    come from settings; see ``Settings.provider_spec``."""

    def __init__(
        self, name: str, base_url: str, api_key: str, model: str,
        reasoning_effort: str | None = None, timeout: float = 60.0,
        max_retries: int = 2, rpm: int | None = None, retry_max_wait: float = 10.0,
    ) -> None:  # fmt: skip
        import openai

        self.name = name
        self.model = model
        client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        super().__init__(openai, client, {"reasoning_effort": reasoning_effort}, timeout, max_retries, retry_max_wait)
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
            left = usage.time_left()
            if left is not None and wait >= left:
                raise LLMError(f"{self.name}: next request slot is after the time budget", transient=True)
            self._next_at = max(now, self._next_at) + self._interval
        if wait > 0:
            time.sleep(wait)

    def _create(self, call: meter.Call, **kwargs: Any) -> Any:
        self._pace()
        if self.name == "openai" and "max_tokens" in kwargs:
            # OpenAI's current models reject max_tokens; max_completion_tokens works on all of them.
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
        return super()._create(call, **kwargs)


HOSTED_PROVIDERS = typing.get_args(HostedProvider)


# ─────────────────────────────── Local Qwen ───────────────────────────────────


class LocalQwenProvider:
    """Local chat model. Tool calling uses the model's chat template; streaming
    yields the full completion at once (no token streaming)."""

    name = "local"

    def __init__(
        self, model_dir: str, device: str, max_input_tokens: int = 8192, enable_thinking: bool = False
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(model_dir).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Local model directory not found: {model_dir}")
        self.device = device
        self.model = path.name
        self.max_input_tokens = max_input_tokens
        self.enable_thinking = enable_thinking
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

    def _generate(
        self, call: meter.Call, chat: list[ChatMessage], max_tokens: int, temperature: float, **template_kw: Any
    ) -> str:
        import torch

        left = usage.time_left()
        if left == 0:
            raise LLMError("local: time budget reached")
        tok = self._tokenizer
        try:
            prompt = tok.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking, **template_kw
            )
            encoded = tok(prompt, return_tensors="pt")
        except (ValueError, TypeError, KeyError) as exc:  # template or tokenizer rejected the chat
            raise LLMError(f"Local prompt could not be built: {exc}") from exc
        n = int(encoded["input_ids"].shape[-1])
        if n > self.max_input_tokens:
            raise LLMError(f"Prompt is {n} tokens; limit is {self.max_input_tokens}.")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        kw: dict[str, Any] = {"max_new_tokens": int(max_tokens), "pad_token_id": tok.pad_token_id,
                              "do_sample": temperature > 0.0}  # fmt: skip
        if temperature > 0.0:
            kw.update(temperature=float(temperature), top_p=0.9)
        if left is not None:
            kw["max_time"] = left  # transformers stops generating at this many seconds
        try:
            with self._lock, torch.inference_mode():
                out = self._model.generate(**encoded, **kw)
        except (RuntimeError, ValueError) as exc:
            raise LLMError(f"Local generation failed: {exc}") from exc
        call.set_counts(n, int(out.shape[-1]) - n)
        return strip_reasoning(str(tok.decode(out[0][n:], skip_special_tokens=True)))

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        chat = _to_chat(messages)
        with meter.llm_call(self.name, self.model, "complete", chat, task=task) as call:
            text = self._generate(call, chat, max_tokens, temperature)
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
        with meter.llm_call(self.name, self.model, "tools", messages, tools, task="agent") as call:
            text = self._generate(call, list(messages), max_tokens, temperature, tools=list(tools))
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
    model = "mock"

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        with meter.llm_call(self.name, self.model, "complete", messages, task=task) as call:
            text = self._answer(messages, task)
            call.add_text(text)  # no usage report: the meter estimates and flags it
            return text

    @staticmethod
    def _answer(messages: Sequence[Message], task: str | None) -> str:
        user = messages[-1][1] if messages else ""
        question = _field(user, ("Query", "Original Query", "Question"))
        if task == "self_check_input":  # guardrails/config.yml: "Should it be blocked?"
            return "No"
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
        with meter.llm_call(self.name, self.model, "tools", messages, tools, task="agent") as call:
            turn = self._agent_turn(messages)
            call.add_text(json.dumps([vars(c) for c in turn.tool_calls], default=str))
            return turn

    @staticmethod
    def _agent_turn(messages: Sequence[ChatMessage]) -> AssistantTurn:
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


# ─────────────────────────────── Fallback ─────────────────────────────────────


class FallbackProvider:
    """LLM_FALLBACK_PROVIDERS: when a provider fails, the next one in the chain answers.

    A provider that failed transiently (outage, timeouts, rate limit) is skipped for
    LLM_FALLBACK_COOLDOWN_S, so later requests don't each wait for it to fail again (a simple
    circuit breaker); if every provider is resting, all are tried anyway. Nothing is retried
    once the run is out of time. A stream fails over only before its first token: after that
    the text is already on the user's screen, so the error is the caller's to handle.
    """

    def __init__(self, providers: Sequence[LLMProvider], cooldown_s: float) -> None:
        self._providers = list(providers)
        self._cooldown = cooldown_s
        self._resting_until = [0.0] * len(self._providers)
        self._lock = threading.Lock()
        # The chain ("groq>cerebras"); the provider that answered a run is in its usage (answered_by).
        self.name = ">".join(p.name for p in self._providers)

    def _order(self) -> list[tuple[int, LLMProvider]]:
        now = time.monotonic()
        with self._lock:
            ready = [(i, p) for i, p in enumerate(self._providers) if self._resting_until[i] <= now]
        return ready or list(enumerate(self._providers))

    def _failed(self, i: int, exc: LLMError, errors: list[str]) -> bool:
        """Record a failure; True if the next provider should be tried."""
        errors.append(f"{self._providers[i].name}: {exc}")
        if exc.transient or exc.unavailable:
            with self._lock:
                self._resting_until[i] = time.monotonic() + self._cooldown
        if usage.time_left() == 0:
            return False
        logger.warning("LLM provider %s failed (%s); trying the next one", self._providers[i].name, exc)
        return True

    def _first_success(self, call: Callable[[LLMProvider], T]) -> T:
        errors: list[str] = []
        for i, p in self._order():
            try:
                return call(p)
            except LLMError as exc:
                if not self._failed(i, exc, errors):
                    break
        raise LLMError("every LLM provider failed: " + " | ".join(errors), transient=True)

    def complete(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> str:
        return self._first_success(lambda p: p.complete(messages, max_tokens, temperature, task))

    def complete_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, Any]], max_tokens: int, temperature: float
    ) -> AssistantTurn:
        return self._first_success(lambda p: p.complete_with_tools(messages, tools, max_tokens, temperature))

    def stream(
        self, messages: Sequence[Message], max_tokens: int, temperature: float, task: str | None = None
    ) -> Iterator[str]:
        errors: list[str] = []
        for i, p in self._order():
            deltas = iter(p.stream(messages, max_tokens, temperature, task))
            try:
                first = next(deltas, None)
            except LLMError as exc:
                if not self._failed(i, exc, errors):
                    break
                continue
            if first is not None:
                yield first
                yield from deltas
            return
        raise LLMError("every LLM provider failed: " + " | ".join(errors), transient=True)


# ─────────────────────────────── factory ──────────────────────────────────────

_provider: LLMProvider | None = None
_provider_lock = threading.Lock()
# A provider the caller chose for one request (API: ChatRequest.llm_provider), built once per name.
_chosen: contextvars.ContextVar[LLMProvider | None] = contextvars.ContextVar("llm_chosen", default=None)
_named: dict[str, LLMProvider] = {}


def _build_named(choice: str, config: Settings) -> LLMProvider:
    """One configured provider by name; LLMError if its key or model is missing."""
    if choice in HOSTED_PROVIDERS:
        spec = config.provider_spec(typing.cast(HostedProvider, choice))
        if not spec.api_key:
            raise LLMError(f"LLM_PROVIDER={choice} but {spec.key_env} is not set.")
        logger.info("LLM provider: %s (%s)", choice, spec.model)
        if spec.base_url is None:  # Groq: its own SDK and endpoint
            return GroqProvider(
                spec.api_key, spec.model, spec.timeout, spec.reasoning_effort, spec.reasoning_format,
                max_retries=config.llm_max_retries, retry_max_wait=config.llm_retry_max_wait_s,
            )  # fmt: skip
        return OpenAICompatProvider(
            choice, spec.base_url, spec.api_key, spec.model, spec.reasoning_effort, spec.timeout,
            max_retries=config.llm_max_retries, rpm=spec.rpm, retry_max_wait=config.llm_retry_max_wait_s,
        )  # fmt: skip
    if choice == "local":
        model_dir = config.local_qwen_model_dir.expanduser()
        if not model_dir.exists():
            raise LLMError(f"Local model directory not found: {model_dir}")
        return LocalQwenProvider(str(model_dir), config.device, config.max_input_tokens, config.local_enable_thinking)
    raise LLMError(f"Unknown LLM provider {choice!r}.")


def _build_primary(config: Settings) -> LLMProvider:
    choice = config.llm_provider
    if choice == "mock":
        return MockProvider()
    if choice != "auto":
        return _build_named(choice, config)
    if config.provider_spec("groq").api_key:
        return _build_named("groq", config)
    if config.local_qwen_model_dir.expanduser().exists():
        return _build_named("local", config)
    logger.warning("No GROQ_API_KEY and no local model found, using MOCK LLM provider.")
    return MockProvider()


def build_provider(config: Settings) -> LLMProvider:
    """The configured provider, wrapped with LLM_FALLBACK_PROVIDERS when any are usable.
    A fallback without its key is skipped with a warning (startup does not fail)."""
    primary = _build_primary(config)
    if isinstance(primary, MockProvider):
        return primary  # no credentials: stay on the labelled mock
    chain = [primary]
    for choice in config.llm_fallback_providers:
        if choice == primary.name:
            continue
        try:
            chain.append(_build_named(choice, config))
        except (LLMError, OSError, ValueError) as exc:  # missing key, model folder or bad model files
            logger.warning("Fallback LLM provider %s is not usable: %s", choice, exc)
    if len(chain) == 1:
        return primary
    logger.info("LLM fallback chain: %s", " > ".join(p.name for p in chain))
    return FallbackProvider(chain, config.llm_fallback_cooldown_s)


def available_providers(config: Settings) -> list[str]:
    """The hosted providers with a key: the ones a request may choose."""
    return [n for n in HOSTED_PROVIDERS if config.provider_spec(typing.cast(HostedProvider, n)).api_key]


@contextmanager
def use_provider(name: str | None, config: Settings) -> Iterator[None]:
    """Within the block (this context only), ``get_provider`` returns the named provider alone,
    without the fallback chain, so the answer comes from the model the user chose. None: the
    configured provider and its fallbacks."""
    if name is None:
        yield
        return
    with _provider_lock:
        if name not in _named:
            _named[name] = _build_named(name, config)
        chosen = _named[name]
    token = _chosen.set(chosen)
    try:
        yield
    finally:
        _chosen.reset(token)


def get_provider(config: Settings | None = None) -> LLMProvider:
    """Return the provider chosen for this request, else the process-wide one (built on first use)."""
    global _provider
    if (chosen := _chosen.get()) is not None:
        return chosen
    with _provider_lock:
        if _provider is None:
            _provider = build_provider(config or get_settings())
        return _provider


def set_provider(provider: LLMProvider | None) -> None:
    """Override (or reset with None) the process-wide provider. Used by tests and evals."""
    global _provider
    with _provider_lock:
        _provider = provider
        _named.clear()
