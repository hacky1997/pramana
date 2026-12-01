"""
generate/providers.py - pluggable LLM backends.

  * GroqProvider      - hosted API (default when GROQ_API_KEY is set; fast).
  * LocalQwenProvider - local Hugging Face CausalLM folder (offline, slow on CPU).
  * MockProvider      - deterministic stand-in so the app boots and tests run
                        without credentials. Its output is always labelled.

Every provider raises ``LLMError`` on failure; callers decide the fallback.
Nothing here returns an error *string* as if it were model output.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import utils

logger = utils.get_logger(__name__)

Message = Tuple[str, str]

MOCK_PREFIX = "[MOCK LLM - no GROQ_API_KEY or local model configured]"


class LLMError(RuntimeError):
    """Raised when an LLM backend fails to produce a completion."""


class LLMProvider(Protocol):
    name: str

    def complete(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        temperature: float,
        task: Optional[str] = None,
    ) -> str: ...


def _to_chat(messages: Sequence[Message]) -> List[Dict[str, str]]:
    return [{"role": role, "content": content} for role, content in messages]


# ─────────────────────────────── Groq ─────────────────────────────────────────


class GroqProvider:
    name = "groq"

    def __init__(self, api_key: str, model: str, timeout: float = 60.0) -> None:
        from groq import Groq

        self.model = model
        self._client = Groq(api_key=api_key, timeout=timeout, max_retries=2)

    def complete(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        temperature: float,
        task: Optional[str] = None,
    ) -> str:
        import groq

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=_to_chat(messages),  # type: ignore[arg-type]
                max_tokens=int(max_tokens),
                temperature=float(temperature),
            )
        except groq.APIError as exc:
            raise LLMError(f"Groq request failed ({type(exc).__name__}): {exc}") from exc
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        # Some hosted models emit their reasoning inline; never pass it on as the answer.
        text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).strip()
        if not text:
            raise LLMError("Groq returned an empty completion.")
        return text


# ─────────────────────────────── Local Qwen ───────────────────────────────────


class LocalQwenProvider:
    name = "local"

    def __init__(self, model_dir: str, device: str, max_input_tokens: int = 8192) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(model_dir).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Local model directory not found: {model_dir}")

        self.device = device
        self.max_input_tokens = max_input_tokens
        # transformers generate() is not safe to run concurrently on one model.
        self._lock = threading.Lock()

        logger.info("Loading local model from: %s", path)
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        tokenizer.padding_side = "left"

        dtype = torch.float32
        if device.startswith("cuda") and torch.cuda.is_available():
            dtype = torch.float16
        elif device.startswith("mps") and torch.backends.mps.is_available():
            dtype = torch.float16

        model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, low_cpu_mem_usage=True, torch_dtype=dtype
        )
        model.to(device)
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        logger.info("Local model loaded on %s", device)

    def complete(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        temperature: float,
        task: Optional[str] = None,
    ) -> str:
        import torch

        tok = self._tokenizer
        prompt = tok.apply_chat_template(_to_chat(messages), tokenize=False, add_generation_prompt=True)
        encoded = tok(prompt, return_tensors="pt")
        n_tokens = int(encoded["input_ids"].shape[-1])
        if n_tokens > self.max_input_tokens:
            # Never silently truncate: right-truncation would cut off the question
            # and the assistant tag. Context is already char-capped upstream.
            raise LLMError(f"Prompt is {n_tokens} tokens; limit is {self.max_input_tokens}.")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "repetition_penalty": 1.05,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": tok.eos_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs.update(temperature=float(temperature), top_p=0.9)

        try:
            with self._lock, torch.inference_mode():
                output_ids = self._model.generate(**encoded, **gen_kwargs)
        except (RuntimeError, ValueError) as exc:
            raise LLMError(f"Local generation failed: {exc}") from exc

        text = tok.decode(output_ids[0][n_tokens:], skip_special_tokens=True).strip()
        if not text:
            raise LLMError("Local model returned an empty completion.")
        return text


# ─────────────────────────────── Mock ─────────────────────────────────────────


class MockProvider:
    """Deterministic, offline stand-in. Agent micro-tasks get valid control tokens;
    answer-generation tasks get an explicitly labelled extractive reply."""

    name = "mock"

    def complete(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        temperature: float,
        task: Optional[str] = None,
    ) -> str:
        user = messages[-1][1] if messages else ""
        question = _field(user, ("Query", "Original Query", "Complex Query", "Question", "Legal Question",
                                 "User query", "Comparison request"))
        if task == "agent_domain_checker":
            return "LEGAL"
        if task == "agent_planner":
            return "SIMPLE"
        if task in {"agent_grader", "web_grader"}:
            return "YES"
        if task in {"agent_rewriter", "agent_expander", "agent_expander_v2", "agent_decomposer"}:
            return question or user
        context = user.split("Question:")[0] if "Question:" in user else user
        snippet = re.sub(r"\s+", " ", context).strip()[:400]
        return f"{MOCK_PREFIX} Top retrieved context: {snippet}"


def _field(text: str, labels: Sequence[str]) -> str:
    for label in labels:
        m = re.search(rf"^{re.escape(label)}:\s*(.+)$", text, flags=re.MULTILINE)
        if m:
            return m.group(1).strip()
    return ""


# ─────────────────────────────── factory ──────────────────────────────────────

_provider: Optional[LLMProvider] = None
_provider_lock = threading.Lock()


def build_provider(config: Dict[str, Any]) -> LLMProvider:
    choice = str(config.get("LLM_PROVIDER", "auto")).lower()
    key = str(config.get("GROQ_API_KEY") or "")
    model_dir = str(config.get("LOCAL_QWEN_MODEL_DIR") or "")

    if choice == "mock":
        return MockProvider()
    if choice == "groq" or (choice == "auto" and key):
        if not key:
            raise LLMError("LLM_PROVIDER=groq but GROQ_API_KEY is not set.")
        logger.info("LLM provider: Groq (%s)", config["GROQ_MODEL"])
        return GroqProvider(key, config["GROQ_MODEL"], float(config.get("GROQ_TIMEOUT", 60.0)))
    if choice == "local" or (choice == "auto" and model_dir and Path(model_dir).expanduser().exists()):
        return LocalQwenProvider(model_dir, config["DEVICE"], int(config.get("MAX_INPUT_TOKENS", 8192)))
    if choice != "auto":
        raise LLMError(f"Unknown LLM_PROVIDER={choice!r} (use auto|groq|local|mock).")
    logger.warning("No GROQ_API_KEY and no local model found - using MOCK LLM provider.")
    return MockProvider()


def get_provider(config: Optional[Dict[str, Any]] = None) -> LLMProvider:
    """Return the process-wide provider, building it on first use."""
    global _provider
    with _provider_lock:
        if _provider is None:
            if config is None:
                from config import get_config

                config = get_config()
            _provider = build_provider(config)
        return _provider


def set_provider(provider: Optional[LLMProvider]) -> None:
    """Override (or reset with None) the process-wide provider. Used by tests."""
    global _provider
    with _provider_lock:
        _provider = provider
