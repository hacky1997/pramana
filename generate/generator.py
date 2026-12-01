"""
generate/generator.py - local Qwen-based answer generation for the Legal RAG system.

This version removes the OpenAI/TCS proxy client and uses a local
Hugging Face CausalLM model instead.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import utils
from retrieve.retriever import RetrievedChunk, format_context

logger = utils.get_logger(__name__)

Message = Tuple[str, str]
_ModelBundle = Tuple[AutoModelForCausalLM, AutoTokenizer]

# Cache by (resolved_model_path, device)
_model_cache: Dict[tuple, _ModelBundle] = {}


def _resolve_model_path(model_name: Optional[str] = None) -> str:
    """
    Prefer a local model directory over any remote model id.

    Order of precedence:
    1) LOCAL_QWEN_MODEL_DIR
    2) GENERATION_MODEL
    3) GENAI_MODEL
    4) model_name argument
    5) ./Qwen2.5-1.5B-Instruct
    """
    candidates = [
        os.getenv("LOCAL_QWEN_MODEL_DIR"),
        os.getenv("GENERATION_MODEL"),
        os.getenv("GENAI_MODEL"),
        model_name,
        "./Qwen2.5-1.5B-Instruct",
    ]

    for candidate in candidates:
        if not candidate or not str(candidate).strip():
            continue

        path = Path(candidate).expanduser()
        if path.exists():
            return str(path.resolve())

    raise FileNotFoundError(
        "Local Qwen model directory not found. Set LOCAL_QWEN_MODEL_DIR "
        "or GENERATION_MODEL to your Qwen2.5-1.5B-Instruct folder."
    )


def _resolve_device(device: Optional[str] = None) -> str:
    if device and str(device).strip():
        return str(device).strip()
    return os.getenv("DEVICE", "cpu").strip() or "cpu"


def _get_torch_dtype(device: str) -> torch.dtype:
    d = device.lower()
    if d.startswith("cuda") and torch.cuda.is_available():
        return torch.float16
    if d.startswith("mps") and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.float16
    return torch.float32


def _load_model_bundle(model_path: str, device: str) -> _ModelBundle:
    cache_key = (model_path, device)
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    logger.info("Loading local model from: %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    tokenizer.padding_side = "left"

    torch_dtype = _get_torch_dtype(device)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
    )
    model.to(device)
    model.eval()

    # Helpful for generation stability
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        if tokenizer.eos_token_id is not None:
            model.generation_config.eos_token_id = tokenizer.eos_token_id

    _model_cache[cache_key] = (model, tokenizer)
    logger.info("Local Qwen model loaded successfully on %s", device)
    return model, tokenizer


def get_llm_client(model_name: Optional[str] = None, device: Optional[str] = None) -> _ModelBundle:
    """
    Kept for compatibility with the rest of the codebase.
    Returns (model, tokenizer).
    """
    resolved_model_path = _resolve_model_path(model_name)
    resolved_device = _resolve_device(device)
    return _load_model_bundle(resolved_model_path, resolved_device)


def load_prompt_templates(templates_path: str = "prompt_templates.json") -> dict:
    path = Path(templates_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt templates not found: {templates_path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_template(template_name: str, templates: dict) -> dict:
    if template_name not in templates:
        logger.warning(
            "Template '%s' not found. Falling back to 'default_qa'.",
            template_name,
        )
        template_name = "default_qa"
    tmpl = templates[template_name]
    if "system_prompt" not in tmpl or "user_template" not in tmpl:
        raise KeyError(
            f"Template '{template_name}' must contain system_prompt and user_template"
        )
    return tmpl


def _shrink_text_middle(text: str, max_chars: int) -> str:
    """
    Preserve the start and end of a long string.
    Useful when retrieved context becomes too large.
    """
    if len(text) <= max_chars:
        return text

    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n...[TRUNCATED]...\n" + text[-tail:]


def build_messages(
    question: str,
    context: str,
    template_name: str,
    templates: dict,
) -> List[Message]:
    """
    Build a chat message list for local Qwen generation.
    """
    tmpl = _resolve_template(template_name, templates)
    system_text = tmpl["system_prompt"].strip()
    user_text = tmpl["user_template"].format(context=context, question=question).strip()

    # Optional safety guard against extremely long prompts
    max_user_chars = int(os.getenv("MAX_USER_CHARS", "16000"))
    if len(user_text) > max_user_chars:
        user_text = _shrink_text_middle(user_text, max_user_chars)

    return [("system", system_text), ("user", user_text)]


def build_prompt(
    question: str,
    context: str,
    template_name: str,
    templates: dict,
) -> str:
    """
    Compatibility helper for older tests that expect a Phi-3 style prompt string.
    """
    tmpl = _resolve_template(template_name, templates)
    system_text = tmpl["system_prompt"].strip()
    user_text = tmpl["user_template"].format(context=context, question=question).strip()
    return (
        f"<|system|>\n{system_text}\n<|end|>\n"
        f"<|user|>\n{user_text}\n<|end|>\n"
        f"<|assistant|>\n"
    )


def _normalise_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_section_like_answer(answer: str, question: str) -> str:
    """
    Try to turn verbose answers into a concise section-style response when the
    user explicitly asked for only the section / number / clause.
    """
    q = question.lower()
    a = answer.strip()

    patterns = [
        r"\bIPC\s*Section\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bSection\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bArticle\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bClause\s*(\d{1,4}[A-Za-z]?)\b",
        r"\bRule\s*(\d{1,4}[A-Za-z]?)\b",
        r"\b(\d{1,4}[A-Za-z]?)\b",
    ]

    for pat in patterns:
        m = re.search(pat, a, flags=re.IGNORECASE)
        if m:
            token = m.group(1) if m.lastindex else m.group(0)
            token = token.strip()
            if "ipc" in q:
                return f"IPC Section {token}"
            if "section" in q:
                return f"Section {token}"
            if "article" in q:
                return f"Article {token}"
            if "clause" in q:
                return f"Clause {token}"
            return token

    for pat in patterns:
        m = re.search(pat, answer, flags=re.IGNORECASE)
        if m:
            token = m.group(1) if m.lastindex else m.group(0)
            token = token.strip()
            if "ipc" in q:
                return f"IPC Section {token}"
            if "section" in q:
                return f"Section {token}"
            return token

    first_line = a.splitlines()[0].strip() if a else ""
    if not first_line:
        return ""
    first_sentence = re.split(r"(?<=[.!?])\s+", first_line)[0].strip()
    words = first_sentence.split()
    return " ".join(words[: min(len(words), 8)]).strip(" :-;,")


def _apply_answer_style(answer: str, question: str, answer_style: str) -> str:
    style = (answer_style or "normal").lower().strip()

    if style in {"one_word", "one_sentence", "concise", "short"}:
        concise = _extract_section_like_answer(answer, question)
        concise = concise.splitlines()[0].strip()
        concise_words = concise.split()
        if len(concise_words) > 10:
            concise = " ".join(concise_words[:10])
        return concise

    if style in {"brief_reasoning", "reasoned_brief"}:
        lines = [line.strip() for line in answer.splitlines() if line.strip()]
        if len(lines) <= 5:
            return answer.strip()
        return "\n".join(lines[:5]).strip()

    return answer.strip()


def _messages_to_prompt(prompt_or_messages: Union[str, Sequence[Message]], tokenizer: AutoTokenizer) -> str:
    if isinstance(prompt_or_messages, str):
        return prompt_or_messages

    chat_messages = []
    for item in prompt_or_messages:
        if isinstance(item, dict):
            role = str(item.get("role", "user"))
            content = str(item.get("content", ""))
        else:
            role, content = item
        chat_messages.append({"role": role, "content": content})

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    parts = []
    for msg in chat_messages:
        parts.append(f"{msg['role'].upper()}: {msg['content']}")
    parts.append("ASSISTANT:")
    return "\n".join(parts)


def generate_answer(
    prompt_or_messages: Union[str, Sequence[Message]],
    model: str = "deepseek",
    max_tokens: int = 512,
    temperature: float = 0.0,
    **kwargs,
) -> str:
    """
    Generate an answer from a prompt string or a list of chat messages using
    the local Qwen model.
    """
    try:
        model_obj, tokenizer = get_llm_client(model_name=model, device=kwargs.get("device"))
        device = _resolve_device(kwargs.get("device"))

        prompt = _messages_to_prompt(prompt_or_messages, tokenizer)

        max_input_tokens = int(os.getenv("MAX_INPUT_TOKENS", "8192"))
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        generation_kwargs = {
            "max_new_tokens": int(max_tokens),
            "do_sample": bool(temperature and temperature > 0.0),
            "temperature": float(temperature) if temperature and temperature > 0.0 else None,
            "top_p": 0.9 if temperature and temperature > 0.0 else None,
            "repetition_penalty": 1.05,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}

        with torch.inference_mode():
            output_ids = model_obj.generate(**encoded, **generation_kwargs)

        input_len = encoded["input_ids"].shape[-1]
        generated_ids = output_ids[0][input_len:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        if not text:
            # Fallback: decode the full output if the slice is empty
            text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        text = _normalise_whitespace(text)
        return text

    except Exception as e:
        logger.error("Error during local Qwen generation: %s", e)
        return f"ERROR_FALLBACK: {str(e)}"


def rag_answer(
    question: str,
    chunks: List[RetrievedChunk],
    model: str = "deepseek",
    template_name: str = "default_qa",
    templates: Optional[dict] = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    answer_style: str = "normal",
    **kwargs,
) -> dict:
    """
    Compatibility RAG helper used by older parts of the app.
    """
    if templates is None:
        templates = load_prompt_templates("prompt_templates.json")

    context = format_context(chunks)
    messages = build_messages(question, context, template_name, templates)
    answer = generate_answer(
        messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        **kwargs,
    )
    answer = _apply_answer_style(answer, question, answer_style)

    return {
        "question": question,
        "answer": answer,
        "context": context,
        "sources": [chunk.metadata for chunk in chunks],
        "template_used": template_name,
        "model_used": model,
        "answer_style": answer_style,
    }


def load_generator(model_name: str, device: str):
    """
    Preload the local model so startup catches errors early.
    Returns (model, tokenizer) for compatibility.
    """
    try:
        model_obj, tokenizer = get_llm_client(model_name=model_name, device=device)
        return model_obj, tokenizer
    except Exception as exc:
        logger.error("Failed to load local generator: %s", exc)
        raise