"""
Tool-calling research agent: ``agent`` (model picks tools) ⇄ ``tools`` (we run them).

Bounded three ways: MAX_AGENT_STEPS model turns, the per-run LLM/token/time
budget, and the model calling ``finish``. Repeated identical tool calls are
answered from the log instead of re-run. Tool output is wrapped as untrusted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from legal_rag.agent.state import AgenticRAGState
from legal_rag.agent.tools import ToolBox, tool_specs
from legal_rag.llm import usage
from legal_rag.llm.prompts import Templates
from legal_rag.llm.providers import LLMError, get_provider
from legal_rag.obs.langfuse import observer
from legal_rag.obs.logging import get_logger
from legal_rag.settings import Settings

logger = get_logger(__name__)

Node = Callable[[AgenticRAGState], dict[str, Any]]

# Calls still needed after the agent stops: answer + verify.
_RESERVE_CALLS = 2

# Any opening or closing tool_result tag inside tool output (case, spaces and "/" vary).
_WRAPPER_TAG_RE = re.compile(r"<(\s*/?\s*tool_result)", re.IGNORECASE)


def wrap_untrusted(text: str) -> str:
    """Wrap tool output for the model, escaping any wrapper tag inside it.

    Tool output carries document and web text. Without escaping, a page containing
    ``</tool_result>`` could end the wrapper early and have what follows read as if it
    came from outside the untrusted block.
    """
    escaped = _WRAPPER_TAG_RE.sub(r"&lt;\1", text)
    return f'<tool_result untrusted="true">\n{escaped}\n</tool_result>'


def make_agent_nodes(config: Settings, toolbox: ToolBox, templates: Templates) -> dict[str, Node]:
    specs = tool_specs(config)
    system = templates["agent_researcher"]["system_prompt"].format(max_steps=config.max_agent_steps)

    def agent(state: AgenticRAGState) -> dict[str, Any]:
        steps = int(state.get("agent_steps", 0))
        messages = list(state.get("agent_messages") or [])
        if not messages:
            question = state["current_query"]
            memory = (state.get("memory_context") or "").strip()
            user = question if not memory else f"{question}\n\n(Conversation so far, for context only:\n{memory})"
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        why = usage.exhausted(reserve_calls=_RESERVE_CALLS)
        if steps >= config.max_agent_steps or why:
            note = why or f"agent step limit ({config.max_agent_steps}) reached"
            return {"agent_messages": messages, "agent_done": True, "budget_note": note}

        try:
            turn = get_provider().complete_with_tools(
                messages, specs, max_tokens=config.agent_turn_max_tokens, temperature=0.0
            )
        except LLMError as exc:
            logger.error("Agent turn failed: %s", exc)
            return {"agent_messages": messages, "agent_done": True, "error": f"agent: {exc}"}

        messages.append(turn.as_message())
        done = not turn.tool_calls  # a plain reply means the model has stopped researching
        return {"agent_messages": messages, "agent_steps": steps + 1, "agent_done": done}

    def tools(state: AgenticRAGState) -> dict[str, Any]:
        messages = list(state.get("agent_messages") or [])
        pool = list(state.get("retrieved_chunks") or [])
        log = list(state.get("tool_log") or [])
        last = messages[-1] if messages else {}
        update: dict[str, Any] = {}
        web_calls = int(state.get("web_search_count", 0))
        seen = {(e["tool"], json.dumps(e["args"], sort_keys=True)): e for e in log}

        for raw in last.get("tool_calls", []):
            name = raw["function"]["name"]
            try:
                args = json.loads(raw["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            key = (name, json.dumps(args, sort_keys=True))
            if key in seen and name != "finish":
                text = f"You already ran {name} with these arguments (step {seen[key]['step']}); see results above."
            elif name != "finish" and usage.time_left() == 0:
                # Out of time: don't start more searches or fetches; the agent turn will stop next.
                text = f"Skipped {name}: the time budget for this question is used up."
                update["budget_note"] = "time budget reached"
            else:
                with observer().tool(name, args) as traced:
                    result = toolbox.run(name, args, pool)
                    traced.update(n_results=result.n_results, error=result.error)
                pool = result.pool
                text = result.text
                entry = {"step": state.get("agent_steps", 0), "tool": name, "args": args, "n_results": result.n_results}
                log.append(entry)
                seen[key] = entry
                if name == "web_search":
                    web_calls += 1
                if result.error:
                    update["error"] = f"tool {name}: {result.error}"
                if result.finished:
                    update["agent_done"] = True
                    update["evidence_ids"] = result.evidence
            messages.append({
                "role": "tool",
                "tool_call_id": raw["id"],
                "content": wrap_untrusted(text),
            })  # fmt: skip

        return {
            "agent_messages": messages,
            "retrieved_chunks": pool,
            "tool_log": log,
            "web_search_count": web_calls,
            **update,
        }

    return {"agent": agent, "tools": tools}
