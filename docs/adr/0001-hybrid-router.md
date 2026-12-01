# ADR 0001 - Hybrid router: deterministic fast path + tool-calling agent

**Status:** accepted · 2026-12-01

## Context
The original system was a fixed LangGraph workflow (planner → retrieve → grade → rewrite ×2 →
web search). Every question paid for every step, and the LLM could only choose among branches
that were drawn in advance. Comparison and multi-hop questions need several targeted lookups
that a single retrieval pass doesn't do.

## Decision
- Route with **deterministic rules first** (cheap, testable, predictable), the LLM planner only
  for what the rules can't decide.
- **Fast path** for single-fact questions; if the grader rejects the evidence after one rewrite,
  **escalate** to the agent instead of jumping to web search.
- **Agent path**: native tool calling (Groq), own ~100-line loop instead of a framework agent,
  so tools, budgets, dedup and untrusted-output wrapping are explicit and unit-tested.
- The agent only **gathers evidence** and selects it with `finish(evidence)`; a shared answer
  node writes the cited answer, so both paths produce the same citation format and go through
  the same verifier.

## Consequences
- Simple questions cost 3–5 LLM calls; agent questions more, capped by MAX_AGENT_STEPS and the
  per-request budget.
- Behaviour of the agent depends on the model's tool-use quality; the default model was chosen
  because it emits valid tool calls and short control tokens without hidden reasoning (see the
  DECISION comment in `settings.py`).
- Measured effects are recorded in `evals/results/` - no claims here without a results file.
