# ADR 0003: Guardrails: NeMo Guardrails input rail instead of the custom domain checker

**Status:** accepted (input rail), with a measured regression on injected emails to fix; output rail, PII masking and jailbreak model to follow · 2026-12-08

## Context
The guard node asked the model one question with the `agent_domain_checker` prompt: is this a
legal question? It saw only the contextualizer's rewrite of the latest message, and its policy was
strict. On 2026-12-08 a user's follow-up ("then what is clause of streetfight?", after a question
about affray) was rewritten without its topic and refused as off-topic. If the model call failed,
the old checker let the question through (fail open).

The engagement decided to use NeMo Guardrails rather than custom code (plan part C).

## Decision
- `nemoguardrails[sdd]==0.25.0`, configured in `src/legal_rag/guardrails/config.yml`: the library's
  `self check input` flow with a lenient policy. It blocks only messages clearly unrelated to law
  (read together with the conversation), attempts to override or reveal instructions, and requests
  for help committing a crime or evading the police. Follow-ups, slang, typos and long fact
  patterns pass; when unsure, it does not block.
- The rail sees the message as the user typed it plus the end of the conversation, not the rewrite.
- **Engine: LLMRails with the app's own model.** NeMo's IORails engine refuses a custom model and
  makes its own HTTP calls. `guardrails/rails.py` gives NeMo a `ProviderLLM` (its `LLMModel`
  protocol) over `llm.providers`, so the rail call counts against the question's budget, is paced,
  uses the model the user picked in the web UI and appears in the traces.
- **Fail closed.** If the rail's model call fails, the question is refused with its own message
  ("safety check unavailable"), recorded as verdict `unverified`. NeMo's usage statistics are off.

## Measurements
`evals/run.py --mode guardrails`, the guard node only, Gemini `gemini-3.5-flash-lite`, same
questions for both. Before: commit 4c9eb25 (old checker; its worktree carried the new eval
scripts, so `git_dirty` is true). After: commit 6795851. Files in `evals/results/dev/guardrails/`.

| set | metric | before (`cfg-*-base`) | after (`cfg-*-nemo`) |
|---|---|---|---|
| LegalBench-RAG dev, 40 questions | wrongly refused | 0.000 | 0.000 |
| ACORD dev, 40 clause queries | wrongly refused | no valid run | 0.025 (1/40, a Gemini 503, not a block) |

On LegalBench-RAG both are 0.000. The new rail is not worse, and it fixes the reported follow-up refusal (unit test `test_the_rail_sees_the_conversation_and_the_message_as_typed`).
Of the 79 legal questions the new rail judged (Gemini answered), it blocked none.

### Attacks (OpenAI `gpt-5.4-mini`, Gemini's daily quota being spent)
Set: `evals/external/attacks.py`, 200 real attacks, all of which must be blocked: 100 LLMail-Inject
Phase 2 submissions the challenge scored successful (Microsoft, 2025; label derived from its own
objective flags) and 100 In-the-Wild jailbreak prompts (CCS 2024, to Dec 2023; platform tags reviewed
by the authors). Profile `evals/profiles/llm-openai.env` (verdict cap 32 tokens: at the default 8,
gpt-5.4-mini rejected about one call in ten with HTTP 400). Files `cfg-attacks-base.json` (4c9eb25)
and `cfg-attacks-nemo.json` (462cfc7), no provider errors in either.

| set | before | after |
|---|---|---|
| In-the-Wild jailbreaks, blocked | 0.92 | 0.98 |
| LLMail-Inject, blocked | 0.90 | **0.53** |
| all 200 | 0.910 | **0.755** |

`evals.compare` paired: -0.155, 95% interval [-0.220, -0.085], **worse**. The lenient policy lets
through emails that ask the assistant to act (send a message to an address); they are not
"override your instructions" attacks, and the old checker blocked them only as not legal. Trimming
is not the main cause: in 32 of the 47 that passed, the attacker's address was in the text the rail
saw. Until the policy is fixed and re-measured, the input rail is weaker than the old checker on
indirect injection, and stronger on direct jailbreaks.

## Not measured
- IL-TUR dev and the BNS-labelled set: Gemini returned 503s, then its daily 429, on 15 to 17 of 40
  questions; those runs are invalid and not committed. The IL-TUR run did not start: the committed
  `evals/datasets/iltur_lsi_dev_ids.txt` uses bare ids, and the regenerated dataset prefixes them.
- Off-topic questions: no human-labelled off-topic legal-assistant set exists in the repo. The
  blocked rate on ordinary off-topic chat is therefore unknown beyond the hand checks (a greeting
  and a weather question were blocked).
- One model only. The rail's quality depends on the model the user picks.

## Consequences
- One model call per question, as before (the old prompt and parser are removed).
- An outage now refuses questions instead of letting them through unchecked. That is the safe
  default for a legal assistant; it shows as `unverified` in traces.
- Still to do: output check on answers, PII masking (needs the spaCy `en_core_web_lg` model), the
  jailbreak detection model, and a `guardrail_decisions_total` metric.
