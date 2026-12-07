# 06 - Configuration: every setting, where its value comes from

A number in a report describes a *configuration*. This page records, for every setting that can
change an answer, whether its value was **validated** by a measurement on real data, or
**inherited** (from the prototype or chosen by hand) and not yet tested. Measured runs read their
configuration only from committed profiles (`evals/profiles/`, `evals/profile.py`); each result
records all behaviour settings and their hash.

## Why this page exists

The first end-to-end attempts silently ran with a developer's `.env` (`MAX_REWRITE_LOOPS=2`; the
default and `.env.example` say 1): the numbers described a configuration no one cloning the
repository gets. And most of the settings that decide what a user sees - how many LLM calls and
seconds a question may use, how much evidence reaches the model - were inherited from a prototype
tuned on 19 synthetic files. This page is the inventory; the sections below are the experiments.

## Decision rule (written before the experiments)

Retrieval settings, no LLM, on the **dev splits only** (150 LegalBench-RAG questions outside both
evaluation samples; 100 IL-TUR cases from the train split):

* **Primary metrics:** LegalBench-RAG char recall@8 (macro over the four sources) and IL-TUR
  recall@10. **Guards:** LegalBench-RAG doc hit@1 and char recall@64.
* Each value is compared with the current value by a paired, source-stratified bootstrap
  (`python -m evals.compare`, 10,000 resamples, seed 0).
* A value is **adopted** only if a primary metric is *better* (95% interval above zero) and no
  primary or guard metric on either dataset is *worse* (interval below zero). Otherwise the current
  value stays, recorded as "tested, no clear difference" (or "worse").
* Many values are compared on 150 + 100 questions, so some apparent wins are luck. Adopted changes
  are therefore confirmed **once** on the held-out evaluation samples (774 + 300); a change that does
  not hold there is reverted and reported.

Agent and LLM settings follow the same rule on a dev sample end to end (next section, once run).

## Inventory

| Setting | Value | Status | Evidence |
|---|---|---|---|
| `retriever` | scoped | validated | 04-improvements.md, `*F1-*`, `*R2-*` |
| `scope_docs` | 1 | validated (dev) | `dev/dev-lbrag-docs{0,1,3,5}.json` |
| `doc_route_margin` | 0.03 | validated (dev) | 04-improvements.md |
| `rerank_model` | none | validated (dev): reranker worse | `dev/dev-lbrag-rerank.json` |
| `chunk_size` | 256 words | validated (dev): 128 worse | `dev/dev-lbrag-chunk128.json` |
| `chunking_strategy` | recursive | inherited | - |
| `chunk_overlap` | 32 | inherited - testing | below |
| `embedding_model` | bge-small-en-v1.5 | inherited (decided on the synthetic corpus) - testing | below |
| `fusion_k` | 60 | inherited (literature default) - testing | below |
| `resolve_pool` | 20 | chosen by hand - testing | below |
| `doc_head_chars` | 1500 | chosen by hand - testing | below |
| `lexical_max_terms` | 48 | chosen by hand - testing | below |
| `route_doc_types` | on | chosen by hand - testing | below |
| `top_k`, `agent_search_k` | 5 | inherited - end to end | next section |
| `run_max_llm_calls` | 24 | inherited - end to end | 66% of the prototype's answers stopped at it (03-baseline.md) |
| `run_timeout_s` | 90 | inherited - end to end | |
| `max_agent_steps` | 6 | inherited - end to end | |
| `max_rewrite_loops` | 1 | inherited - end to end | |
| `verify_answers` | on | inherited - end to end | |
| `max_context_chars` | 12000 | inherited - end to end | |
| `max_new_tokens`, `agent_turn_max_tokens` | 512 | inherited - end to end | |
| `agent_full_rounds`, `agent_digest_chars` | 1, 160 | chosen by hand - end to end | |
| `control_query_chars` | 1500 | chosen by hand - end to end | |
| `temperature` | 0 | inherited (deterministic answers; not tuned) | - |

## Retrieval experiments (dev)

_To be filled from `evals/results/dev/cfg-*.json`._
