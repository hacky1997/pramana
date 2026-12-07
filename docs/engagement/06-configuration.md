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
| `chunk_overlap` | 32 | inherited - testing (reindex) | below |
| `embedding_model` | bge-small-en-v1.5 | inherited (decided on the synthetic corpus) - testing (reindex) | below |
| `fusion_k` | 60 | validated (dev): 10 and 30 worse, 120 no clear difference | `dev/cfg-*-fusion_k-*.json` |
| `resolve_pool` | 20 | validated (dev): 5, 10, 40 no clear difference | `dev/cfg-*-resolve_pool-*.json` |
| `doc_head_chars` | 1500 | validated (dev): 500, 3000 no clear difference | `dev/cfg-*-doc_head_chars-*.json` |
| `lexical_max_terms` | 48 | validated (dev): 16 worse, 32 and 96 no clear difference | `dev/cfg-*-lexical_max_terms-*.json` |
| `route_doc_types` | on | validated (dev): off is worse (IL-TUR recall@10 −5.5 points) | `dev/cfg-*-route_doc_types-*.json` |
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

Reference: the current configuration (`evals/profiles/sweep/base.env`), run twice - identical on all
250 dev questions (retrieval is deterministic at these depths). `python -m evals.decide` applies the
rule above; no tested value was adopted:

| Value | LegalBench-RAG char recall@8 | doc hit@1 | char recall@64 | IL-TUR recall@10 | Decision |
|---|---|---|---|---|---|
| fusion_k 10 | +0.7 | 0.0 | **−2.9 [−5.5, −0.8]** | −0.5 | worse |
| fusion_k 30 | 0.0 | 0.0 | **−1.1 [−2.8, −0.0]** | 0.0 | worse |
| fusion_k 120 | +0.5 | 0.0 | +0.5 | 0.0 | keep |
| resolve_pool 5 / 10 / 40 | ≤ +0.7 | ≤ +0.7 | 0.0 | ≤ +0.3 | keep |
| lexical_max_terms 16 | −0.3 | 0.0 | **−1.9 [−4.3, −0.0]** | +2.2 | worse |
| lexical_max_terms 32 / 96 | 0.0 | 0.0 | 0.0 | +1.1 / +1.8 | keep |
| doc_head_chars 500 / 3000 | −0.1 / −1.1 | −1.3 / −1.3 | −1.0 / −1.3 | +1.6 / +1.0 | keep |
| route_doc_types off | −0.5 | −0.7 | −1.9 | **−5.5 [−8.7, −2.8]** | worse |

Points; bold = interval excludes zero. The defaults hold: the tested alternatives are no better, and
several are worse. Found while preparing the sweep: `doc_head_chars` had no effect on an existing
index at all (the stored heads were never rebuilt) - fixed before measuring it.

### Measurement noise found on the way

Chroma's approximate vector search is not deterministic across processes at very deep result
lists: asked for 600 candidates over the 5,223-chunk clause library, it returned one of two
different sets (3 of 6 runs each). Only the prototype's hybrid retrieval asks that deep (3× the
depth); on ACORD its NDCG@10 is 0.527 or 0.531 between runs. Scoped and dense retrieval (4 of 4
runs) and every LegalBench-RAG / IL-TUR run were identical.
