# 05 - Hand-over

What the client's team needs to run, change and trust the system after the engagement. Measured
values are in [03 - Baseline](03-baseline.md) and [04 - Improvements](04-improvements.md); the
README's results block is generated from `evals/results/` and checked in CI.

## Runbook

### 1. Build the knowledge base (once, then on every new data release)

```bash
uv sync --extra langfuse
uv run python -m evals.external.legalbench_rag   # downloads + verifies the archive (sha256 pinned),
                                                 # installs 714 documents into data/kb/legalbench/
uv run python -m evals.external.iltur_lsi        # 100 IPC sections into data/kb/ipc/ (Hugging Face login,
                                                 # accept the IL-TUR terms on the Hub first)
uv run python -m evals.external.new_criminal_laws  # BNS, BNSS, BSA into data/kb/{bns,bnss,bsa}/ and IL-TUR
                                                 # restated in the BNS; the four PDFs are downloaded by
                                                 # hand into data/external/bns/ (see the module docstring)
```

Settings for this deployment (`.env`):

```bash
CORPUS_DIR=data/kb
VECTOR_DB_DIR=vector_db_kb
CHROMA_COLLECTION_NAME=legal_kb
INDEX_EVAL_DATASET=evals/datasets/external/legalbench_rag.jsonl
INDEX_EVAL_SUBSET=evals/datasets/legalbench_rag_sample_ids.txt
```

### 2. Index

```bash
uv run legal-rag ingest            # first index: ~15 min for 814 documents on Apple MPS, ~1.1 GB on disk
                                   # (66,396 chunks + the lexical sidecar)
```

Re-running is incremental: unchanged files are skipped by hash; the lexical sidecar
(`VECTOR_DB_DIR/<version>.lexical.sqlite`) follows every write and repairs itself if it drifts.

### 3. Change the model or chunking safely (blue/green)

```bash
CHUNK_SIZE=… legal-rag index build                 # new version beside the live one
legal-rag index eval <new-version>                 # the deployment's own 774 questions, scoped retriever
legal-rag index promote <new-version>              # refused if document hit or recall drops
legal-rag index rollback                           # instant
legal-rag index gc                                 # reclaim disk (keep INDEX_KEEP_VERSIONS)
```

A running server switches to a promoted version on its next request without a restart.

### 4. Measure

```bash
# retrieval (no LLM, ~3 min each)
uv run python -m evals.run --mode retrieval --retriever scoped --profile evals/profiles/kb.env \
  --dataset evals/datasets/external/legalbench_rag.jsonl --subset evals/datasets/legalbench_rag_sample_ids.txt
uv run python -m evals.run --mode retrieval --retriever scoped --profile evals/profiles/kb.env \
  --dataset evals/datasets/external/iltur_lsi_test.jsonl --doc-types penal_code      # also iltur_lsi_bns_test
# end to end (LLM; mind the provider's quota)
uv run python -m evals.run --mode full --profile evals/profiles/kb.env --profile evals/profiles/llm-groq.env \
  --dataset evals/datasets/external/legalbench_rag.jsonl --subset evals/datasets/legalbench_rag_full_ids.txt
uv run python -m evals.report                      # regenerate the README results
```

**Every measurement runs from committed profiles** (`evals/profiles/`, layered left to right on the
code defaults; `evals/profile.py`). With `--profile` the run ignores `.env` except for API keys and
refuses behaviour settings in the shell, so a number in a result file is reproducible from the
repository alone; each result records all ~100 behaviour settings, their hash, the profiles and the
LLM chain, and `--resume` refuses a different configuration. A measured run uses one model and no
fallback: a fallback inside a run mixes models and confounds the comparison. The fallback chain is
for production uptime.

Tune only on the dev splits (`*_dev_ids.txt`); the evaluation samples are for reporting.

### 5. Serve and observe

`legal-rag serve` (or Docker Compose). Langfuse (self-hosted) traces every question, node, LLM call
and tool call with tokens and cost, no prompt text unless `LANGFUSE_CAPTURE_IO=true`
(deploy/DEPLOY.md "Observability"). Prometheus: `rag_llm_tokens_total{provider,model,kind}`,
`rag_llm_calls_total{…,outcome}`, `rag_llm_attempts_total{provider,status}`,
`rag_budget_stops_total`.

## Operational lessons from the engagement

- **Free LLM tiers cannot carry an evaluation, let alone production.** Cerebras returned 402 after
  13 questions and on every call the next day; Mistral's key had no API plan (402); Gemini rate-limited
  after ~30 questions per day. Budget a paid tier for the primary model and keep a fallback.
- **The fallback chain must bench dead providers.** It retried a provider answering 402 on every
  call (fixed: `5c490ce`).
- **Provider APIs change under you.** Gemini began requiring a `thought_signature` round-trip on tool
  calls; every agent run failed until fixed (`59c0740`). Keep a live smoke test per provider in CI
  with a real key (the `integration` tests) and run it on a schedule.
- **Scale exposes what samples hide.** A whole-collection read that worked on 176 chunks crashed at
  66,396 (`881fcbe`).

## Known limits and next steps

1. **Statute identification from facts** stays below the no-retrieval prior at retrieval level
   (16.5% vs 40.2% recall@10): facts don't use statute wording. Next: a statute-aware step - map facts
   to offence elements before retrieving, or train a classifier on IL-TUR's train split (the labels
   are court citations, admissible under AGENTS rule 6).
2. **Precision** is low by construction (~1,500-character chunks vs ~300-character answers). Smaller
   chunks lost more recall than they gained (measured); the next lever is extracting the answer span
   from the retrieved chunk for the citation.
3. **Search latency** rose from ~0.05 s to ~0.35 s p50 (filtered vector queries); negligible next to
   LLM time, but a dedicated vector server with metadata indexes would cut it.
4. **Single instance.** Chroma runs in-process, the rate limiter and ingest queue are in memory. For
   several replicas: a Chroma server (or another vector DB), Redis for limits and jobs.
5. **Answer correctness** is measured as grounding against gold spans, not as legal correctness;
   ContractNLI's entailment labels and CUAD's answer types could add a correctness metric without an
   LLM judge.
