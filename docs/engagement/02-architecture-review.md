# 02 - Architecture review

Review of the prototype as it stood at commit `cbd65ef`, against the real workload defined in
[01 - Discovery](01-discovery.md): 814 documents / ≈ 80 M characters (≈ 55 k chunks at the current
settings) instead of 19 synthetic files / 246 KB / 176 chunks, and questions taken from human-
annotated benchmarks instead of questions written for the corpus.

Severity: **S1** wrong answers or unbounded cost on real data · **S2** degrades quality, scale or
operability · **S3** hygiene. Every finding has evidence (file:line at `cbd65ef`), the user-visible
impact, and the remedy that the engagement will implement *and measure* (see
[03 - Baseline](03-baseline.md) and [04 - Improvements](04-improvements.md)).

## What is already production-grade (keep)

- **Bounded execution.** Per-question budgets on calls, tokens and wall time, enforced before every
  LLM call; every LLM call metered in one chokepoint, failed and abandoned calls included
  (`llm/meter.py`, `llm/usage.py`).
- **Provider resilience.** Deadline-aware retries for transient errors only, Retry-After honoured,
  fallback chain with a cooldown breaker (`llm/providers.py`).
- **Grounding discipline.** Deterministic citation check, then an LLM verifier with one bounded retry;
  unverifiable drafts are replaced by an explicit message (`agent/answer.py`).
- **Index lifecycle.** Fingerprinted, versioned indexes with build → eval → promote under a strict
  quality gate, instant rollback, hot swap in the server (`ingest/versions.py`, `api/service.py`).
- **Operations.** Typed settings, auth, rate limits, body limits, structured logs, Prometheus,
  Langfuse traces without prompt text, admin upload API with one writer.
- **Evaluation discipline.** Provenance on every dataset row, results files with git SHA and dataset
  hash, a CI quality gate.

The gaps below are almost all about **retrieval and context on real data**, which the synthetic
corpus could not expose.

## Findings

### F1 (S1) - Agent prompt grows quadratically with steps
- **Evidence.** `agent_messages` is copied and appended on every step and resent in full on every
  `complete_with_tools` call (`agent/agent_loop.py:53,66,73,78,115-125`; `agent/state.py:48`). A
  tool result carries up to 8 chunks × 900 chars (`agent/tools.py:24,188`; `settings.py:166-167`).
  Nothing trims history; only the run budget (24 calls / 60 k tokens / 90 s) stops it.
- **Impact.** Observed live: 46,826 prompt tokens for one question that ended "no answer" after
  hitting the 6-step limit. Cost scales with steps², and late steps see the most noise.
- **Remedy.** Keep the newest tool result in full, replace older ones with a digest (chunk ids,
  source, first line); cap the message list in tokens.

### F2 (S1) - No document-scoped retrieval
- **Evidence.** One global dense search; no metadata filter anywhere on the query path
  (`retrieval/search.py:84-105`); the API exposes none.
- **Impact.** Every benchmark question names one document among hundreds built from the same
  templates (462 contracts, 150 merger agreements). Global top-k returns the right *kind* of clause
  from the *wrong* contract - a confidently wrong answer.
- **Remedy.** Document catalogue + document cards; resolve the named document first, then search
  within it (`where={"source": {"$in": …}}`), falling back to global search when no document is
  named. Expose a `sources` filter on the API and a scoping tool to the agent.

### F3 (S1) - "Hybrid" retrieval is not hybrid
- **Evidence.** BM25 is rebuilt per query over only the dense top 15–30 candidates
  (`retrieval/search.py:66-78,173`; pool `max(top_k·3, 15)`, `settings.py:163-164`); its IDF comes
  from those few chunks. `reciprocal_rank_fusion` exists but is unused (`search.py:137`).
- **Impact.** Exact legal terms (party names, defined terms, section numbers) that dense search
  ranks below 15–30 can never be recovered - exactly the cases lexical search exists for.
- **Remedy.** A real lexical index over the whole corpus (SQLite FTS5, BM25), fused with dense
  results by RRF.

### F4 (S1) - Chunks lose their position and their original text
- **Evidence.** Chunk metadata has no character offsets (`ingest/pipeline.py:164-167`); text is
  rewritten by cleaning (`ingest/readers.py:74-80`), heading re-flow (`ingest/chunking.py:53`) and a
  space-join merge (`chunking.py:168-193`), so offsets cannot be recovered.
- **Impact.** A citation cannot point to an exact place in the source document (the users' core
  need), and the system cannot be scored against span-level gold at all.
- **Remedy.** Chunkers emit `(start, end)` into the raw text; stored chunk text is exactly
  `raw[start:end]`; offsets and `doc_type` stored in metadata. Span-overlap metrics in the evals.

### F5 (S2) - Full-collection scans on hot and operational paths
- **Evidence.** `collection.get()` with no filter in `ProvisionIndex._refresh` (`agent/tools.py:133`,
  its docstring: "Past ~100k chunks, move this"), the admin listing (`api/admin.py:170`), after every
  upload job (`api/ingest_worker.py:155`), the orphan sweep of every ingest (`ingest/pipeline.py:310`),
  and the eval label space (`evals/run.py:292`).
- **Impact.** At ≈ 55 k chunks the provision index holds the whole corpus text in memory per
  process and every refresh rescans it; uploads and ingests pay O(corpus) each.
- **Remedy.** The FTS5 sidecar doubles as a document catalogue (source, title, type, chunk count,
  hash); provision lookup becomes an FTS query; the scans read the catalogue.

### F6 (S2) - Ingestion is not built for long documents or volume
- **Evidence.** One upsert per file with all its chunks (`ingest/pipeline.py:177-179`) - a 1 M-char
  merger agreement is ≈ 700 chunks in one call, near Chroma's maximum batch; no cross-file
  embedding batches; strictly sequential (`pipeline.py:295-304`). Chunk size is counted in **words**
  (`chunking.py:136,160,175`) while the embedder truncates at 512 **tokens**; separators are tuned
  to the synthetic corpus (`chunking.py:113-123`).
- **Impact.** Slow builds, risk of oversize batches, chunks the embedder silently truncates.
- **Remedy.** Upserts in slices ≤ `get_max_batch_size()`; embedding batched; structure-aware
  chunking measured as an experiment.

### F7 (S2) - Provision recognition is narrow and inexact
- **Evidence.** `\b(section|ipc|article|clause|rule)\s*(\d+[a-z]?)\b` (`retrieval/search.py:42`):
  "Section 4.2" → "4" (then matches every Section 4.x); misses `s. 420`, `u/s 420`, `Sec.`, `§`,
  Roman numerals ("Article IV"), "120-B" → "120". The router counts references with the same regex
  (`agent/router.py:30`).
- **Impact.** Wrong boosts on contracts (dotted numbering everywhere), missed statute references.
- **Remedy.** A tested reference parser covering dotted/sub-clause numbering, abbreviations, `§`,
  hyphenated and Roman forms.

### F8 (S2) - Prompts and code paths assume the old corpus
- **Evidence.** The researcher prompt describes "Indian case files and short doctrine notes"
  (`llm/templates.json:53`); every answer template's example is "Section 420 IPC"
  (`templates.json:5-23`); IPC-only shortcuts run for every question (`agent/fast_path.py:91-121`);
  `evals/derive.py` only parses the synthetic format.
- **Impact.** The model is primed for the wrong documents; statute-specific post-processing can
  mangle contract answers.
- **Remedy.** Corpus-neutral prompts describing the knowledge base by document type; statute
  shortcuts only for statute questions.

### F9 (S2) - Context trimming drops the middle
- **Evidence.** `shrink_text_middle` keeps head and tail of the evidence block
  (`llm/prompts.py:43-49,65`) at 12,000 chars; evidence is up to 8 chunks.
- **Impact.** The 3rd–6th ranked chunks - often the cited ones - are cut first.
- **Remedy.** Trim by rank: drop the lowest-ranked chunks whole.

### F10 (S2) - Long inputs are rejected or silently truncated
- **Evidence.** `MAX_QUERY_CHARS=2000` (`settings.py:217`, `api/schemas.py:17`) rejects real fact
  patterns with 422; the query is passed untrimmed to every control call
  (`llm/prompts.py:64-67`) and the embedder cuts it at ≈ 512 tokens without notice.
- **Impact.** IL-TUR-style questions cannot be asked through the API; control calls pay for the
  whole fact pattern several times.
- **Remedy.** Raise the API limit; trim the query for control calls; embed long queries with an
  explicit head-and-key-sentences cut.

### F11 (S2) - The evaluation suite cannot detect real regressions
- **Evidence.** 44 derived items from the synthetic corpus (`evals/datasets/derived.jsonl`); gate
  tolerances calibrated for 44 items (`evals/gate.py:21-33`); passage matching is quote-substring or
  whole-document only (`evals/metrics.py:31-37`).
- **Impact.** The quality gate guards a toy; nothing measures span precision, document targeting or
  per-document-type behaviour.
- **Remedy.** LegalBench-RAG (span-level, 4 document types) and IL-TUR as the evaluation suites,
  stratified samples with fixed seeds, per-source reporting, CIs.

### F12 (S3) - Dead code and stale artefacts
- **Evidence.** `research/` imports modules that no longer exist (`research/Experiments/*.py`,
  `research/GUI/app.py`); `results/` holds outputs of the old pipeline; `KNOWN_GAPS.md` is a list of
  unverified hypotheses.
- **Remedy.** Remove `research/` (history keeps it); this review replaces `KNOWN_GAPS.md`.

### Also noted (not in scope of this engagement)
- In-process rate limiter, ingest queue and Chroma: correct for one instance; multiple replicas need
  shared stores (Redis) and a Chroma server - recorded for the hand-over.
- A client disconnect stops the run only at the next node boundary, not inside an in-flight LLM
  stream (`agent/graph.py: stream_query`).
- Groq's free tier rate-limited within one question in the live run; Cerebras is the primary for
  the engagement's measurements.

## Order of work

F4 and F11 first - without offsets and span metrics nothing else can be measured. Then the
baseline. Then F1, F8/F7/F10, F3+F5, F2, F9, and the chunking/rerank experiments, each kept only if
the measurement says so.
