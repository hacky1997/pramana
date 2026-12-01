# Evaluation

Every number reported anywhere in this repo comes from a JSON file in `evals/results/`,
produced by `python -m evals.run`. Those files record the git SHA, a dataset hash and the
settings used. The README results table is generated from them (`python -m evals.report`).

## Ground truth rules (enforced by `evals/schema.py`)

- Every row has `source`, `source_id` and `annotation_provenance`.
- Provenance is `derived:<rule>` (deterministic extraction from the corpus) or
  `human:<annotator>`. **LLM-written labels are rejected** - an LLM judging against labels an
  LLM wrote measures agreement, not correctness.
- Relevance = a verbatim quote appearing in a retrieved chunk *from the right file*, so labels
  survive re-chunking and re-embedding (chunk ids don't).

The pre-existing `results/golden_dataset_*.json` files are **not** used: their labels were
LLM-generated and wrong (e.g. a question about theft charges whose "gold answer" describes a
drug's polypeptide structure).

## Datasets

| file | items | provenance | covers | does not cover |
|---|---|---|---|---|
| `datasets/derived.jsonl` | 20 section lookups, 24 case→provisions facts | `derived:regex_*@v1` | lookup + single-fact retrieval, provision recall in answers | reasoning, comparison, multi-hop |
| `datasets/human.jsonl` | written with `evals/annotate.py` | `human:<initials>` | anything you annotate | - |

Known weakness: the 5 doctrine-note files are each a single chunk, so section *lookups* are
easy for retrieval (they saturate). The case-provision facts are the discriminating part.

## Metrics

- retrieval: `hit@k` (item satisfied within top k), `recall@k`, `rr` (reciprocal rank)
- full system: `evidence_hit` (gold passage among the chunks the answer was written from),
  `answer_coverage` (gold provision numbers / statute names present in the answer, word-boundary
  matched), `verified` (answer passed citation + grounding checks, or said "not found"),
  `answered`, refusal correctness, LLM calls, tokens, p50/p95 latency.
- `verified` uses an LLM grounding check - it is a **judge metric**, not accuracy.

## Commands

```bash
uv run python -m evals.derive                          # rebuild derived.jsonl from the corpus
uv run python -m evals.annotate --annotator SN         # add human items
uv run python -m evals.run --mode retrieval            # no LLM, deterministic (CI)
uv run python -m evals.run --mode full --sleep 1       # needs GROQ_API_KEY
uv run python -m evals.gate evals/results/<run>.json   # compare with baseline; exit 1 on regression
uv run python -m evals.gate evals/results/<run>.json --promote
uv run python -m evals.report                          # regenerate the README results table
```
