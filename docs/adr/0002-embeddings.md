# ADR 0002 - Embeddings: BGE-small instead of LegalBERT

**Status:** accepted · 2026-12-01

## Context
Retrieval used `nlpaueb/legal-bert-base-uncased` with mean pooling. LegalBERT is a masked-language
model; it was never trained to put questions and their answering passages close together.

## Measurements
Dataset: `evals/datasets/derived.jsonl` (44 derived items; the 24 case→provisions facts are the
discriminating subset - the 20 section lookups saturate). All runs at the same corpus (176 chunks).

| run (file in `evals/results/`) | factual hit@1 | factual hit@5 | hit@5 | MRR |
|---|---|---|---|---|
| `20261201-065710-56e7bfc-retrieval-hybrid-legalbert` (old chunker) | 0.542 | 0.708 | 0.841 | 0.795 |
| `20261201-072542-959e9eb-retrieval-hybrid-legal-bert-base-uncased` | 0.458 | 0.708 | 0.841 | 0.773 |
| `20261201-072547-959e9eb-retrieval-dense-legal-bert-base-uncased` | 0.000 | 0.208 | 0.568 | 0.445 |
| `20261201-072601-959e9eb-retrieval-hybrid-bge-small-en-v1.5` | **0.625** | **0.875** | **0.932** | **0.852** |
| `20261201-072607-959e9eb-retrieval-dense-bge-small-en-v1.5` | 0.583 | 0.750 | 0.864 | 0.812 |

## Decision
Default `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` with the hybrid (dense + BM25) retriever.
It is better on every metric, ~3× smaller (384-d, ~130 MB) and faster on CPU.

## Consequences / notes
- Dense LegalBERT finds the right case in the top 5 only 21% of the time; BM25 was carrying it.
- The chunker fix (commit e935f10) *lowered* LegalBERT's factual hit@1 (0.542 → 0.458). It is kept:
  the old pass corrupted the text the LLM and users read. Reported here rather than hidden.
- 44 items is small; one item ≈ 2.3 points. The BGE gain on factual hit@5 (+4 items) is beyond that noise.
- Changing the model needs `legal-rag ingest`; each model gets its own collection and the store refuses
  to query a collection with a different model.
