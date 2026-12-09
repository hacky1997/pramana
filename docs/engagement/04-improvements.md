# 04: Improvements

Each change below states the finding it answers ([02: Architecture review](02-architecture-review.md)),
the hypothesis, what changed, and what the measurement said, including the changes that were
**rejected** because the measurement said no. Every number comes from a committed file in
`evals/results/`; tuning used only the dev splits (`evals/results/dev/`), never the evaluation
samples.

Evaluation samples (fixed, seeded, committed ids): 774 LegalBench-RAG questions (194 NDA, 194
contract, 194 merger agreement, 192 privacy policy) and 300 IL-TUR cases. Dev splits: 150
LegalBench-RAG questions outside both samples, 100 IL-TUR cases from the train split.

## Blocking defects found while onboarding (fixed first)

| Defect | How it showed up | Fix |
|---|---|---|
| Unbounded full-collection reads (F5) | Ingest of the 814 documents crashed at the end: Chroma "too many SQL variables" on a 66k-row read; the index was left unactivated. The same read sat in the agent's provision lookup. | `881fcbe`: every whole-collection read is paged (`store.scan`); a test makes an unbounded read fail. |
| Gemini tool calls lost their `thought_signature` | Every multi-step agent run on Gemini failed on its 2nd turn (HTTP 400). | `59c0740`: tool calls keep provider-specific fields and send them back unchanged. |

## Retrieval

### Scoped retriever: **adopted** (F2, F3, F5)

- **Hypothesis.** Most failures are *wrong document* (near-identical contracts) and *statute questions
  answered from contracts*; a retriever that routes by document type, resolves the document a
  question names, and searches within it, with a real full-corpus lexical index, fixes both.
- **Change.** `retrieval/retriever.py` + `retrieval/lexical.py` (`2b88d05`, default since `d3bfd9a`).
- **Tuning on dev only.** `DOC_ROUTE_MARGIN` 0.03: the smallest margin with no wrong route on 250 dev
  questions. `SCOPE_DOCS` 1: char recall@8 0.367 (1 document) vs 0.293 (3) vs 0.225 (5) vs 0.132 (0).
- **Result on the evaluation sample** (`*R0-lbrag-sample-hybrid.json` → `*F1-lbrag-sample-scoped.json`):

| | prototype (hybrid) | scoped |
|---|---|---|
| right document at rank 1 | 64.6% | **92.4%** |
| right document in top 8 | 76.0% | **93.7%** |
| char recall@8 | 27.7% | **50.7%**, gain +23.0 points, paired bootstrap 95% CI [+20.2, +25.8] (`python -m evals.compare`) |
| char recall@64 | 50.5% | **90.2%** |
| char precision@8 | 1.7% | 3.1% |
| merger agreements, recall@64 | 11.0% | 75.6% |
| NDAs, recall@8 | 22.4% | 77.0% |
| IL-TUR statutes, recall@10 | 1.0% | 16.5% |
| search latency p50 | 0.05 s | 0.36 s |

- **Honest limits.** IL-TUR recall@10 (16.5%) stays below the no-retrieval prior of always
  answering the most-cited sections (40.2%, `prior-iltur-lsi-20261206-*.json`): case facts do not
  use statute wording, so retrieval alone cannot map them; this is a task for the agent's reasoning
  over retrieved statutes, measured end to end below. Precision stays low by construction: a chunk
  is ~1,500 characters, a gold answer ~300.
- **The IL-TUR gain was routing, not ranking** (found 2026-12-07, after the BNS, BNSS and BSA joined
  the knowledge base): scoped retrieval sent statute questions to the statutes, the prototype
  searched everything. Given the same filter to the penal codes, the three retrievers are within
  noise of each other on IL-TUR (06-configuration.md, "The law in force").

### Cross-encoder rerank: **rejected**

`BAAI/bge-reranker-base` over the top 50 fused candidates (`4d06851`), on the dev split
(`dev-lbrag-docs1.json` → `dev-lbrag-rerank.json`): right document at rank 1 91.3% → 59.3%, char
recall@8 36.7% → 22.0%, search p50 0.34 s → 3.0 s. It scores passages on wording alone and promotes
the near-identical clause of the *wrong* contract, undoing the document scoping. Left as an option,
off.

### Smaller chunks (128 words): **rejected**

Built as its own index version (130,298 chunks) and compared on dev (`dev-lbrag-chunk128.json`):
char recall@8 36.7% → 31.4%, @64 85.7% → 71.0%, precision@8 1.7% → 2.3%, IL-TUR recall@10 9.7% →
8.4%, search p50 0.34 s → 0.63 s. 256-word chunks stay.

## Agent and prompts

| Change | Finding | What it does |
|---|---|---|
| Bounded agent context (`089c9d3`) | F1 | The model sees the last tool round in full and earlier results as per-chunk digests (id, document, first line); the full history stays in the state. |
| Corpus-neutral prompts, document scoping in the agent (`617c527`) | F8 | Prompts describe the user's documents, not "Indian case files"; the agent is told to find a named document and search inside it (`search_corpus(document=…)`). |
| Provision references (`617c527`) | F7 | `u/s`, `s.`, `§`, `Art.`, dotted (4.2.1), suffixed (120-B), sub-clauses (13(1)(ia)), Roman numerals; exact matches respect where a number ends. |
| Long questions (`617c527`) | F10 | `MAX_QUERY_CHARS` 8,000; routing-only calls see at most 1,500 characters of the question. |
| Evidence fitted by rank (`617c527`) | F9 | The lowest-ranked chunks are dropped whole instead of cutting the middle of the context. |

End-to-end effect: see the end-to-end section of [03: Baseline](03-baseline.md) and the
[hand-over](05-handover.md).

### Planner and grader token cap 8 to 32: **adopted** (`b50846a`)

At 8 tokens gpt-5.4-mini returned HTTP 400 on planner or grader calls in 4/100 ContractNLI,
1/60 LegalBench-RAG, 2/57 ACORD and 7/25 IL-TUR questions; at 32, none. Paired, same sets:
ContractNLI answer correctness 0.74 to 0.69 (-0.05 [-0.13, +0.03]), LegalBench-RAG answered 0.80
to 0.82 and evidence recall 0.54 to 0.59, ACORD answered 0.91 to 0.86 (-0.05 [-0.14, +0.02]); all
"no clear difference". Planner routing unchanged on ContractNLI and ACORD.

### Verifier prompt rewording: **rejected**

Three wordings tuned on ClaimRAG-LAW dev (`evals/results/verifier/*-dev-v[123].json`); the best
scored balanced accuracy 0.579 on test against 0.624 for the current prompt (-0.045 [-0.104,
+0.015]) and let 13 unsupported claims through that the current prompt caught.
