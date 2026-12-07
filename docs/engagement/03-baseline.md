# 03 - Baseline: the prototype on real data

The prototype, unchanged except for two blocking fixes needed to run it at all (paged collection
reads, `881fcbe`; the Gemini tool-call signature, `59c0740`), measured on the real knowledge base
and real questions. Every number is from a committed file in `evals/results/`.

**Knowledge base:** 814 documents (714 LegalBench-RAG: 462 commercial contracts, 150 merger
agreements, 95 NDAs, 7 privacy policies; 100 IPC sections), ≈ 80 M characters, indexed with the
prototype's settings (bge-small, recursive 256-word chunks, 32 overlap): **66,396 chunks**, 15.5 min
on Apple MPS, 937 MB (`.engagement` build log).

## Retrieval (no LLM)

774 stratified LegalBench-RAG questions (each names its document; gold = human-annotated answer
spans) and 300 IL-TUR cases (case facts; gold = the IPC sections the court cited).
Files: `*R0-lbrag-sample-{dense,hybrid}.json`, `*R0-iltur-{dense,hybrid}.json`.

| LegalBench-RAG, macro over 4 sources | dense | hybrid (prototype default) |
|---|---|---|
| right document at rank 1 | 60.8% | 64.6% |
| right document in top 8 | 68.3% [65.4, 71.1] | 76.0% [73.2, 78.7] |
| char recall@8 | 30.3% [27.8, 32.9] | 27.7% [25.1, 30.4] |
| char recall@64 | 49.0% | 50.5% |
| char precision@8 | 2.1% | 1.7% |

Brackets: 95% bootstrap intervals over questions, sources weighted equally (`python -m evals.compare <file> --metric …`).

By source (hybrid, recall@8): NDAs 22.4%, contracts 30.0%, **merger agreements 2.4%**, privacy
policies 56.0%. Merger agreements average 341 k characters and are drafted from the same templates:
retrieval found the right one in the top 8 only 62.4% of the time and almost never the passage.

### Where retrieval fails (hybrid, 774 questions)

| | NDA | contract | merger | privacy | all |
|---|---|---|---|---|---|
| wrong document (nothing from the named document in the top 8) | 90 | 10 | 73 | 13 | **186** |
| right document, no gold characters in the top 8 | 56 | 113 | 112 | 41 | **322** |
| right document, under half the gold covered | 6 | 13 | 4 | 30 | 53 |
| at least half the gold covered | 42 | 58 | 5 | 108 | 213 |

Of the 186 wrong-document misses, 81 retrieved five chunks all of the right *type* - a lookalike
contract. The question names its document; the prototype has no way to use that (review F2).

### Statutes are drowned by contracts

IL-TUR recall@10: dense 1.9%, hybrid 1.0% - against **40.2%** for answering every case with the
most-cited sections, no retrieval at all (`prior-iltur-lsi-20261206-*.json`). Over the 300 cases, 1,432
of the 1,500 top-5 results came from contracts and merger agreements, 46 from the IPC: a fact
pattern about a crime is semantically closer to some clause in 66k contract chunks than to a short
statute. With the IPC alone in the index (2026-12-01 sweep) the same retriever reached 14.5%.

## End to end (LLM in the loop) - indicative only

Two attempts, both **invalid** under the evaluation's own rule (more than 10% of items failed on
the LLM provider), so they are not measurements and are excluded from the README table. What the
answered questions show is still the clearest picture of the prototype's behaviour:

`20261206-154450-c352a12-full-hybrid-R1-lbrag-full-INVALID.json` - 60 LegalBench-RAG questions, 10
lost to quota (Cerebras 402 on every call, Gemini 429), 50 answered by Gemini:

| per answered question (n = 50) | |
|---|---|
| LLM calls | 20.0 |
| prompt tokens | 14.4 k |
| latency | mean 60 s, median 72 s |
| stopped by a budget | 66% |
| answered (cited an answer) | 42% - 29 of 50 ended "not found" |
| answer cites a passage from the wrong document | 24% of answers with citations |
| evidence from the right document | 84% |
| gold characters in the evidence | 27.9% |

An earlier attempt on Cerebras (`20261205-121103-…-INVALID.json`, 13 answered) showed the same
shape: 31 k prompt tokens and 11.8 calls per question, 5 of 13 stopped by a budget (2 of them over
the 60 k-token limit).

**Reading.** The agent spends its budget re-reading earlier tool results (review F1) and searching
globally among lookalike documents (F2); most runs end on a budget limit, most answers are "not
found", and a quarter of the answers cite another contract.

IL-TUR end to end could not be measured on free tiers (aborted on quota both days).

## Operational findings while onboarding

1. Ingest of the real corpus crashed at the end on an unbounded read (fixed before measuring).
2. Gemini's API began requiring a `thought_signature` round-trip; every agent run failed (fixed).
3. Free LLM tiers ran out within a day each; the fallback chain kept calling a provider answering
   402 (fixed in `5c490ce`).

Changes and their measured effect: [04 - Improvements](04-improvements.md).
