# 01 - Discovery

Engagement brief for taking the Agentic Legal RAG prototype to a real deployment. Written the
way a forward-deployed engineer opens an engagement: who the users are, what they need answered,
what data they have, and how we will know it works. Targets here are **targets**; measured values
live only in `evals/results/*.json` and the reports built from them (AGENTS rule 5).

## Client and users

A legal-operations team inside a company with two kinds of work:

| Persona | Work | Typical question |
|---|---|---|
| In-house counsel / contract manager | Reviews commercial contracts, NDAs and M&A agreements; answers "what does our contract with X say about Y?" | "Consider the Marketing Affiliate Agreement between Birch First Global Investments and Mount Knowledge Holdings; what is the expiration date of this contract?" |
| Privacy / compliance analyst | Checks what a vendor's privacy policy commits to | "Consider Fiverr's privacy policy; who can see which tasks I hire workers for?" |
| Litigation / criminal-law researcher (India) | Maps a fact pattern to the penal provisions that apply | A paragraph of case facts; "which IPC sections apply?" |

What they need from the system, in their words: *find the exact clause, quote it, and say where it
is* - an answer they can paste into a memo and a citation they can verify in the source document.
A fluent answer without the right passage is worse than "not found".

## Data inventory

| Source | Documents | Size | Questions with human gold | Licence (dataset text never committed) |
|---|---|---|---|---|
| LegalBench-RAG / CUAD - commercial contracts (EDGAR exhibits) | 462 | 25.8 M chars, median 37 k/doc | 4,042 | CUAD: CC BY 4.0 |
| LegalBench-RAG / MAUD - merger & acquisition agreements | 150 | 53.4 M chars, median 341 k/doc, max 1.0 M | 1,676 | MAUD: CC BY 4.0 |
| LegalBench-RAG / ContractNLI - NDAs | 95 | 1.0 M chars | 977 | ContractNLI: CC BY 4.0 |
| LegalBench-RAG / PrivacyQA - app privacy policies | 7 | 0.2 M chars | 194 | PrivacyQA: per its release terms |
| IL-TUR LSI - Indian Penal Code sections | 100 | small | 300 sampled (of the test split) | CC BY-NC-SA 4.0 |
| **Total** | **814** | **≈ 80.6 M chars** | **7,189** | |

Measured on the downloaded files (2026-12-05). LegalBench-RAG archive: `LegalBench-RAG.zip`,
90,591,976 bytes, sha256 `27431be37db9b1db23f8ab790a42d076adb1f72d7f9e7562e36a10573405f88d`.
The paper reports 6,858 LegalBench-RAG queries; the current release has 6,889 (977 ContractNLI
vs. 946 in the paper).

### Why these labels are admissible ground truth (AGENTS rule 6)

- **LegalBench-RAG gold spans** are the human annotations of the source datasets, mapped to
  character offsets deterministically: CUAD's expert clause quotes, MAUD's lawyer annotations,
  ContractNLI's annotated evidence spans, PrivacyQA's crowd-annotated sentences (majority
  relevant). No LLM chose or wrote a gold span. An LLM wrote the *document titles* used in the
  query prefix ("Consider the … Agreement between X and Y;") - that is query phrasing, not a
  label. Provenance per row: `human:legalbench-rag/<source>-annotations`.
- **IL-TUR gold** is the set of IPC sections the court itself cited in each judgment.
  Provenance: `human:iltur-lsi-court-citations` (existing).

## What the questions demand of the system

- **Document targeting.** Every LegalBench-RAG question names one document among hundreds of
  near-identical ones (462 contracts, 150 merger agreements built from the same templates). A
  passage from the *wrong* contract is a wrong answer, however similar the wording.
- **Long documents.** MAUD agreements run to a million characters; the answer is a few hundred
  characters (median gold span 261–399 chars). Precision matters.
- **Exact provisions.** IL-TUR facts must map to specific sections; statute questions name
  sections ("Section 420", "s. 120-B").
- **Long inputs.** IL-TUR fact patterns are paragraphs, not one-line questions.

## Success criteria (targets for the hand-over)

| Dimension | Metric (how it is measured) | Target |
|---|---|---|
| Retrieval - right document | doc hit@8 on the LegalBench-RAG sample | ≥ 0.90 |
| Retrieval - right passage | char recall@8 (LegalBench-RAG definition) | beat the prototype baseline by a margin larger than the sample's 95% CI; report against the paper's published numbers for reference |
| Statutes | IL-TUR recall@10 | beat the no-retrieval prior baseline (`evals/external/iltur_lsi.py`) |
| Grounding | share of answers whose cited evidence overlaps a gold span | ≥ baseline + measurable gain; reported with CI |
| Honesty | answered-wrong-document rate | as low as measured; every "not found" must be a real miss |
| Cost | prompt tokens per question (metered, by model) | ≤ 50% of the baseline |
| Latency | p95 seconds per question, end to end | ≤ 30 s on the hosted providers used |
| Reliability | runs ending in a provider error | ≤ 10% (the eval's validity threshold) |

## Scope

In: knowledge-base onboarding (both datasets, full corpora), span-accurate indexing, retrieval and
agent changes justified by measurement, evaluation at realistic scale, cost/latency measurement,
operations hand-over.

Out (recorded as next steps): a managed vector database and horizontal scaling (single instance
is the target here), answer-correctness labels beyond retrieval/grounding (ContractNLI
entailment labels are not part of LegalBench-RAG), a UI redesign.

## Constraints

- Hardware: one Apple-silicon machine (17 GB RAM, 8 cores, MPS), ~6 GB free disk.
- LLMs: free tiers of hosted providers (Cerebras primary, Groq fallback) - rate limits bound the
  size of end-to-end samples; retrieval evaluation needs no LLM and runs on every query.
- No dataset text in git; results files contain ids and scores only.

See [02 - Architecture review](02-architecture-review.md) for what has to change to meet these.
