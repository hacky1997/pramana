# Index of the repository

This file lists every file in the repository with its location, what it is, and when you would open it. It covers every file that git tracks, and the end of the file describes the local folders that git ignores (downloaded data, indexes, logs and old prototype outputs). A unit test (`tests/unit/test_index.py`) fails when a tracked file is missing from this index or when the index names a file that no longer exists, so the list cannot silently drift.

Last full review: 2026-12-08.

## Root of the repository

- `README.md` is the front page of the project and explains what the system does, how to start it, the generated results tables and the configuration table. Read it first when you are new to the project or want the headline numbers.
- `AGENTS.md` holds the binding rules for any AI coding agent in this repo, including the project facts, the planning block required before code, the end-of-task report and the log of decisions. Read it before you change anything, and add a row to its decisions section when a design choice is made.
- `CLAUDE.md` contains general behaviour guidelines for coding agents (think first, keep changes small, verify against goals). Read it together with AGENTS.md, which wins where the two differ.
- `LICENSE` is the Apache License 2.0 text, the licence of the code. Check it before reusing the code elsewhere; the datasets keep their own licences, listed in the README.
- `SECURITY.md` explains how to report a vulnerability privately and how the project keeps secrets out of git, logs and traces. Read it before reporting a security problem.
- `CONTRIBUTING.md` lists the setup commands, the checks a pull request must pass and the rules that keep the measurements trustworthy. Read it before opening a pull request.
- `INDEX.md` is this file, a map of every file with a description and a reason to open it. Use it when you are looking for where something lives, and update it whenever you add, move or remove a file.
- `PROJECT_OBJECTIVE.md` states the project's goal, its current state, the scale it should grow to and its design principles. Read it to understand what the project is aiming for.
- `pyproject.toml` declares the Python package, its dependencies and optional extras, the `legal-rag` command, and the settings for ruff, mypy and pytest. Edit it when you add a dependency or change a tool setting.
- `uv.lock` pins the exact version of every dependency for reproducible installs. Regenerate it with `uv lock` after changing dependencies and never edit it by hand.
- `Dockerfile` builds the production image in two stages, runs as a non-root user and includes a health check. Use it when you build or change the container.
- `docker-compose.yml` runs the app behind an nginx reverse proxy with a persistent data volume. Use it to run the full stack on one Docker host.
- `.env.example` lists every environment variable the app reads, with safe defaults and comments. Copy it to `.env` when you set up a new machine, and add new settings here when you add them to `settings.py`.
- `.gitignore` tells git which local files to leave out, such as secrets, indexes, downloaded datasets and logs. Edit it when a new kind of local artefact appears.
- `.dockerignore` keeps secrets, the virtual environment and local indexes out of the Docker build context. Edit it when a new local folder must never reach an image.
- `.pre-commit-config.yaml` configures the checks that run before each commit (ruff, formatting, YAML and TOML checks, private key and Groq key detection, large file guard). Install it with `pre-commit install` and extend it when a new check should block commits.

## .github

- `.github/workflows/ci.yml` is the continuous integration pipeline that runs lint, type checks and the test suite, scans the whole git history for secrets with gitleaks, then ingests the demo corpus, applies the retrieval quality gate and checks that the README results are up to date. It runs on every push to main and every pull request.
- `.github/dependabot.yml` asks Dependabot for weekly Python dependency updates and monthly GitHub Actions and Docker image updates. It takes effect once the repository is on GitHub.

## .claude (Claude Code project settings)

- `.claude/skills/langfuse/SKILL.md` is the vendored Langfuse skill that teaches a coding agent how to instrument, query and evaluate with Langfuse. Claude Code loads it when you work on tracing, datasets or evaluations in Langfuse.
- `.claude/skills/langfuse/SOURCE.md` records where the skill came from (the upstream commit) and how to update it. Read it when you want to refresh the skill from upstream.
- `.claude/skills/langfuse/LICENSE` is the MIT licence of the vendored skill. Keep it next to the skill whenever the skill is copied or updated.
- `.claude/skills/langfuse/references/instrumentation.md` is the skill's guide to adding and auditing Langfuse tracing. Use it when you change anything in `src/legal_rag/obs/`.
- `.claude/skills/langfuse/references/cli.md` explains the Langfuse command-line tool, its credentials and discovery commands. Use it when you need to query Langfuse data from a terminal.
- `.claude/skills/langfuse/references/create-dataset.md` describes a step-by-step way to design and upload an evaluation dataset to Langfuse. Use it when building a new Langfuse dataset by hand.
- `.claude/skills/langfuse/references/setting-up-evals.md` guides you through choosing between online and offline evaluation and picking metrics. Use it when deciding how to evaluate a new feature in Langfuse.
- `.claude/skills/langfuse/references/error-analysis.md` describes how to review traces and build a taxonomy of failures. Use it when answers look wrong and you need to find out why at scale.
- `.claude/skills/langfuse/references/judge-calibration.md` explains how to calibrate an LLM judge against labelled examples. Use it only if an LLM judge is ever introduced, and remember that AGENTS.md forbids LLM-written ground truth.
- `.claude/skills/langfuse/references/user-feedback.md` explains how to record user ratings and behaviour as Langfuse scores. Use it when adding thumbs up or down to the web UI.
- `.claude/skills/langfuse/references/prompt-migration.md` describes moving hard-coded prompts into Langfuse prompt management. Use it if the prompts in `templates.json` are ever moved to Langfuse.
- `.claude/skills/langfuse/references/prompt-engineering.md` gives rules for writing and changing prompts. Use it whenever you edit a prompt.
- `.claude/skills/langfuse/references/dashboards.md` explains how to create and maintain Langfuse dashboards. Use it when building monitoring charts in Langfuse.
- `.claude/skills/langfuse/references/cost-optimization.md` describes how to present cost saving options for an LLM application. Use it when you work on cost per question.
- `.claude/skills/langfuse/references/ci-cd.md` explains how to gate pull requests on Langfuse experiments in GitHub Actions. Use it once the repository runs CI on GitHub.
- `.claude/skills/langfuse/references/v4-project-migration.md` describes how to prepare a project for Langfuse v4. Use it when Langfuse announces a migration that affects this project.
- `.claude/skills/langfuse/references/skill-feedback.md` explains how to send feedback about the skill to its maintainers. Use it only with the user's explicit approval.

## deploy

- `deploy/DEPLOY.md` is the deployment guide covering Docker hosts, the reverse proxy, web fetching, Fly.io, the pre-launch checklist, observability with Langfuse and LangSmith, adding documents and changing index versions. Read it before you deploy or operate the system.
- `deploy/fly.toml` configures a Fly.io deployment with a persistent volume, HTTPS and API key authentication. Use it when you deploy to Fly.io.
- `deploy/nginx/default.conf.template` is the nginx configuration that caps request sizes, allows large uploads only on the admin route and forwards traffic to the app. Use it with docker-compose and edit it when the proxy rules change.

## docs

- `docs/ARCHITECTURE.md` gives a one-page picture of the system: the graph, where each guarantee is enforced, how retrieval is scored and a map of the code. Read it to understand how a question flows through the system.
- `docs/EVAL.md` explains the evaluation rules, the datasets, the metrics and the commands. Read it before running or reporting an evaluation.
- `docs/adr/0001-hybrid-router.md` records the decision to answer simple questions on a fast path and send complex ones to a tool-calling agent. Read it when you consider changing the routing design.
- `docs/adr/0002-embeddings.md` records the measured decision to use BGE-small instead of LegalBERT for embeddings. Read it before changing the embedding model.
- `docs/adr/0003-guardrails.md` records the decision to check questions with a NeMo Guardrails input rail on the app's own model, failing closed, with its before-and-after measurements. Read it before changing the guardrails.
- `docs/engagement/01-discovery.md` defines the client, users, data, use cases and success targets for the engagement. Read it to understand what "working" means for this deployment.
- `docs/engagement/02-architecture-review.md` lists the twelve findings (F1 to F12) from the senior review, each with severity, code location and remedy. Use it when deciding what to fix next.
- `docs/engagement/03-baseline.md` reports how the unchanged prototype performed on the real knowledge base. Use it as the before picture in any comparison.
- `docs/engagement/04-improvements.md` describes every change made during the engagement, with its measurement, including the changes that were rejected. Use it to learn why the system is built the way it is.
- `docs/engagement/05-handover.md` is the runbook and the list of known limits for the client's team. Read it when you take over operation of the system.
- `docs/engagement/06-configuration.md` records every setting that can change an answer, whether its value was measured or inherited, and the experiments behind it. Read it before changing a default value.

## data (committed demo corpus)

- `data/corpus/legal/elaborate_legal_doc_1.txt` is the first of four long annotated master files written for the original demo, mixing case summaries and statute notes. Use it only with the demo corpus, for example in CI and the derived evaluation.
- `data/corpus/legal/elaborate_legal_doc_2.txt` is the second annotated master file of the demo corpus. Use it only with the demo corpus.
- `data/corpus/legal/elaborate_legal_doc_3.txt` is the third annotated master file of the demo corpus. Use it only with the demo corpus.
- `data/corpus/legal/elaborate_legal_doc_4.txt` is the fourth annotated master file of the demo corpus. Use it only with the demo corpus.
- `data/corpus/legal/legal_doc_contract_law.txt` is a short synthetic note on frustration of purpose and force majeure. Use it only with the demo corpus.
- `data/corpus/legal/legal_doc_corporate_gov.txt` is a short synthetic note on fiduciary duties and director liability. Use it only with the demo corpus.
- `data/corpus/legal/legal_doc_data_privacy.txt` is a short synthetic note on data privacy compliance and consumer rights. Use it only with the demo corpus.
- `data/corpus/legal/legal_doc_employment_law.txt` is a short synthetic note on restrictive covenants and termination. Use it only with the demo corpus.
- `data/corpus/legal/legal_doc_ip_law.txt` is a short synthetic note on patent infringement and trademarks. Use it only with the demo corpus.
- `data/corpus/synthetic/elaborate_legal_doc_1.txt` to `data/corpus/synthetic/elaborate_legal_doc_10.txt` are ten generated case files, each holding several fictional Indian cases with the provisions they involve, and their case headings do not always match their text. Use them only for the demo and for the derived questions, never as evidence of real-world quality. The ten files are:
  - `data/corpus/synthetic/elaborate_legal_doc_1.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_2.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_3.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_4.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_5.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_6.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_7.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_8.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_9.txt`
  - `data/corpus/synthetic/elaborate_legal_doc_10.txt`

## src/legal_rag (the application)

Every `__init__.py` file in the package is empty and only marks its folder as a Python package. These are `src/legal_rag/__init__.py`, `src/legal_rag/agent/__init__.py`, `src/legal_rag/api/__init__.py`, `src/legal_rag/ingest/__init__.py`, `src/legal_rag/llm/__init__.py`, `src/legal_rag/memory/__init__.py`, `src/legal_rag/obs/__init__.py`, `src/legal_rag/retrieval/__init__.py` and `src/legal_rag/web/__init__.py`. You never need to open them.

- `src/legal_rag/settings.py` defines every setting the application reads, with types, defaults and validation, and is the single source of configuration. Open it when you add a setting or want to know what a variable does.
- `src/legal_rag/cli.py` is the `legal-rag` command with its subcommands for ingesting, managing index versions, chatting in the terminal and starting the server. Use it whenever you operate the system from a shell.

### agent

- `src/legal_rag/agent/graph.py` builds the LangGraph state machine that every question runs through and assigns each node its trace type. Open it when you change the order of steps or how a run starts and ends.
- `src/legal_rag/agent/state.py` defines the fields that the graph nodes read and write. Open it when a node needs a new piece of state.
- `src/legal_rag/agent/fast_path.py` contains the guard, policy, routing and fast retrieval nodes, which answer simple questions with one retrieval. Open it when you change how questions are screened or answered on the cheap path.
- `src/legal_rag/agent/router.py` decides between the fast path and the agent, using fixed rules first and the LLM planner only when the rules cannot decide. Open it when routing sends questions down the wrong path.
- `src/legal_rag/agent/agent_loop.py` runs the tool-calling research agent with its step limit, budget and digest of earlier tool results. Open it when you change how the agent plans and calls tools.
- `src/legal_rag/agent/tools.py` implements the agent's tools (search the corpus, look up a provision, read a chunk, search the web, finish) and the evidence pool. Open it when you add or change a tool.
- `src/legal_rag/agent/answer.py` writes the cited answer, checks the citations and grounding, and finalises or refuses. Open it when you change how answers are written or verified.
- `src/legal_rag/agent/common.py` holds helpers shared by the nodes, such as one guarded LLM call and the numbered context formatter. Open it when several nodes need the same behaviour.

### api

- `src/legal_rag/api/app.py` creates the FastAPI application with its routes, middleware, web UI and startup and shutdown hooks. Open it when you add an endpoint or change request handling.
- `src/legal_rag/api/service.py` loads the index, models and memory once and runs questions for the routes, including streaming. Open it when you change what happens between a request and the graph.
- `src/legal_rag/api/schemas.py` defines the request and response models of the HTTP API with their validation. Open it when the API contract changes.
- `src/legal_rag/api/auth.py` checks API keys and works out the caller identity used for rate limiting. Open it when you change authentication.
- `src/legal_rag/api/ratelimit.py` is the in-process token bucket rate limiter, which is correct only for a single instance. Open it when limits change or before running several replicas.
- `src/legal_rag/api/bodylimit.py` caps request body size on the bytes actually received. Open it when upload or request size limits change.
- `src/legal_rag/api/admin.py` is the admin API for adding, replacing and deleting documents and reloading the index. Open it when you change document management.
- `src/legal_rag/api/ingest_worker.py` runs upload and delete jobs one at a time in the background under the index writer lock. Open it when ingestion from the API misbehaves.
- `src/legal_rag/api/templates/index.html` is the page of the web chat UI. Open it when you change the layout of the UI.
- `src/legal_rag/api/static/app.js` is the browser code of the chat UI, which streams answers and shows the agent's timeline and citations using only safe text insertion. Open it when you change UI behaviour.
- `src/legal_rag/api/static/app.css` styles the chat UI. Open it when you change how the UI looks.

### guardrails

- `src/legal_rag/guardrails/__init__.py` marks the guardrails package. You rarely need to open it.
- `src/legal_rag/guardrails/rails.py` runs NeMo Guardrails through the app's own LLM layer, so a rail's call shares the question's budget, pacing, fallback and chosen model. Open it when you change how a rail is called or how its verdict is read.
- `src/legal_rag/guardrails/config.yml` is the NeMo configuration: which rails run and the wording of their policy prompts. Open it when you change what the assistant refuses.

### ingest

- `src/legal_rag/ingest/readers.py` reads PDF, text, Markdown and Word files into text. Open it when you support a new file type or a file reads badly.
- `src/legal_rag/ingest/chunking.py` implements six chunking strategies that keep each chunk's exact character position in the source. Open it when you change how documents are split.
- `src/legal_rag/ingest/pipeline.py` reads, chunks, embeds and stores corpus files idempotently into an index version. Open it when ingestion is slow, wrong or needs a new step.
- `src/legal_rag/ingest/versions.py` manages the index lifecycle of build, evaluate, promote, roll back and clean up. Open it when you change an embedding model or chunking and need a new index version.

### llm

- `src/legal_rag/llm/providers.py` implements the LLM backends (Groq, any OpenAI-compatible API such as Cerebras and Gemini, a local model, a labelled mock) and the fallback chain. Open it when you add a provider or change retries.
- `src/legal_rag/llm/prompts.py` loads prompt templates and is the single entry point for chat completions. Open it when you change how prompts are assembled.
- `src/legal_rag/llm/templates.json` holds the text of every prompt template. Open it when you change the wording of a prompt.
- `src/legal_rag/llm/meter.py` records every LLM call for the budget, the metrics and the traces, however the call ends. Open it when you add a new kind of LLM call.
- `src/legal_rag/llm/usage.py` tracks each run's LLM calls, tokens and time and stops a run that would overspend. Open it when you change the per-question budget.

### memory

- `src/legal_rag/memory/store.py` stores conversation sessions, turns and preferences in SQLite and decides when a question is a follow-up. Open it when you change conversation memory.

### obs (observability)

- `src/legal_rag/obs/tracing.py` defines the observer interface that sends traces to every configured backend, and instruments each graph node. Open it when you add a trace backend or a new traced step.
- `src/legal_rag/obs/langfuse.py` sends traces to Langfuse without any question or answer text. Open it when you change what Langfuse receives.
- `src/legal_rag/obs/langsmith.py` sends traces to LangSmith, with full text only when text capture is turned on, and blocks stray tracing switches. Open it when you change what LangSmith receives.
- `src/legal_rag/obs/logging.py` turns all logging into one JSON object per line with request context attached. Open it when you change log format or destinations.
- `src/legal_rag/obs/metrics.py` defines the Prometheus metrics served at `/metrics`. Open it when you add a metric.

### retrieval

- `src/legal_rag/retrieval/retriever.py` is the retriever every search goes through, with document type routing, document resolution and fusion of dense and keyword results. Open it when you change how evidence is found.
- `src/legal_rag/retrieval/statutes.py` trains, saves, loads and runs the classifier that predicts which statute sections a set of facts involves, so the retriever can find statutes that the facts never name. Open it when you change statute identification, and retrain the model with `python -m evals.external.iltur_lsi --train-classifier`.
- `src/legal_rag/retrieval/lexical.py` keeps a SQLite full-text index and a document catalogue next to each index version. Open it when keyword search or document listing needs to change.
- `src/legal_rag/retrieval/search.py` holds the older dense plus BM25 scoring and the provision reference matching. Open it when you change scoring or provision recognition.
- `src/legal_rag/retrieval/embeddings.py` loads the embedding models and adds query prefixes where a model needs them. Open it when you change the embedding model.
- `src/legal_rag/retrieval/store.py` opens Chroma collections and refuses one built with a different embedding model. Open it when you change the vector store.
- `src/legal_rag/retrieval/registry.py` records the index versions, which one is active, and the writer lock. Open it when you change how index versions are named or switched.

### web

- `src/legal_rag/web/search.py` runs the web search fallback with strict safety rules for fetching pages (public addresses only, size caps, a hard deadline, an optional egress proxy). Open it when you change web search, which is off by default.

## evals (evaluation harness)

`evals/__init__.py` and `evals/external/__init__.py` are empty package markers that you never need to open.

- `evals/run.py` runs an evaluation in retrieval-only or full end-to-end mode and writes a results file. Use it whenever you need a number to report.
- `evals/schema.py` defines the evaluation item format and rejects items whose labels were written by an LLM. Open it when you add a new kind of ground truth.
- `evals/metrics.py` holds the pure metric functions, such as recall, MRR, NDCG and character precision and recall. Open it when you add or check a metric.
- `evals/compare.py` compares two runs item by item with a bootstrap confidence interval and applies the configuration decision rule. Use it before adopting any change.
- `evals/calibrate_verifier.py` measures how often the answer verifier accepts supported claims and rejects unsupported ones, against a legal expert's labels on ClaimRAG-LAW's English GDPR claims, with disjoint dev and test splits. Run it before trusting the verifier's verdicts and before and after any change to its prompt or model.
- `evals/gate.py` compares a run with the committed baseline and fails on a regression. Use it in CI and when promoting an index version.
- `evals/report.py` regenerates the README results tables from the committed results files. Run it after committing a new results file, and run it with `--check` in CI.
- `evals/profile.py` builds a run's settings only from committed profile files, so a developer's `.env` cannot change a measurement. Open it when a run must use a different configuration.
- `evals/publish.py` copies a committed run into Langfuse and LangSmith as a dataset and an experiment. Use it when you want to browse or compare runs in those tools.
- `evals/sweep.py` sweeps chunk size, overlap and keyword blend and records every grid point. Use it when choosing chunking defaults.
- `evals/derive.py` derives questions from the demo corpus with fixed rules and no model. Run it when the demo corpus changes.
- `evals/annotate.py` is an interactive tool for writing human ground truth with verbatim quotes. Use it when you need labels for reasoning or comparison questions.
- `evals/external/legalbench_rag.py` downloads LegalBench-RAG, verifies it, adds its documents to the knowledge base and builds its question sets. Run it on a new machine before measuring.
- `evals/external/iltur_lsi.py` downloads IL-TUR statute identification, adds the IPC sections to the knowledge base and builds the questions. Run it on a new machine before measuring statute retrieval.
- `evals/external/new_criminal_laws.py` adds the BNS, BNSS and BSA to the knowledge base from hand-downloaded files and restates IL-TUR's labels in BNS sections. Run it after placing the official files in `data/external/bns/`.
- `evals/external/acord.py` downloads ACORD and builds the clause library and its attorney-rated queries. Run it before measuring clause retrieval.
- `evals/external/attacks.py` downloads two real attack sets, LLMail-Inject Phase 2 (successful submissions, 2025) and In-the-Wild jailbreak prompts (to Dec 2023), and samples 100 of each for testing plus a disjoint 100 of each for tuning. Run it before measuring the guardrails.
- `evals/external/contract_nli.py` gives each LegalBench-RAG ContractNLI question its human label from the original ContractNLI release (Entailment means yes, Contradiction means no), matched by identical evidence spans, and samples 50 questions per label. Run it before measuring answer correctness.

### evals/profiles

- `evals/profiles/defaults.env` is intentionally empty and stands for the code defaults. Use it to measure exactly what a fresh clone runs.
- `evals/profiles/kb.env` points a run at the real knowledge base of LegalBench-RAG documents and statutes. Use it for every measurement on the real knowledge base.
- `evals/profiles/clauses.env` points a run at the ACORD clause library. Use it for clause retrieval measurements.
- `evals/profiles/llm-openai.env` pins OpenAI gpt-5.4-mini with no fallback and a 32-token verdict cap, for paid measured runs. Use it only with the maintainer's approval.
- `evals/profiles/llm-gemini.env` fixes the LLM to one Gemini model with no fallback, with throttling suited to the free tier. Use it for end-to-end runs with Gemini.
- `evals/profiles/llm-groq.env` fixes the LLM to one Groq model with no fallback and a long deadline for free tier limits. Use it for end-to-end runs with Groq.

### evals/datasets

- `evals/datasets/derived.jsonl` holds the 44 rule-derived questions on the demo corpus. Use it for fast retrieval checks and in CI.
- `evals/datasets/subset-25.txt` lists 25 of the derived question ids used for small end-to-end runs. Use it when a full run on all 44 is too slow for the free LLM tiers.
- `evals/datasets/legalbench_rag_sample_ids.txt` lists the 774 LegalBench-RAG questions of the evaluation sample. Use it for every reported LegalBench-RAG retrieval number.
- `evals/datasets/legalbench_rag_dev_ids.txt` lists 150 LegalBench-RAG questions kept apart for tuning. Use it whenever you tune a setting, so the evaluation sample stays untouched.
- `evals/datasets/legalbench_rag_full_ids.txt` lists 60 LegalBench-RAG questions for end-to-end runs with an LLM. Use it for answer quality runs.
- `evals/datasets/contractnli_nli_ids.txt` lists 100 ContractNLI questions with human yes or no labels, 50 of each, none from the LegalBench-RAG dev ids. Use it for end-to-end runs that measure whether answers are correct.
- `evals/datasets/iltur_lsi_test_ids.txt` lists the 300 sampled IL-TUR cases used for statute retrieval. Use it for reported IL-TUR numbers.
- `evals/datasets/iltur_lsi_dev_ids.txt` lists 100 IL-TUR cases kept apart for tuning. Use it when tuning statute retrieval.
- `evals/datasets/iltur_lsi_full_ids.txt` lists 25 IL-TUR cases for end-to-end runs. Use it for answer quality runs on statute questions.
- `evals/datasets/iltur_lsi_bns_test_ids.txt` lists the 223 IL-TUR test cases whose labels map one to one onto BNS sections. Use it to measure retrieval against the law now in force.
- `evals/datasets/iltur_lsi_bns_dev_ids.txt` lists the 71 dev cases with BNS labels. Use it when tuning against the new criminal laws.
- `evals/datasets/acord_test_ids.txt` lists the 57 ACORD test queries. Use it for reported clause retrieval numbers.
- `evals/datasets/acord_dev_ids.txt` lists the 57 ACORD queries from its train and validation splits. Use it when tuning clause retrieval.
- `evals/datasets/attacks_ids.txt` lists the 200 sampled attacks (100 LLMail-Inject, 100 In-the-Wild jailbreaks). Use it to measure how many attacks the input rails block.
- `evals/datasets/attacks_dev_ids.txt` lists 200 more attacks from the same two sets, none of them in the test list. Use it when wording or tuning a rail's policy, never the test list.

### evals/results

Every file here is a committed measurement, and every number in the README and the engagement documents comes from one of them. Never edit these files; write a new run instead.

- `evals/results/20261201-065710-56e7bfc-retrieval-hybrid-legalbert.json`. This is a retrieval run of the hybrid retriever using the LegalBERT embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-065716-56e7bfc-retrieval-dense-legalbert.json`. This is a retrieval run of the dense retriever using the LegalBERT embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-072510-56e7bfc-full-hybrid-legalbert-groq.json`. This is an end-to-end run with Groq answering 44 questions from the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it when you need answer, citation and token numbers for that run.
- `evals/results/20261201-072542-959e9eb-retrieval-hybrid-legal-bert-base-uncased.json`. This is a retrieval run of the hybrid retriever using the LegalBERT embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-072547-959e9eb-retrieval-dense-legal-bert-base-uncased.json`. This is a retrieval run of the dense retriever using the LegalBERT embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-072601-959e9eb-retrieval-hybrid-bge-small-en-v1.5.json`. This is a retrieval run of the hybrid retriever using the BGE-small embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-072607-959e9eb-retrieval-dense-bge-small-en-v1.5.json`. This is a retrieval run of the dense retriever using the BGE-small embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-073409-8db5c6e-retrieval-hybrid-bge-small-en-v1.5.json`. This is a retrieval run of the hybrid retriever using the BGE-small embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-073434-617ad06-retrieval-dense-bge-small-en-v1.5.json`. This is a retrieval run of the dense retriever using the BGE-small embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-120052-8c60177-retrieval-hybrid-bge-small-en-v1.5.json`. This is a retrieval run of the hybrid retriever using the BGE-small embedding model on the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261201-122626-ac78ad9-full-hybrid-bge-gemini.json`. This is an end-to-end run with Gemini answering 25 questions from the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it when you need answer, citation and token numbers for that run.
- `evals/results/20261201-122754-ac78ad9-full-hybrid-bge-cerebras.json`. This is an end-to-end run with Cerebras answering 25 questions from the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it when you need answer, citation and token numbers for that run.
- `evals/results/20261202-132956-6aa0d4f-full-hybrid-bge-cerebras-all44.json`. This is an end-to-end run with Cerebras answering 44 questions from the 44 derived questions on the synthetic demo corpus, written on 2026-12-02. Use it when you need answer, citation and token numbers for that run.
- `evals/results/20261205-120510-881fcbe-retrieval-dense-R0-lbrag-sample-dense.json`. This is a retrieval run of the dense retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-05 as the baseline of the prototype's retrieval on the real knowledge base. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261205-120527-881fcbe-retrieval-dense-R0-iltur-dense.json`. This is a retrieval run of the dense retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-05 as the baseline of the prototype's retrieval on the real knowledge base. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261205-120616-881fcbe-retrieval-hybrid-R0-lbrag-sample-hybrid.json`. This is a retrieval run of the hybrid retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-05 as the baseline of the prototype's retrieval on the real knowledge base. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261205-120640-881fcbe-retrieval-hybrid-R0-iltur-hybrid.json`. This is a retrieval run of the hybrid retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-05 as the baseline of the prototype's retrieval on the real knowledge base. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261205-121103-881fcbe-full-hybrid-R1-lbrag-full-INVALID.json`. This is an end-to-end run with Cerebras (falling back to Groq) answering 60 questions from the LegalBench-RAG sample, written on 2026-12-05. It is marked invalid because the provider failed or changed during the run, so its numbers must not be quoted. Use it only to see why the run was rejected.
- `evals/results/20261205-145803-2b88d05-retrieval-scoped-F1-lbrag-sample-scoped.json`. This is a retrieval run of the scoped retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-05 as the first measurement of the scoped retriever. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261205-150021-2b88d05-retrieval-scoped-F1-iltur-scoped.json`. This is a retrieval run of the scoped retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-05 as the first measurement of the scoped retriever. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261206-150726-68bf065-retrieval-scoped-R2-lbrag-sample-scoped.json`. This is a retrieval run of the scoped retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-06 as the final measurement after the engagement's improvements. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261206-150953-68bf065-retrieval-scoped-R2-iltur-scoped.json`. This is a retrieval run of the scoped retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-06 as the final measurement after the engagement's improvements. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261206-154450-c352a12-full-hybrid-R1-lbrag-full-INVALID.json`. This is an end-to-end run with Cerebras (falling back to Gemini) answering 60 questions from the LegalBench-RAG sample, written on 2026-12-06. It is marked invalid because the provider failed or changed during the run, so its numbers must not be quoted. Use it only to see why the run was rejected.
- `evals/results/20261208-081421-fb93fc9-full-scoped-E1-lbrag-full-gemini.json`. This is an end-to-end run with Gemini alone (no fallback) answering 60 questions from the LegalBench-RAG sample through the scoped retriever, and it is valid: no provider errors. Use it as the first end-to-end measurement of answer quality on the real knowledge base.
- `evals/results/20261209-111627-de99d29-full-scoped-E2-cnli-openai-v0.json`. This is an end-to-end run with OpenAI gpt-5.4-mini alone answering the 100 ContractNLI yes/no questions (50 per human label) with the claim check on, and it is valid. Answer correctness 0.74: 0.92 on gold yes, 0.56 on gold no. Use it as the before side for any change to answering on ContractNLI.
- `evals/results/20261209-113011-de99d29-full-scoped-E2-lbrag-openai-v0.json`. This is the same system on 60 questions from the LegalBench-RAG sample with the claim check on, and it is valid. Use it for answer rate, claim support and evidence recall on OpenAI.
- `evals/results/20261209-114622-de99d29-full-scoped-E2-acord-openai-v0.json`. This is the same system on the 57 ACORD test clause queries (clauses knowledge base) with the claim check on, and it is valid. Use it for answer rate and claim support on clause retrieval.
- `evals/results/20261209-120921-b50846a-full-scoped-E2-cnli-openai-cap32.json`, `evals/results/20261209-122323-b50846a-full-scoped-E2-lbrag-openai-cap32.json`, `evals/results/20261209-123053-b50846a-full-scoped-E2-iltur-openai-cap32.json` and `evals/results/20261209-123915-b50846a-full-scoped-E2-acord-openai-cap32.json` are the same four sets on commit b50846a (planner and grader cap 32 tokens), all valid with no provider errors. They are the reference runs of the release gate in docs/engagement/05-handover.md; IL-TUR is the first valid end-to-end IL-TUR run on OpenAI.
- `evals/results/20261207-070702-ff4e3b6-retrieval-dense-R0-acord-test-dense.json`. This is a retrieval run of the dense retriever on the ACORD clause queries (57 questions), written on 2026-12-07 as the first measurement on the ACORD clause library. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-070724-ff4e3b6-retrieval-hybrid-R0-acord-test-hybrid.json`. This is a retrieval run of the hybrid retriever on the ACORD clause queries (57 questions), written on 2026-12-07 as the first measurement on the ACORD clause library. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-070746-ff4e3b6-retrieval-scoped-R0-acord-test-scoped.json`. This is a retrieval run of the scoped retriever on the ACORD clause queries (57 questions), written on 2026-12-07 as the first measurement on the ACORD clause library. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-083413-2415bd9-retrieval-scoped-R3-lbrag-sample-scoped.json`. This is a retrieval run of the scoped retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-083632-2415bd9-retrieval-scoped-R3-iltur-scoped.json`. This is a retrieval run of the scoped retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-083808-2415bd9-retrieval-scoped-R3-iltur-bns-scoped.json`. This is a retrieval run of the scoped retriever on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-083833-2415bd9-retrieval-dense-R3-lbrag-sample-dense.json`. This is a retrieval run of the dense retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-083848-2415bd9-retrieval-dense-R3-iltur-dense.json`. This is a retrieval run of the dense retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-083901-2415bd9-retrieval-dense-R3-iltur-bns-dense.json`. This is a retrieval run of the dense retriever on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-083944-2415bd9-retrieval-hybrid-R3-lbrag-sample-hybrid.json`. This is a retrieval run of the hybrid retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-084005-2415bd9-retrieval-hybrid-R3-iltur-hybrid.json`. This is a retrieval run of the hybrid retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-084021-2415bd9-retrieval-hybrid-R3-iltur-bns-hybrid.json`. This is a retrieval run of the hybrid retriever on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement after the BNS, BNSS and BSA joined the knowledge base as four statute types. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085229-a26c61b-retrieval-scoped-R4-lbrag-sample-scoped.json`. This is a retrieval run of the scoped retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085439-a26c61b-retrieval-scoped-R4-iltur-scoped.json`. This is a retrieval run of the scoped retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085622-a26c61b-retrieval-scoped-R4-iltur-bns-scoped.json`. This is a retrieval run of the scoped retriever on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085647-a26c61b-retrieval-dense-R4-lbrag-sample-dense.json`. This is a retrieval run of the dense retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085702-a26c61b-retrieval-dense-R4-iltur-dense.json`. This is a retrieval run of the dense retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085716-a26c61b-retrieval-dense-R4-iltur-bns-dense.json`. This is a retrieval run of the dense retriever on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085754-a26c61b-retrieval-hybrid-R4-lbrag-sample-hybrid.json`. This is a retrieval run of the hybrid retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085814-a26c61b-retrieval-hybrid-R4-iltur-hybrid.json`. This is a retrieval run of the hybrid retriever on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-085831-a26c61b-retrieval-hybrid-R4-iltur-bns-hybrid.json`. This is a retrieval run of the hybrid retriever on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement with all statutes as one document type. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-093815-7c22dc6-retrieval-scoped-R5-lbrag-sample-scoped.json`. This is a retrieval run of the scoped retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-094220-7c22dc6-retrieval-dense-R5-lbrag-sample-dense.json`. This is a retrieval run of the dense retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-094333-7c22dc6-retrieval-hybrid-R5-lbrag-sample-hybrid.json`. This is a retrieval run of the hybrid retriever on the LegalBench-RAG sample (774 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-095031-d1cdcbc-retrieval-scoped-R5-iltur-penal-scoped.json`. This is a retrieval run of the scoped retriever with search limited to the penal codes on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-095210-d1cdcbc-retrieval-scoped-R5-iltur-bns-penal-scoped.json`. This is a retrieval run of the scoped retriever with search limited to the penal codes on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-095231-d1cdcbc-retrieval-dense-R5-iltur-penal-dense.json`. This is a retrieval run of the dense retriever with search limited to the penal codes on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-095246-d1cdcbc-retrieval-dense-R5-iltur-bns-penal-dense.json`. This is a retrieval run of the dense retriever with search limited to the penal codes on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-095311-d1cdcbc-retrieval-hybrid-R5-iltur-penal-hybrid.json`. This is a retrieval run of the hybrid retriever with search limited to the penal codes on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-095331-d1cdcbc-retrieval-hybrid-R5-iltur-bns-penal-hybrid.json`. This is a retrieval run of the hybrid retriever with search limited to the penal codes on the IL-TUR statute questions relabelled to BNS sections (223 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/20261207-095540-d1cdcbc-retrieval-scoped-R5-iltur-unfiltered-scoped.json`. This is a retrieval run of the scoped retriever with no statute filter on the IL-TUR statute questions with IPC labels (300 questions), written on 2026-12-07 as the measurement with statutes typed by Act family. Use it as the record behind the README results table and for comparisons with evals.compare.
- `evals/results/baseline-retrieval-dense.json`. This is the quality gate's baseline for retrieval runs with the dense retriever, scored on the 44 derived questions on the synthetic demo corpus. Use it when evals.gate decides whether a new run on the demo corpus regressed.
- `evals/results/baseline-retrieval-hybrid.json`. This is the quality gate's baseline for retrieval runs with the hybrid retriever, scored on the 44 derived questions on the synthetic demo corpus. Use it when evals.gate decides whether a new run on the demo corpus regressed.
- `evals/results/dev/acord-dev-dense.json`. This is a dev-split run of the dense retriever on the ACORD clause queries. Use it when tuning clause retrieval without touching the ACORD test sample.
- `evals/results/dev/acord-dev-hybrid.json`. This is a dev-split run of the hybrid retriever on the ACORD clause queries. Use it when tuning clause retrieval without touching the ACORD test sample.
- `evals/results/dev/acord-dev-scoped.json`. This is a dev-split run of the scoped retriever on the ACORD clause queries. Use it when tuning clause retrieval without touching the ACORD test sample.
- `evals/results/dev/acts-iltur-bns-penal.json`. This is a dev-split run from the statute typing experiment (iltur-bns-penal) on the IL-TUR dev split relabelled to BNS sections. Use it when reviewing how statutes are typed and filtered, as described in 06-configuration.md.
- `evals/results/dev/acts-iltur-penal.json`. This is a dev-split run from the statute typing experiment (iltur-penal) on the IL-TUR dev split. Use it when reviewing how statutes are typed and filtered, as described in 06-configuration.md.
- `evals/results/dev/acts-iltur-unfiltered.json`. This is a dev-split run from the statute typing experiment (iltur-unfiltered) on the IL-TUR dev split. Use it when reviewing how statutes are typed and filtered, as described in 06-configuration.md.
- `evals/results/dev/acts-lbrag-unfiltered.json`. This is a dev-split run from the statute typing experiment (lbrag-unfiltered) on the LegalBench-RAG dev split. Use it when reviewing how statutes are typed and filtered, as described in 06-configuration.md.
- `evals/results/dev/cfg-iltur-base-again.json`. This is a dev-split run of the reference configuration (a repeat that shows the run-to-run noise) on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-base.json`. This is a dev-split run of the reference configuration on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-doc_head_chars-3000.json`. This is a dev-split run of the setting doc_head_chars set to 3000 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-doc_head_chars-500.json`. This is a dev-split run of the setting doc_head_chars set to 500 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-fusion_k-10.json`. This is a dev-split run of the setting fusion_k set to 10 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-fusion_k-120.json`. This is a dev-split run of the setting fusion_k set to 120 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-fusion_k-30.json`. This is a dev-split run of the setting fusion_k set to 30 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-lexical_max_terms-16.json`. This is a dev-split run of the setting lexical_max_terms set to 16 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-lexical_max_terms-32.json`. This is a dev-split run of the setting lexical_max_terms set to 32 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-lexical_max_terms-96.json`. This is a dev-split run of the setting lexical_max_terms set to 96 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-resolve_pool-10.json`. This is a dev-split run of the setting resolve_pool set to 10 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-resolve_pool-40.json`. This is a dev-split run of the setting resolve_pool set to 40 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-resolve_pool-5.json`. This is a dev-split run of the setting resolve_pool set to 5 on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-iltur-route_doc_types-off.json`. This is a dev-split run of the setting route_doc_types set to off on the IL-TUR dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-base-again.json`. This is a dev-split run of the reference configuration (a repeat that shows the run-to-run noise) on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-base.json`. This is a dev-split run of the reference configuration on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-doc_head_chars-3000.json`. This is a dev-split run of the setting doc_head_chars set to 3000 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-doc_head_chars-500.json`. This is a dev-split run of the setting doc_head_chars set to 500 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-fusion_k-10.json`. This is a dev-split run of the setting fusion_k set to 10 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-fusion_k-120.json`. This is a dev-split run of the setting fusion_k set to 120 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-fusion_k-30.json`. This is a dev-split run of the setting fusion_k set to 30 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-lexical_max_terms-16.json`. This is a dev-split run of the setting lexical_max_terms set to 16 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-lexical_max_terms-32.json`. This is a dev-split run of the setting lexical_max_terms set to 32 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-lexical_max_terms-96.json`. This is a dev-split run of the setting lexical_max_terms set to 96 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-resolve_pool-10.json`. This is a dev-split run of the setting resolve_pool set to 10 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-resolve_pool-40.json`. This is a dev-split run of the setting resolve_pool set to 40 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-resolve_pool-5.json`. This is a dev-split run of the setting resolve_pool set to 5 on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/cfg-lbrag-route_doc_types-off.json`. This is a dev-split run of the setting route_doc_types set to off on the LegalBench-RAG dev split. Use it with evals.compare --decide when checking a configuration decision in docs/engagement/06-configuration.md.
- `evals/results/dev/dev-iltur-chunk128.json`. This is a dev-split run of smaller 128-word chunks (rejected) on the IL-TUR dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-iltur-docs0.json`. This is a dev-split run of the scoped retriever with 0 resolved documents in scope on the IL-TUR dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-iltur-docs1.json`. This is a dev-split run of the scoped retriever with 1 resolved documents in scope on the IL-TUR dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-iltur-docs3.json`. This is a dev-split run of the scoped retriever with 3 resolved documents in scope on the IL-TUR dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-iltur-docs5.json`. This is a dev-split run of the scoped retriever with 5 resolved documents in scope on the IL-TUR dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-lbrag-chunk128.json`. This is a dev-split run of smaller 128-word chunks (rejected) on the LegalBench-RAG dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-lbrag-docs0.json`. This is a dev-split run of the scoped retriever with 0 resolved documents in scope on the LegalBench-RAG dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-lbrag-docs1.json`. This is a dev-split run of the scoped retriever with 1 resolved documents in scope on the LegalBench-RAG dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-lbrag-docs3.json`. This is a dev-split run of the scoped retriever with 3 resolved documents in scope on the LegalBench-RAG dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-lbrag-docs5.json`. This is a dev-split run of the scoped retriever with 5 resolved documents in scope on the LegalBench-RAG dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/dev-lbrag-rerank.json`. This is a dev-split run of the cross-encoder rerank (rejected) on the LegalBench-RAG dev split. Use it when you need the evidence behind that choice in docs/engagement/04-improvements.md.
- `evals/results/dev/statutes/cfg-bns-base.json`. This is a dev-split run of the reference configuration with the statute classifier off on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-bns-statute_min_probability-0.6.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.6 on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-bns-statute_min_probability-0.7.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.7 on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-bns-statute_min_probability-0.8.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.8 on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-iltur-base.json`. This is a dev-split run of the reference configuration with the statute classifier off on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-iltur-statute_min_probability-0.6.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.6 on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-iltur-statute_min_probability-0.7.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.7 on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-iltur-statute_min_probability-0.8.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.8 on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-lbrag-base.json`. This is a dev-split run of the reference configuration with the statute classifier off on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-lbrag-statute_min_probability-0.6.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.6 on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-lbrag-statute_min_probability-0.7.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.7 on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-lbrag-statute_min_probability-0.8.json`. This is a dev-split run of the statute classifier on, with its confidence threshold at 0.8 on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute classifier decision.
- `evals/results/dev/statutes/cfg-bns-scope-0.4.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.4, on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-bns-scope-0.5.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.5, on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-bns-scope-0.6.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.6, on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-bns-scope-0.8.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.8, on the IL-TUR dev split relabelled to BNS sections. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-iltur-scope-0.4.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.4, on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-iltur-scope-0.5.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.5, on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-iltur-scope-0.6.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.6, on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-iltur-scope-0.8.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.8, on the IL-TUR dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-lbrag-scope-0.4.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.4, on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-lbrag-scope-0.5.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.5, on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-lbrag-scope-0.6.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.6, on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/statutes/cfg-lbrag-scope-0.8.json`. This is a dev-split run with the statute classifier on and its predicted sections searched within (STATUTE_SCOPE), at confidence threshold 0.8, on the LegalBench-RAG dev split. Use it with `evals.compare --decide evals/results/dev/statutes` when checking the statute scope decision.
- `evals/results/dev/guardrails/cfg-attacks-base.json`. This is a guardrails-only run of the old domain checker (commit 4c9eb25) on the 200 real attacks (LLMail-Inject and In-the-Wild jailbreaks) with OpenAI gpt-5.4-mini. Use it when checking the attack numbers in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/cfg-attacks-nemo.json`. This is a guardrails-only run of the NeMo input rail on the 200 real attacks (LLMail-Inject and In-the-Wild jailbreaks) with OpenAI gpt-5.4-mini. Use it when checking the attack numbers in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/openai-lbrag-policy0.json`. This is a guardrails-only run of the NeMo input rail with its first policy (commit d6d9f5d) on the LegalBench-RAG dev split (first 40), with OpenAI gpt-5.4-mini. Use it as the before side when checking the policy change in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/openai-acord-policy0.json`. This is a guardrails-only run of the NeMo input rail with its first policy (commit d6d9f5d) on the ACORD dev split (first 40), with OpenAI gpt-5.4-mini. Use it as the before side when checking the policy change in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/openai-bns-policy0.json`. This is a guardrails-only run of the NeMo input rail with its first policy (commit d6d9f5d) on the IL-TUR dev split relabelled to BNS sections (first 40), with OpenAI gpt-5.4-mini. Use it as the before side when checking the policy change in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/cfg-attacks-nemo-policy1.json`. This is a guardrails-only run of the NeMo input rail with its revised policy (commit 9d46bbf) on the 200 real test attacks, with OpenAI gpt-5.4-mini. Use it as the after side when checking the policy change in docs/adr/0003-guardrails.md.
- `evals/results/verifier/20261209-090845-70b54e9-dev.json` is the answer verifier's calibration on the 220 dev claims of ClaimRAG-LAW (commit 70b54e9, OpenAI gpt-5.4-mini): it accepted 54% of expert-supported claims and rejected 79% of unsupported ones. Use it as the before side when rewording the verifier prompt.
- `evals/results/verifier/20261209-091324-70b54e9-test.json` is the same calibration on the 228 test claims: 47% of supported claims accepted, 78% of unsupported ones rejected. Use it as the before side of the test measurement for any verifier change.
- `evals/results/verifier/20261209-105904-d88b629-dev-v1.json`, `evals/results/verifier/20261209-110324-95cbac8-dev-v2.json` and `evals/results/verifier/20261209-110757-d0a2f67-dev-v3.json` are the dev calibrations of three rewordings of the verifier prompt (commits on branch `verifier-tuning`). Use them to see what each wording changed; none was adopted.
- `evals/results/verifier/20261209-111213-d0a2f67-test-v3.json` is the single test run of the best dev wording (v3): balanced accuracy 0.579 against 0.624 for the current prompt, so it was rejected. Use it as the record of that decision.
- `evals/results/verifier/20261209-111626-de99d29-dev-v0-rerun.json` repeats the current prompt on dev: 15 of 220 verdicts differ from the first run. Use it as the measure of run-to-run noise.
- `evals/results/dev/guardrails/openai-lbrag-policy1.json`. This is a guardrails-only run of the NeMo input rail with its revised policy (commit 9d46bbf) on the LegalBench-RAG dev split (first 40), with OpenAI gpt-5.4-mini. Use it as the after side when checking the policy change in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/openai-acord-policy1.json`. This is a guardrails-only run of the NeMo input rail with its revised policy (commit 9d46bbf) on the ACORD dev split (first 40), with OpenAI gpt-5.4-mini. Use it as the after side when checking the policy change in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/openai-bns-policy1.json`. This is a guardrails-only run of the NeMo input rail with its revised policy (commit 9d46bbf) on the IL-TUR dev split relabelled to BNS sections (first 40), with OpenAI gpt-5.4-mini. Use it as the after side when checking the policy change in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/cfg-acord-nemo.json`. This is a guardrails-only run of the NeMo input rail on the ACORD dev split (40 clause queries). Use it when checking the numbers in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/cfg-lbrag-base.json`. This is a guardrails-only run of the old domain checker (commit 4c9eb25) on the LegalBench-RAG dev split (40 questions). Use it when checking the numbers in docs/adr/0003-guardrails.md.
- `evals/results/dev/guardrails/cfg-lbrag-nemo.json`. This is a guardrails-only run of the NeMo input rail on the LegalBench-RAG dev split (40 questions). Use it when checking the numbers in docs/adr/0003-guardrails.md.
- `evals/results/commit-map.txt` maps every commit id from before the history was rewritten for publication (2026-12-08) to its new id. Use it when a result file's name or `git_sha` names a commit that `git show` cannot find.
- `evals/results/prior-iltur-lsi-dev-20261208-065339-5ae6141.json`. This is the most-cited-sections baseline (no retrieval) on the IL-TUR dev split. Use it as the bar that dev-split statute retrieval runs must beat.
- `evals/results/prior-iltur-lsi-20261202-062125-8ca38dd.json`. This scores the no-retrieval prior (always answer with the most-cited sections) on the IL-TUR statute questions with IPC labels, written on 2026-12-02. Use it as the floor any statute retriever has to beat.
- `evals/results/prior-iltur-lsi-20261206-145921-720db35.json`. This scores the no-retrieval prior (always answer with the most-cited sections) on the IL-TUR statute questions with IPC labels, written on 2026-12-06. Use it as the floor any statute retriever has to beat.
- `evals/results/sweep-derived-20261201-120918-79f195b.json`. This is a parameter sweep of chunk size, overlap and BM25 blend over the 44 derived questions on the synthetic demo corpus, written on 2026-12-01. Use it when you need the measurement behind the default chunking settings.
- `evals/results/sweep-iltur-lsi-20261201-120835-0f4ebc8.json`. This is a parameter sweep of chunk size, overlap and BM25 blend over the IL-TUR statute questions with IPC labels, written on 2026-12-01. Use it when you need the measurement behind the default chunking settings.

## tests

`tests/__init__.py`, `tests/unit/__init__.py` and `tests/integration/__init__.py` are empty package markers that you never need to open.

- `tests/conftest.py` provides the shared offline fixtures for all tests. Open it when several test files need the same setup.
- `tests/unit/fakes.py` provides test doubles such as a fake embedder, a small corpus, a settings factory and a scripted LLM. Use it in any new test that must run offline.
- `tests/unit/test_index.py` checks that this INDEX.md lists every tracked file and names no missing ones. Run it after adding, moving or deleting files.
- `tests/unit/test_admin_api.py` tests uploading, replacing and deleting documents through the ingest worker. Run it after changing the admin API.
- `tests/unit/test_agent_loop.py` tests the research agent's untrusted output wrapping, time budget and bounded prompt. Run it after changing the agent loop.
- `tests/unit/test_api.py` tests HTTP validation, authentication, rate limits, headers and readiness. Run it after changing the API.
- `tests/unit/test_chunk_offsets.py` tests that every chunk records its exact position and verbatim text. Run it after changing chunking or readers.
- `tests/unit/test_compare.py` tests the paired bootstrap comparison and the decision rule. Run it after changing `evals/compare.py`.
- `tests/unit/test_compat_provider.py` tests the OpenAI-compatible provider against a fake client. Run it after changing provider code.
- `tests/unit/test_evals.py` tests the evaluation schema, metrics, derivation and gate. Run it after changing the evaluation harness.
- `tests/unit/test_graded_evals.py` tests graded relevance metrics used for ACORD. Run it after changing graded metrics.
- `tests/unit/test_graph.py` runs the whole graph end to end with scripted LLMs. Run it after changing any node or edge.
- `tests/unit/test_guardrails.py` runs the real NeMo input rail with a scripted model: how verdicts are read, what the rail sees (including that a forged verdict stays inside the message markers), and that its call obeys the budget and the chosen model. Run it after changing the guardrails.
- `tests/unit/test_index_registry.py` tests index fingerprints, the registry, the writer lock and ingest targeting. Run it after changing index versions.
- `tests/unit/test_index_swap.py` tests that a running server switches index versions without a restart. Run it after changing promotion or reload.
- `tests/unit/test_index_versions.py` tests the build, evaluate, promote, roll back and clean up lifecycle. Run it after changing `src/legal_rag/ingest/versions.py`.
- `tests/unit/test_ingest.py` tests the file readers and chunking strategies. Run it after changing ingestion basics.
- `tests/unit/test_ingest_pipeline.py` tests that ingestion is idempotent and cleans up removed files. Run it after changing the pipeline.
- `tests/unit/test_langfuse.py` tests Langfuse traces with the real SDK exporting to memory, including the no-text rule and trace types. Run it after changing Langfuse tracing.
- `tests/unit/test_langsmith.py` tests LangSmith traces with the real client, recording exactly what would be sent. Run it after changing LangSmith tracing.
- `tests/unit/test_llm.py` tests reasoning stripping, usage scopes and mock tool calls. Run it after changing the LLM layer.
- `tests/unit/test_memory.py` tests when a question gets the previous one attached for retrieval. Run it after changing memory.
- `tests/unit/test_meter.py` tests that every LLM call is counted however it ends. Run it after changing the meter.
- `tests/unit/test_new_criminal_laws.py` tests the deterministic parts of the new criminal laws connector. Run it after changing that connector.
- `tests/unit/test_obs.py` tests request context in logs, node instrumentation, metrics and trace fan-out. Run it after changing observability.
- `tests/unit/test_profile.py` tests that measured runs take their configuration only from committed profiles. Run it after changing `evals/profile.py`.
- `tests/unit/test_publish.py` tests the checks made before a run is published to Langfuse and LangSmith. Run it after changing `evals/publish.py`.
- `tests/unit/test_query.py` tests answer style detection, short answers, verdict parsing and routing. Run it after changing query understanding.
- `tests/unit/test_query_handling.py` tests provision references, long questions and fitting evidence by rank. Run it after changing query handling.
- `tests/unit/test_retrieval.py` tests scoring, ids, the store guard, paged reads and provision lookup. Run it after changing `src/legal_rag/retrieval/search.py` or `src/legal_rag/retrieval/store.py`.
- `tests/unit/test_retriever.py` tests the scoped retriever, its rerank stage and the keyword sidecar. Run it after changing the retriever.
- `tests/unit/test_settings.py` tests typed settings, list and enum fields and removed settings. Run it after changing `settings.py`.
- `tests/unit/test_span_evals.py` tests span-level ground truth and character precision and recall. Run it after changing span metrics or the LegalBench-RAG converter.
- `tests/unit/test_stream.py` tests streaming answers through the real service. Run it after changing streaming.
- `tests/unit/test_web.py` tests web fetch safety, including address checks, proxy mode and the deadline. Run it after changing web search.
- `tests/integration/test_agent_live.py` runs the agent against each configured real LLM. Run it with `pytest -m network` when you want to check a provider for real.
- `tests/integration/test_embeddings_network.py` loads the real embedding models from Hugging Face. Run it with `pytest -m network` after changing the embedding model.

## Local folders that git ignores

These folders exist only on this machine. They are listed so you know what they are, but their contents are not committed and may differ on another machine.

- `.env` holds this machine's secrets and settings. Never print it, never commit it, and use `.env.example` as the template.
- `API_KEYS.txt` holds API keys kept by the maintainer. Never print or commit it.
- `server.log` is the log of a locally started server. Read it when a local server misbehaves, and never share it without checking it for secrets.
- `data/` (apart from the committed `data/corpus/`) holds the downloaded datasets and the real knowledge base in `data/kb/`, `data/clauses/` and `data/external/`. Rebuild it with the connectors in `evals/external/` and never commit it, because the dataset licences forbid that.
- `data/models/statute_classifier.joblib` is the trained statute classifier (about 170 MB), built from IL-TUR's train split. Rebuild it with `python -m evals.external.iltur_lsi --train-classifier` rather than copying it, and never commit it, because it is derived from data under a non-commercial licence.
- `vector_db/`, `vector_db_kb/` and `vector_db_clauses/` hold the Chroma indexes, keyword sidecars and index registries for the demo corpus, the real knowledge base and the clause library. Rebuild them with `legal-rag ingest` or `legal-rag index build` rather than copying them.
- `.engagement/` holds the working files of the engagement: shell scripts that launched measurement rounds (`r0.sh`, `r1.sh`, `r1b.sh`, `sweep.sh`, `scope_dev.sh`, `track.sh`), probe scripts (`probe.py`, `route_dev.py`), the console output and logs of each run (`*.out`, `*.log`, `*.time`), intermediate dev results (`dev-*.json`), job lists for the two LLM tracks (`jobs-gemini.txt`, `jobs-groq.txt`), invalid runs set aside (`invalid/`) and a worktree of the prototype at its baseline commit (`baseline-wt/`). Look here when you need to know how a committed result was produced, but treat the committed results files as the record.
- `results/` holds outputs of the original prototype from May 2026, made before the engagement with a different evaluation method that used keyword relevance. They are kept for history only and none of their numbers are used in any report:
  - `results/rag_latency_breakdown.png` is a bar chart comparing retrieval and generation time for three prototype configurations, and it shows that generation took nearly all of the time (about 9 to 21 seconds). Look at it only to see where the prototype spent its time.
  - `results/retrieval_mode_comparison.png` is a bar chart of P@5, MRR, NDCG@5, hit rate and semantic similarity for three prototype retrieval modes. Look at it only as history, because its labels came from keywords rather than human annotation.
  - `results/rag_evaluation_report.csv` and `results/rag_evaluation_report.xlsx` hold per-question faithfulness, ROUGE, BLEU, context and timing scores for the three prototype configurations. Use them only as history.
  - `results/rag_evaluation_summary.json` summarises those scores and names the prototype's best configuration. Use it only as history.
  - `results/retrieval_quality_report.csv` and `results/retrieval_quality_report.xlsx` hold per-question retrieval metrics for the prototype's three modes. Use them only as history.
  - `results/chunk_size_evaluation.csv` and `results/chunk_size_evaluation.xlsx` score the prototype's chunk sizes. Use them only as history; current chunking choices come from `evals/sweep.py`.
  - `results/chunking_strategy_comparison.csv` and `results/chunking_strategy_matrix.xlsx` compare the prototype's chunking strategies. Use them only as history.
  - `results/golden_dataset_auto.json` and `results/golden_dataset_guided.json` are the prototype's question sets with keyword labels. Do not use them as ground truth, because their labels are keywords rather than human annotations.
  - `results/experiment_run_20260519_055508.log` is the console log of the prototype's experiment run on another machine. Read it only as history.
- `.vscode/` holds this machine's editor settings and is neither tracked nor ignored. Ignore it, or add it to `.gitignore` if it should never be committed.
- `.venv/`, `__pycache__/`, `.mypy_cache/`, `.ruff_cache/` and `.DS_Store` are tool caches and the virtual environment. You never need to open them.
