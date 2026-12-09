"""
Typed application settings, the single source of configuration.

Precedence: process environment > .env file > defaults below. Field names map
to upper-case environment variables (``groq_api_key`` ← ``GROQ_API_KEY``).

The app must boot with an empty .env:
  * no GROQ_API_KEY and no local model -> mock LLM provider (answers labelled)
  * empty vector DB                     -> retrieval returns nothing, log says to ingest
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

HostedProvider = Literal["groq", "cerebras", "gemini", "mistral", "openai"]
FallbackProvider = Literal["groq", "cerebras", "gemini", "mistral", "openai", "local"]
ChunkingStrategy = Literal["fixed", "recursive", "sentence", "semantic", "page_aware", "llm_boundary"]

# Settings that no longer exist, and what replaced them. Still set: a warning at startup
# (``removed_settings_in_use``), not a failure, so an old .env keeps booting.
REMOVED_SETTINGS = {
    "GROQ_TIMEOUT": "LLM_TIMEOUT (one timeout for every hosted provider)",
    "CHROMA_DB_DIR": "VECTOR_DB_DIR",
    "GENERATION_MODEL": "LOCAL_QWEN_MODEL_DIR",
    "GENAI_MODEL": "LOCAL_QWEN_MODEL_DIR",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY",
}


@dataclass(frozen=True)
class ProviderSpec:
    """Everything needed to build one hosted provider, resolved from settings."""

    name: str
    api_key: str
    key_env: str  # the variable that holds the key, for error messages
    model: str
    base_url: str | None  # None: the vendor SDK's default (Groq)
    timeout: float
    rpm: int | None
    reasoning_effort: str | None
    reasoning_format: str | None = None  # Groq only


def _detect_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True)

    # ── Data ──────────────────────────────────────────────────────────────
    corpus_dir: Path = Path("data/corpus")
    vector_db_dir: Path = Path("vector_db")
    chroma_collection_name: str = "legal_rag_collection"
    # DECISION (ADR 0002): retrieval-trained BGE-small beat LegalBERT on every retrieval metric.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Hugging Face revision (commit hash or tag) of the embedding model. Pin it in production:
    # an upstream update of the same model name changes the vectors. Part of the index
    # fingerprint, so changing it builds a new index version.
    embedding_model_revision: str | None = None
    device: str = "auto"
    # Index versions kept besides the active one (for rollback) by `legal-rag index gc`.
    index_keep_versions: int = Field(2, ge=0, le=20)
    # How much any retrieval metric may drop when promoting an index version (0 = must not be
    # worse). Both evals run on one machine and dataset, so evals/gate.py's CI allowance (0.05,
    # for float differences between machines) does not apply: on 44 items it would let two
    # questions' worth of regression through (seen with bge-base vs bge-small, 2026-12-04).
    index_promote_tolerance: float = Field(0.0, ge=0.0, le=0.5)
    # What `legal-rag index eval` (and so the promote gate) measures: a dataset and optional fixed
    # subset of its ids. The default works on a fresh clone; a real deployment points it at its own
    # questions, e.g. evals/datasets/external/legalbench_rag.jsonl + legalbench_rag_sample_ids.txt.
    index_eval_dataset: str = "evals/datasets/derived.jsonl"
    index_eval_subset: str | None = None

    # ── LLM ───────────────────────────────────────────────────────────────
    # DECISION: "auto" = Groq if GROQ_API_KEY is set, else the local model if its
    # folder exists, else the labelled mock. Keeps a fresh clone bootable.
    llm_provider: Literal["auto", "groq", "cerebras", "gemini", "mistral", "openai", "local", "mock"] = "auto"
    groq_api_key: SecretStr = SecretStr("")
    # DECISION: a non-reasoning chat model. Routing/grading calls use 4-8 token
    # budgets; reasoning models (openai/gpt-oss-*) spend those on hidden reasoning.
    groq_model: str = "qwen/qwen3.8-27b"
    # Reasoning is switched off at the provider, not stripped afterwards (stripping <think> tags
    # stays only as a backstop). "none" turns qwen3.8's reasoning off; "hidden" keeps any reasoning
    # out of the returned text. Both accepted with and without tools (checked live 2026-12-04).
    # A model that rejects either (HTTP 400) is sent requests without it from then on, with a
    # warning (llm/providers.py: _HostedChatAPI); set it empty to skip that first failed request.
    groq_reasoning_effort: str | None = "none"
    groq_reasoning_format: str | None = "hidden"

    # OpenAI-compatible providers, one generic client (llm/providers.py: OpenAICompatProvider).
    # reasoning_effort: sent only when set. DECISION: Cerebras' qwen-3.8-27b reasons by default
    # and returns nothing within the 4-8 token routing budgets; "none" makes it answer directly
    # (measured 2026-12-01). Gemini answers directly by default and rejects "none" (HTTP 400).
    cerebras_api_key: SecretStr = SecretStr("")
    cerebras_model: str = "qwen-3.8-27b"
    cerebras_base_url: str = "https://api.cerebras.ai/v1"
    cerebras_reasoning_effort: str | None = "none"
    google_api_key: SecretStr = Field(SecretStr(""), validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"))
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_reasoning_effort: str | None = None
    mistral_api_key: SecretStr = SecretStr("")
    mistral_model: str = "mistral-small-2603"  # pinned: what "mistral-small-latest" served on 2026-12-07
    mistral_base_url: str = "https://api.mistral.ai/v1"
    mistral_reasoning_effort: str | None = None
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-5.4-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_reasoning_effort: str | None = None
    llm_timeout: float = 60.0
    # Retries of transient failures (connection, timeout, 408/409/429, 5xx) for every hosted API,
    # never past the run's deadline. A server asking to wait longer than llm_retry_max_wait_s
    # is not waited for: the request fails (and a fallback provider, if any, answers).
    llm_max_retries: int = Field(2, ge=0, le=10)
    llm_retry_max_wait_s: float = Field(10.0, ge=0.1, le=120.0)
    # Providers to try in order when the main one fails, comma-separated, from: groq, cerebras,
    # gemini, mistral, openai, local. Each needs its own key (or model folder); one without is
    # skipped with a warning. A provider that failed transiently rests for llm_fallback_cooldown_s.
    llm_fallback_providers: Annotated[list[FallbackProvider], NoDecode] = Field(default_factory=list)
    llm_fallback_cooldown_s: float = Field(60.0, ge=0.0, le=3600.0)
    # Client-side request pacing per provider (requests/minute); None = no pacing.
    # DECISION: Gemini's free tier returned 429s within a few questions at unpaced speed;
    # 10/min is conservative, check the real per-model limit in Google AI Studio.
    cerebras_rpm: int | None = None
    gemini_rpm: int | None = 10
    mistral_rpm: int | None = None
    openai_rpm: int | None = None

    # Output budgets per LLM call type. DECISION: control calls (domain check, routing,
    # grading) answer one word, but gemini-3.5-flash-lite returns nothing at 4 tokens and
    # answers in 1 token at 8 (measured 2026-12-01), so 8 is the floor. DECISION (2026-12-09): 32.
    # At 8, OpenAI gpt-5.4-mini rejected planner and grader calls with HTTP 400 ("max_tokens ...
    # reached"): 4 of 100 ContractNLI, 1 of 60 LegalBench-RAG, 2 of 57 ACORD and 7 of 25 IL-TUR
    # questions (evals/results/*-E2-*-openai-v0*). A failed grader grades YES unseen; a failed
    # planner routes fast. The grader reads only the first word; the planner looks for COMPLEX.
    control_max_tokens: int = Field(32, ge=4, le=64)
    # DECISION: the input rail's verdict has its own cap. At 8, OpenAI gpt-5.4-mini rejected about
    # one rail call in ten with HTTP 400 ("max_tokens ... reached") on long attacks, which fails the
    # question closed; at 32 none of 30 failed and every reply was still "Yes" or "No" (2026-12-08,
    # docs/adr/0003-guardrails.md). NeMo reads only the first two words, so more room cannot turn a
    # block into a pass. Planner and grader keep control_max_tokens.
    guard_max_tokens: int = Field(32, ge=4, le=64)
    rewrite_max_tokens: int = Field(96, ge=16, le=512)
    verify_max_tokens: int = Field(80, ge=16, le=512)
    agent_turn_max_tokens: int = Field(512, ge=64, le=4096)
    local_qwen_model_dir: Path = Path("./Qwen2.5-1.5B-Instruct")
    max_new_tokens: int = Field(512, ge=16, le=8192)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_context_chars: int = Field(12000, ge=500)
    max_input_tokens: int = Field(8192, ge=512)
    # Qwen3 chat templates read enable_thinking; templates without it ignore the flag.
    local_enable_thinking: bool = False

    # ── Retrieval ─────────────────────────────────────────────────────────
    top_k: int = Field(5, ge=1, le=50)
    hybrid_alpha: float = Field(0.6, ge=0.0, le=1.0)
    generator_top_n: int = Field(5, ge=1, le=20)
    exact_ref_boost: float = Field(0.15, ge=0.0, le=1.0)
    # Retriever (retrieval/retriever.py). "legacy": dense top-N with BM25 blended over those N (the
    # prototype). "scoped": document-type routing, document resolution, and dense + full-corpus
    # BM25, globally and within the resolved documents, fused by reciprocal rank fusion.
    # DECISION: scoped, measured on the held-out evaluation sample (774 LegalBench-RAG questions,
    # 300 IL-TUR cases; evals/results/*F1-*-scoped.json vs *R0-*-hybrid.json): right document in
    # the top 8 0.760 -> 0.937, char recall@8 0.277 -> 0.507 (paired bootstrap 95% CI of the gain
    # [+0.202, +0.260]), IL-TUR recall@10 0.010 -> 0.165. Cost: ~0.4 s per search instead of 0.04 s.
    retriever: Literal["legacy", "scoped"] = "scoped"
    route_doc_types: bool = True
    # Route to one document type only when its centroid is this much closer (cosine) than the next.
    # DECISION: 0.03 = the smallest margin with no wrong route on the dev split (250 questions held
    # out from every eval sample; 2 wrong at 0.02, 12 at 0.01), a wrong route loses the answer.
    doc_route_margin: float = Field(0.03, ge=0.0, le=1.0)
    # Documents searched within, per question. DECISION: 1, measured on the dev split, char recall@8
    # 0.367 (1) vs 0.293 (3) vs 0.225 (5) vs 0.132 (0); document hit@8 0.933 / 0.947 / 0.933 / 0.813.
    scope_docs: int = Field(1, ge=0, le=20)
    resolve_pool: int = Field(20, ge=1, le=200)  # candidates per list when resolving documents
    # RRF constant from the original paper (Cormack et al., 2009), not a tuned knob.
    fusion_k: int = Field(60, ge=1, le=1000)
    # Optional cross-encoder rerank of the fused candidates (e.g. BAAI/bge-reranker-base). DECISION:
    # off. Measured on the dev split it made retrieval worse, right document at rank 1 0.913 ->
    # 0.593, char recall@8 0.367 -> 0.220, search p50 0.34 s -> 3.0 s (evals/results/dev/
    # dev-lbrag-rerank.json vs dev-lbrag-docs1.json): it ranks near-identical clauses of the wrong
    # contract up, undoing the document scoping.
    rerank_model: str | None = None
    rerank_candidates: int = Field(50, ge=1, le=500)
    # Statute identification from facts (retrieval/statutes.py): the classifier's predicted sections
    # join the fusion as one more list when its top section's probability reaches the threshold.
    statute_classifier: bool = False
    statute_classifier_path: Path = Path("data/models/statute_classifier.joblib")
    statute_min_probability: float = Field(0.5, ge=0.0, le=1.0)
    statute_sections: int = Field(10, ge=1, le=100)  # predicted sections whose documents join the list
    statute_scope: bool = False  # also search within the predicted sections' documents (dense and BM25)
    doc_head_chars: int = Field(1500, ge=100, le=20000)  # opening text kept per document (card, title search)
    lexical_max_terms: int = Field(48, ge=1, le=256)  # distinct query words sent to full-text search
    # Hybrid retrieval re-ranks a wider semantic candidate pool: max(top_k * factor, min).
    candidate_pool_factor: int = Field(3, ge=1, le=20)
    candidate_pool_min: int = Field(15, ge=1, le=200)
    # Agent tools: default/maximum chunks per search_corpus call, hits per lookup_provision.
    agent_search_k: int = Field(5, ge=1, le=20)
    agent_search_max_k: int = Field(8, ge=1, le=50)
    provision_hits: int = Field(5, ge=1, le=50)
    provision_candidates: int = Field(200, ge=1, le=5000)  # full-text candidates checked for a citation
    chunk_size: int = Field(256, ge=32)
    chunk_overlap: int = Field(32, ge=0)
    chunking_strategy: ChunkingStrategy = "recursive"
    # Chunks written to the vector store per call (Chroma caps a batch; long merger agreements
    # produce ~700 chunks per file).
    ingest_write_batch: int = Field(1000, ge=1, le=5000)
    # Rows per page when reading a whole collection. Chroma binds one SQL variable per row, so an
    # unpaged read fails on a real corpus ("too many SQL variables" at ~55k chunks).
    scan_page_size: int = Field(5000, ge=1, le=20000)
    # Document type per corpus folder (longest matching prefix of the corpus-relative path);
    # stored on every chunk and used to filter and report by type. Unlisted: the top folder.
    doc_types: dict[str, str] = Field(default_factory=lambda: {
        "legalbench/cuad": "contract", "legalbench/maud": "merger_agreement", "legalbench/contractnli": "nda",
        "legalbench/privacy_qa": "privacy_policy",
        # By Act family: facts read like procedure, so with every Act as one type the procedural
        # codes outrank the offence sections (docs/engagement/06-configuration.md).
        "ipc": "penal_code", "bns": "penal_code", "bnss": "procedure_code", "bsa": "evidence_code",
    })  # fmt: skip
    # Index the corpus at server start (idempotent: unchanged chunks are skipped). On in Docker.
    auto_ingest: bool = False

    # ── Agent ─────────────────────────────────────────────────────────────
    # Fast path: query rewrites before escalating to the agent.
    max_rewrite_loops: int = Field(1, ge=0, le=5)
    max_agent_steps: int = Field(6, ge=1, le=20)
    # Agent context: the last AGENT_FULL_ROUNDS tool rounds are sent in full; earlier results as a
    # digest of AGENT_DIGEST_CHARS per chunk (ids stay, so they can be cited or reopened).
    agent_full_rounds: int = Field(1, ge=0, le=20)
    agent_digest_chars: int = Field(160, ge=0, le=2000)
    max_evidence_chunks: int = Field(8, ge=1, le=20)
    # Answer + verify attempts (1 = no retry). Bounded: never loops.
    max_verify_attempts: int = Field(2, ge=1, le=3)
    verify_answers: bool = True

    # ── Per-request budget ────────────────────────────────────────────────
    run_max_llm_calls: int = Field(24, ge=4, le=200)
    run_max_tokens: int = Field(60_000, ge=1_000)
    run_timeout_s: float = Field(90.0, ge=5.0)

    # ── Web search ────────────────────────────────────────────────────────
    # Off unless a recorded decision turns it on (AGENTS.md §6): the agent reads untrusted documents
    # and would choose the text it sends to an external search engine.
    web_search_enabled: bool = False
    web_search_num_results: int = Field(5, ge=1, le=20)
    web_search_timeout: int = Field(8, ge=1, le=60)
    # Hard limit on one web search, fetches included (also cut to the run's remaining time).
    web_search_total_timeout: float = Field(20.0, ge=1.0, le=300.0)
    # Egress proxy for page fetches, e.g. Smokescreen (http://host:4750). The production way to
    # keep fetches off internal addresses: the proxy enforces it for every process on the host.
    # Unset: fetches connect directly and each connection's address is checked in-process.
    web_fetch_proxy: str | None = None
    web_max_response_bytes: int = Field(2_000_000, ge=10_000)
    web_chunk_max_chars: int = Field(3000, ge=200)
    web_chunk_min_chars: int = Field(150, ge=0)

    # ── Memory ────────────────────────────────────────────────────────────
    memory_db_path: Path = Path("memory/memory.db")
    memory_profile_id: str = "default"
    memory_recent_turns: int = Field(4, ge=0, le=50)
    memory_max_facts: int = Field(10, ge=0, le=100)
    memory_enabled: bool = True
    # Follow-up questions are rewritten into standalone ones by the LLM, using the session's
    # recent turns (one extra call, only when there is history). Off, or if that call fails:
    # the keyword heuristic in memory/store.py attaches the previous question instead.
    memory_condense_query: bool = True

    # ── Server / API ──────────────────────────────────────────────────────
    host: str = "127.0.0.1"
    port: int = Field(8080, ge=1, le=65535)
    # Real questions include whole fact patterns (IL-TUR cases run to several thousand characters).
    max_query_chars: int = Field(8000, ge=10)
    # Calls that only classify or route a question (domain check, planner, rewriter) see at most
    # this many characters of it (head and tail); the answer and verifier calls see all of it.
    control_query_chars: int = Field(1500, ge=200, le=20000)
    max_top_k: int = Field(20, ge=1, le=100)
    max_body_bytes: int = Field(16_384, ge=1024)
    # DECISION: auth off by default so a fresh clone runs; turn on for any public deployment.
    auth_mode: Literal["none", "api_key"] = "none"
    api_keys: SecretStr = SecretStr(
        ""
    )  # comma-separated; generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"`
    # Admin API (document upload/delete, index reload). Off unless keys are set (routes answer
    # 404): a default clone exposes nothing. Separate from API_KEYS: a chat key cannot upload.
    admin_api_keys: SecretStr = SecretStr("")
    # Uploads are capped separately from MAX_BODY_BYTES (which stays small for chat requests).
    max_upload_bytes: int = Field(20_000_000, ge=1024, le=500_000_000)
    ingest_queue_size: int = Field(32, ge=1, le=10_000)  # pending upload/delete jobs before 503
    ingest_job_history: int = Field(200, ge=1, le=100_000)  # finished jobs kept for GET /admin/jobs
    # How long an upload job waits for another writer (a CLI ingest or build) before failing.
    ingest_lock_wait_s: float = Field(120.0, ge=0.0, le=3600.0)
    # DECISION: in-memory token bucket, correct for one instance; use Redis if you scale out.
    rate_limit_per_min: int = Field(20, ge=1)
    rate_limit_burst: int = Field(5, ge=1)
    cors_origins: str = ""  # comma-separated; empty = same-origin only
    metrics_public: bool = True
    # ── Langfuse (obs/langfuse.py; deploy/DEPLOY.md "Observability") ──────
    # Off unless the URL and both keys are set and the langfuse extra is installed.
    langfuse_base_url: str | None = Field(None, validation_alias=AliasChoices("LANGFUSE_BASE_URL", "LANGFUSE_HOST"))
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    # DECISION: prompt and answer text stays out of traces (legal documents, users' questions);
    # traces carry model, tokens, cost, latency, user hash and outcome. True = send the text too.
    langfuse_capture_io: bool = False
    langfuse_sample_rate: float = Field(1.0, ge=0.0, le=1.0)  # share of questions traced
    langfuse_environment: str = Field("default", pattern=r"^[a-z0-9_-]{1,40}$")  # Langfuse's own rule
    # ── LangSmith (obs/langsmith.py; deploy/DEPLOY.md "Observability") ────
    # Off unless the API key and a project are set. The SDK's own auto-tracing switches
    # (LANGSMITH_TRACING, LANGCHAIN_TRACING_V2) are overridden at setup: only this app's observer,
    # with the capture rule below, decides what reaches LangSmith.
    langsmith_api_key: SecretStr = Field(
        SecretStr(""), validation_alias=AliasChoices("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    )
    langsmith_endpoint: str = Field(
        "https://api.smith.langchain.com", validation_alias=AliasChoices("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT")
    )
    langsmith_project: str | None = Field(None, validation_alias=AliasChoices("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"))
    # DECISION (AGENTS.md §9, 2026-12-07): this deployment sends full text to LangSmith
    # (LANGSMITH_CAPTURE_IO=true in its .env). The default stays off, so a deployment that has not
    # made that decision sends run structure, tokens, timings and scores only.
    langsmith_capture_io: bool = False
    langsmith_sample_rate: float = Field(1.0, ge=0.0, le=1.0)  # share of questions traced

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    # None = stdout (server). The terminal chat always logs to a file so the conversation stays readable.
    log_file: Path | None = None

    @field_validator("llm_fallback_providers", mode="before")
    @classmethod
    def _split_providers(cls, v: object) -> object:
        """LLM_FALLBACK_PROVIDERS is comma-separated in the environment ("cerebras, gemini")."""
        return [p.strip().lower() for p in v.split(",") if p.strip()] if isinstance(v, str) else v

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_level(cls, v: object) -> object:
        return v.strip().upper() if isinstance(v, str) else v

    @field_validator("device")
    @classmethod
    def _resolve_device(cls, v: str) -> str:
        return _detect_device() if v.strip().lower() == "auto" else v.strip()

    def candidate_pool(self, top_k: int) -> int:
        """How many semantic candidates to re-rank for a request of ``top_k`` chunks."""
        return max(top_k * self.candidate_pool_factor, self.candidate_pool_min)

    def provider_spec(self, name: HostedProvider) -> ProviderSpec:
        """The settings of one hosted provider. An explicit table: every field is named here,
        so a renamed or missing setting is a type error, not a silent None at runtime."""
        t = self.llm_timeout
        if name == "groq":
            return ProviderSpec("groq", self.groq_api_key.get_secret_value(), "GROQ_API_KEY", self.groq_model, None,
                                t, None, self.groq_reasoning_effort, self.groq_reasoning_format)  # fmt: skip
        if name == "cerebras":
            return ProviderSpec("cerebras", self.cerebras_api_key.get_secret_value(), "CEREBRAS_API_KEY",
                                self.cerebras_model, self.cerebras_base_url, t, self.cerebras_rpm,
                                self.cerebras_reasoning_effort)  # fmt: skip
        if name == "gemini":
            return ProviderSpec("gemini", self.google_api_key.get_secret_value(), "GOOGLE_API_KEY", self.gemini_model,
                                self.gemini_base_url, t, self.gemini_rpm, self.gemini_reasoning_effort)  # fmt: skip
        if name == "mistral":
            return ProviderSpec("mistral", self.mistral_api_key.get_secret_value(), "MISTRAL_API_KEY",
                                self.mistral_model, self.mistral_base_url, t, self.mistral_rpm,
                                self.mistral_reasoning_effort)  # fmt: skip
        if name == "openai":
            return ProviderSpec("openai", self.openai_api_key.get_secret_value(), "OPENAI_API_KEY", self.openai_model,
                                self.openai_base_url, t, self.openai_rpm, self.openai_reasoning_effort)  # fmt: skip
        raise ValueError(f"Unknown hosted provider {name!r}")

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_base_url and self.langfuse_public_key.get_secret_value()
                    and self.langfuse_secret_key.get_secret_value())  # fmt: skip

    @property
    def langsmith_enabled(self) -> bool:
        return bool(self.langsmith_api_key.get_secret_value() and self.langsmith_project)

    @property
    def admin_key_list(self) -> list[str]:
        return [k.strip() for k in self.admin_api_keys.get_secret_value().split(",") if k.strip()]

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.get_secret_value().split(",") if k.strip()]

    @model_validator(mode="after")
    def _auth_needs_keys(self) -> Settings:
        if self.auth_mode == "api_key" and not self.api_key_list:
            raise ValueError("AUTH_MODE=api_key requires API_KEYS")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once."""
    return Settings()


def removed_settings_in_use(env_file: str | Path = ".env") -> dict[str, str]:
    """Removed settings still set in the environment or the .env file -> their replacement."""
    from dotenv import dotenv_values

    names = set(os.environ)
    if Path(env_file).is_file():
        names |= {k for k, v in dotenv_values(env_file).items() if v not in (None, "")}
    return {k: v for k, v in REMOVED_SETTINGS.items() if k in names}
