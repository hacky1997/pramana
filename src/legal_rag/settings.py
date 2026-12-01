"""
Typed application settings - the single source of configuration.

Precedence: process environment > .env file > defaults below. Field names map
to upper-case environment variables (``groq_api_key`` ← ``GROQ_API_KEY``).

The app must boot with an empty .env:
  * no GROQ_API_KEY and no local model -> mock LLM provider (answers labelled)
  * empty vector DB                     -> retrieval returns nothing, log says to ingest
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    vector_db_dir: Path = Field(Path("vector_db"), validation_alias=AliasChoices("VECTOR_DB_DIR", "CHROMA_DB_DIR"))
    chroma_collection_name: str = "legal_rag_collection"
    # DECISION (ADR 0002): retrieval-trained BGE-small beat LegalBERT on every retrieval metric.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    device: str = "auto"

    # ── LLM ───────────────────────────────────────────────────────────────
    # DECISION: "auto" = Groq if GROQ_API_KEY is set, else the local model if its
    # folder exists, else the labelled mock. Keeps a fresh clone bootable.
    llm_provider: Literal["auto", "groq", "local", "mock"] = "auto"
    groq_api_key: SecretStr = SecretStr("")
    # DECISION: a non-reasoning chat model. Routing/grading calls use 4-8 token
    # budgets; reasoning models (openai/gpt-oss-*) spend those on hidden reasoning.
    groq_model: str = "qwen/qwen3.8-27b"
    groq_timeout: float = 60.0
    local_qwen_model_dir: Path = Field(
        Path("./Qwen2.5-1.5B-Instruct"),
        validation_alias=AliasChoices("LOCAL_QWEN_MODEL_DIR", "GENERATION_MODEL", "GENAI_MODEL"),
    )
    max_new_tokens: int = Field(512, ge=16, le=8192)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_context_chars: int = Field(12000, ge=500)
    max_input_tokens: int = Field(8192, ge=512)

    # ── Retrieval ─────────────────────────────────────────────────────────
    top_k: int = Field(5, ge=1, le=50)
    hybrid_alpha: float = Field(0.6, ge=0.0, le=1.0)
    generator_top_n: int = Field(5, ge=1, le=20)
    exact_ref_boost: float = Field(0.15, ge=0.0, le=1.0)
    chunk_size: int = Field(256, ge=32)
    chunk_overlap: int = Field(32, ge=0)
    chunking_strategy: str = "recursive"
    # Index the corpus at server start (idempotent: unchanged chunks are skipped). On in Docker.
    auto_ingest: bool = False

    # ── Agent ─────────────────────────────────────────────────────────────
    # Fast path: query rewrites before escalating to the agent.
    max_rewrite_loops: int = Field(1, ge=0, le=5)
    max_agent_steps: int = Field(6, ge=1, le=20)
    max_evidence_chunks: int = Field(8, ge=1, le=20)
    # Answer + verify attempts (1 = no retry). Bounded: never loops.
    max_verify_attempts: int = Field(2, ge=1, le=3)
    verify_answers: bool = True

    # ── Per-request budget ────────────────────────────────────────────────
    run_max_llm_calls: int = Field(24, ge=4, le=200)
    run_max_tokens: int = Field(60_000, ge=1_000)
    run_timeout_s: float = Field(90.0, ge=5.0)

    # ── Web search ────────────────────────────────────────────────────────
    web_search_enabled: bool = True
    web_search_num_results: int = Field(5, ge=1, le=20)
    web_search_timeout: int = Field(8, ge=1, le=60)
    web_max_response_bytes: int = Field(2_000_000, ge=10_000)
    web_chunk_max_chars: int = Field(3000, ge=200)
    web_chunk_min_chars: int = Field(150, ge=0)

    # ── Memory ────────────────────────────────────────────────────────────
    memory_db_path: Path = Path("memory/memory.db")
    memory_profile_id: str = "default"
    memory_recent_turns: int = Field(4, ge=0, le=50)
    memory_enabled: bool = True

    # ── Server / API ──────────────────────────────────────────────────────
    host: str = "127.0.0.1"
    port: int = Field(8080, ge=1, le=65535)
    max_query_chars: int = Field(2000, ge=10)
    max_top_k: int = Field(20, ge=1, le=100)
    max_body_bytes: int = Field(16_384, ge=1024)
    # DECISION: auth off by default so a fresh clone runs; turn on for any public deployment.
    auth_mode: Literal["none", "api_key"] = "none"
    api_keys: SecretStr = SecretStr(
        ""
    )  # comma-separated; generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"`
    # DECISION: in-memory token bucket - correct for one instance; use Redis if you scale out.
    rate_limit_per_min: int = Field(20, ge=1)
    rate_limit_burst: int = Field(5, ge=1)
    cors_origins: str = ""  # comma-separated; empty = same-origin only
    metrics_public: bool = True
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    # None = stdout (server). The terminal chat always logs to a file so the conversation stays readable.
    log_file: Path | None = None

    @field_validator("device")
    @classmethod
    def _resolve_device(cls, v: str) -> str:
        return _detect_device() if v.strip().lower() == "auto" else v.strip()

    @property
    def groq_key(self) -> str:
        return self.groq_api_key.get_secret_value()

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
