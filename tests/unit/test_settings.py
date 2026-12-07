"""Settings: typed provider specs, list and enum fields, removed settings."""

from __future__ import annotations

import logging
import typing

import pytest

from legal_rag.llm.providers import GroqProvider, OpenAICompatProvider, build_provider
from legal_rag.settings import HostedProvider, Settings, removed_settings_in_use
from tests.unit.fakes import make_settings


@pytest.mark.parametrize("name", typing.get_args(HostedProvider))
def test_every_hosted_provider_resolves_from_its_own_settings(name):
    key_field = "google_api_key" if name == "gemini" else f"{name}_api_key"
    cfg = make_settings(**{key_field: f"key-{name}", f"{name}_model": f"model-{name}"}, llm_timeout=7.0,
                        llm_provider=name)  # fmt: skip
    spec = cfg.provider_spec(name)
    assert (spec.name, spec.api_key, spec.model, spec.timeout) == (name, f"key-{name}", f"model-{name}", 7.0)
    p = build_provider(cfg)
    assert isinstance(p, GroqProvider if name == "groq" else OpenAICompatProvider)
    assert p.name == name and p.model == f"model-{name}"


def test_a_missing_key_names_the_right_variable():
    from legal_rag.llm.providers import LLMError

    with pytest.raises(LLMError, match="GOOGLE_API_KEY"):
        build_provider(make_settings(llm_provider="gemini"))
    with pytest.raises(LLMError, match="MISTRAL_API_KEY"):
        build_provider(make_settings(llm_provider="mistral"))


def test_gemini_rpm_and_timeout_reach_the_client():
    p = build_provider(make_settings(llm_provider="gemini", google_api_key="k", gemini_rpm=30, llm_timeout=9.0))
    assert p._interval == 2.0 and p._timeout == 9.0  # type: ignore[attr-defined]


def test_fallback_providers_parse_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", " Cerebras, gemini ,")
    assert Settings(_env_file=None).llm_fallback_providers == ["cerebras", "gemini"]
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "")
    assert Settings(_env_file=None).llm_fallback_providers == []
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "groq,anthropik")
    with pytest.raises(ValueError, match="llm_fallback_providers"):
        Settings(_env_file=None)


def test_enum_settings_are_checked_at_startup(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert Settings(_env_file=None).log_level == "DEBUG"
    monkeypatch.setenv("LOG_LEVEL", "LOUD")
    with pytest.raises(ValueError, match="log_level"):
        Settings(_env_file=None)
    monkeypatch.delenv("LOG_LEVEL")
    with pytest.raises(ValueError, match="chunking_strategy"):
        make_settings(chunking_strategy="paragraphs")


def test_removed_settings_are_reported_from_env_and_dotenv(tmp_path, monkeypatch):
    for name in ("GROQ_TIMEOUT", "CHROMA_DB_DIR", "GENAI_MODEL", "GENERATION_MODEL", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text("CHROMA_DB_DIR=/old\nGENAI_MODEL=\nLLM_TIMEOUT=30\n")
    monkeypatch.setenv("GROQ_TIMEOUT", "5")
    found = removed_settings_in_use(env)
    assert set(found) == {"GROQ_TIMEOUT", "CHROMA_DB_DIR"}  # an empty value is not "in use"
    assert found["CHROMA_DB_DIR"] == "VECTOR_DB_DIR"
    assert removed_settings_in_use(tmp_path / "missing.env") == {"GROQ_TIMEOUT": found["GROQ_TIMEOUT"]}


def test_an_old_alias_no_longer_sets_the_value(monkeypatch):
    monkeypatch.setenv("CHROMA_DB_DIR", "/somewhere/else")
    assert str(Settings(_env_file=None).vector_db_dir) == "vector_db"


def test_startup_warns_about_removed_settings(monkeypatch, caplog):
    from legal_rag.obs.logging import warn_removed_settings

    monkeypatch.setenv("GROQ_TIMEOUT", "5")
    with caplog.at_level(logging.WARNING):
        warn_removed_settings()
    assert "GROQ_TIMEOUT" in caplog.text and "LLM_TIMEOUT" in caplog.text


def test_web_search_is_off_unless_turned_on():
    """AGENTS.md §6: the agent reads untrusted documents, so it may not send text to an external
    search engine by default."""
    assert Settings.model_fields["web_search_enabled"].default is False
