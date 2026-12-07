"""Hermetic experiment configuration (evals/profile.py): a measured run's behaviour comes only from
committed profiles and code defaults - never from a developer's .env or shell."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from evals import profile
from evals.run import resume_plan, run_retriever
from legal_rag import settings as settings_mod
from legal_rag.settings import Settings


@pytest.fixture
def clean(tmp_path, monkeypatch):
    """A process with no behaviour settings in its environment, cwd in tmp; restores everything."""
    saved = dict(os.environ)
    behaviour = {e for f in profile.behaviour_fields() for e in profile._env_names(f)}
    for k in list(os.environ):
        if k.upper() in behaviour or k.upper() in {"CORPUS_DIR", "VECTOR_DB_DIR", "GROQ_API_KEY"}:
            del os.environ[k]
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    os.environ.clear()
    os.environ.update(saved)
    Settings.model_config["env_file"] = ".env"
    settings_mod.get_settings.cache_clear()


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_dotenv_behaviour_is_ignored_but_its_secrets_are_used(clean):
    _write(clean / ".env", "MAX_REWRITE_LOOPS=2\nTOP_K=9\nGROQ_API_KEY=gsk-test\n")
    s = profile.apply([_write(clean / "p.env", "")])
    assert s.max_rewrite_loops == Settings.model_fields["max_rewrite_loops"].default  # not .env's 2
    assert s.top_k == Settings.model_fields["top_k"].default
    assert s.groq_api_key.get_secret_value() == "gsk-test"
    assert settings_mod.get_settings() is s  # every code path sees the profile's settings


def test_profiles_layer_in_order_on_top_of_the_defaults(clean):
    a = _write(clean / "a.env", "TOP_K=7\nMAX_AGENT_STEPS=4\n")
    b = _write(clean / "b.env", "TOP_K=3\n")
    s = profile.apply([a, b])
    assert (s.top_k, s.max_agent_steps) == (3, 4)


def test_behaviour_in_the_shell_is_refused(clean):
    os.environ["MAX_REWRITE_LOOPS"] = "2"
    with pytest.raises(SystemExit, match="MAX_REWRITE_LOOPS"):
        profile.apply([_write(clean / "p.env", "")])


@pytest.mark.parametrize("line", ["TOPK=5", "GROQ_API_KEY=gsk-x"])
def test_unknown_names_and_secrets_in_a_profile_are_refused(clean, line):
    with pytest.raises(SystemExit):
        profile.apply([_write(clean / "p.env", line + "\n")])


def test_set_overrides_the_profiles_and_is_checked_like_them(clean):
    a = _write(clean / "a.env", "TOP_K=7\nMAX_AGENT_STEPS=4\n")
    for bad, why in (("TOPK=5", "not a setting"), ("GROQ_API_KEY=gsk-x", "secret"), ("TOP_K", "KEY=VALUE")):
        with pytest.raises(SystemExit, match=why):
            profile.apply([a], overrides=[bad])
    s = profile.apply([a], overrides=["TOP_K=2"])
    assert (s.top_k, s.max_agent_steps) == (2, 4)


def test_location_the_machine_sets_wins_over_the_profile(clean):
    os.environ["VECTOR_DB_DIR"] = "/data/index"
    s = profile.apply([_write(clean / "p.env", "VECTOR_DB_DIR=vector_db_kb\nCORPUS_DIR=data/kb\n")])
    assert (str(s.vector_db_dir), str(s.corpus_dir)) == ("/data/index", "data/kb")


def test_hash_follows_behaviour_not_location(clean):
    base = Settings(_env_file=None)
    assert profile.config_sha256(base) == profile.config_sha256(base.model_copy(update={"vector_db_dir": Path("x")}))
    assert profile.config_sha256(base) != profile.config_sha256(base.model_copy(update={"top_k": base.top_k + 1}))
    assert not set(profile.resolved(base)) & (profile.secret_fields() | profile.LOCATION_FIELDS)


def _meta(**kw):
    m = {"src_tree": "t", "dataset_sha256": "d", "subset_sha256": "s", "mode": "full", "git_dirty": False,
         "settings": {k: "x" for k in ("llm_provider", "llm_model", "retriever", "embedding_model", "collection")},
         "hermetic": True, "config_sha256": "c1", "llm_chain": ["groq:qwen/qwen3.8-27b"]}  # fmt: skip
    m.update(kw)
    return m


def test_resume_refuses_a_different_configuration():
    prev = {"meta": _meta(), "items": []}
    resume_plan(prev, _meta(), [])  # same configuration: allowed
    with pytest.raises(SystemExit, match="configuration differs"):
        resume_plan(prev, _meta(config_sha256="c2"), [])
    with pytest.raises(SystemExit, match="configuration differs"):
        resume_plan(prev, _meta(llm_chain=["gemini:gemini-3.5-flash-lite"]), [])
    with pytest.raises(SystemExit, match="configuration differs"):  # hermetic run from a .env-configured one
        resume_plan({"meta": _meta(hermetic=False, config_sha256=None), "items": []}, _meta(), [])


def test_full_mode_uses_the_configured_retriever_and_an_explicit_provider():
    s = Settings(_env_file=None, llm_provider="groq")
    assert run_retriever(s, "full", None) == "scoped"
    assert run_retriever(s.model_copy(update={"retriever": "legacy"}), "full", None) == "hybrid"
    with pytest.raises(SystemExit, match="RETRIEVER"):
        run_retriever(s, "full", "hybrid")
    with pytest.raises(SystemExit, match="LLM_PROVIDER"):
        run_retriever(s.model_copy(update={"llm_provider": "auto"}), "full", None)
    assert run_retriever(s, "retrieval", None) == "hybrid" and run_retriever(s, "retrieval", "dense") == "dense"


def test_committed_profiles_are_valid(clean, monkeypatch):
    root = Path(__file__).resolve().parents[2] / "evals" / "profiles"
    files = sorted(root.glob("*.env"))
    assert {f.name for f in files} >= {"defaults.env", "kb.env", "llm-gemini.env", "llm-groq.env"}
    for f in files:
        profile.read_profiles([f])  # no unknown names, no secrets
    s = profile.apply([root / "kb.env", root / "llm-groq.env"])
    assert (s.llm_provider, s.llm_fallback_providers, s.chroma_collection_name) == ("groq", [], "legal_kb")
