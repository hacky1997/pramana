"""Hermetic experiment configuration.

An evaluation measures a *configuration*; it must be the one written in the committed profile files,
not whatever happens to be in a developer's ``.env``. ``apply`` builds the run's settings from:

* **behaviour** (everything that can change an answer: models, retrieval, agent limits, prompts'
  budgets …) - committed profile files only, on top of the code defaults. Set in the process
  environment it is an error (a run must not depend on a shell); ``.env`` is not read for it.
* **secrets** (API keys) - process environment, else ``.env``. Never in a profile.
* **location** (where this machine keeps the corpus, index, model files, logs; device) - process
  environment, else the profile, else the default. Recorded, not part of the configuration hash:
  moving a checkout does not change what is measured.

``resolved`` gives every behaviour setting with its value - recorded in each result so a number can
always be traced to the exact configuration, and compared by hash (``config_sha256``).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, SecretStr

from legal_rag import settings as settings_mod
from legal_rag.settings import Settings

# Machine-specific: where things are, how logs and traces are shipped. None changes an answer.
LOCATION_FIELDS = frozenset({
    "corpus_dir", "vector_db_dir", "local_qwen_model_dir", "memory_db_path", "device",
    "log_level", "log_format", "log_file", "host", "port", "web_fetch_proxy",
    "langfuse_base_url", "langfuse_environment", "langfuse_sample_rate", "langfuse_capture_io",
    "statute_classifier_path",
})  # fmt: skip


def _env_names(name: str) -> list[str]:
    alias = Settings.model_fields[name].validation_alias
    if isinstance(alias, AliasChoices):
        return [str(c).upper() for c in alias.choices]
    return [name.upper()]


def secret_fields() -> frozenset[str]:
    return frozenset(n for n, f in Settings.model_fields.items() if f.annotation is SecretStr)


def behaviour_fields() -> list[str]:
    secrets = secret_fields()
    return [n for n in Settings.model_fields if n not in secrets and n not in LOCATION_FIELDS]


def _by_env_name(fields: Sequence[str]) -> dict[str, str]:
    return {env: f for f in fields for env in _env_names(f)}


def read_profiles(paths: Sequence[str | Path], overrides: Sequence[str] = ()) -> dict[str, str]:
    """The profiles' settings, later files overriding earlier ones, then ``overrides`` ("KEY=VALUE",
    e.g. one value of a sweep). Unknown names and secrets are refused: a typo would otherwise
    silently measure the default."""
    from dotenv import dotenv_values

    known = _by_env_name(list(Settings.model_fields))
    secret = _by_env_name(sorted(secret_fields()))
    merged: dict[str, str] = {}
    sources: list[tuple[str | Path, dict[str, str | None]]] = [(p, dict(dotenv_values(p))) for p in paths]
    for o in overrides:
        key, sep, value = o.partition("=")
        if not sep:
            raise SystemExit(f"--set {o}: expected KEY=VALUE")
        sources.append(("--set", {key.strip(): value.strip()}))
    for p, values in sources:
        for key, value in values.items():
            name = key.upper()
            if name in secret:
                raise SystemExit(f"{p}: {key} is a secret - keep it in .env, never in a profile")
            if name not in known:
                raise SystemExit(f"{p}: {key} is not a setting of this code (typo, or a removed setting)")
            merged[name] = "" if value is None else value
    return merged


def apply(paths: Sequence[str | Path], env_file: str | Path = ".env", overrides: Sequence[str] = ()) -> Settings:
    """Build the process-wide settings from the profiles (see the module docstring) and make
    ``get_settings()`` return them, so no code path can read ``.env`` behind the profile's back."""
    from dotenv import dotenv_values

    behaviour = _by_env_name(behaviour_fields())
    leaked = sorted(n for n in os.environ if n.upper() in behaviour)
    if leaked:
        raise SystemExit(
            f"behaviour settings in the environment: {', '.join(leaked)} - put them in a profile "
            "(evals/profiles/) so the run is reproducible from the repository"
        )
    profile = read_profiles(paths, overrides)
    secret_env = _by_env_name(sorted(secret_fields()))
    if Path(env_file).is_file():
        for key, value in dotenv_values(env_file).items():
            if key.upper() in secret_env and value and key not in os.environ:
                os.environ[key] = value
    for key, value in profile.items():
        if key in behaviour or key not in os.environ:  # location: the machine's environment wins
            os.environ[key] = value
    Settings.model_config["env_file"] = None  # .env supplied the secrets above, nothing else
    settings_mod.get_settings.cache_clear()
    return settings_mod.get_settings()


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def resolved(settings: Settings) -> dict[str, Any]:
    """Every behaviour setting and its value (secrets and locations excluded)."""
    return {n: _plain(getattr(settings, n)) for n in behaviour_fields()}


def locations(settings: Settings) -> dict[str, Any]:
    return {n: _plain(getattr(settings, n)) for n in sorted(LOCATION_FIELDS)}


def config_sha256(settings: Settings) -> str:
    return hashlib.sha256(json.dumps(resolved(settings), sort_keys=True).encode()).hexdigest()
