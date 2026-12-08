# Contributing

Thank you for helping. The rules below keep the measurements in this repository trustworthy, so
please read them before opening a pull request. `AGENTS.md` has the full version.

## Setup

```bash
uv sync --all-extras
uv run pre-commit install
```

## Before you open a pull request

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run python -m evals.report --check   # the README results table is generated, not edited by hand
```

All of it runs offline. Tests that need real embedding models are marked `network` and run with
`uv run pytest -m network`.

## Rules

- **Extend before adding.** If a module already does the job, change it rather than adding a
  file next to it. Tests mirror the modules: `src/legal_rag/x/y.py` is tested in
  `tests/unit/test_y.py`.
- **A change that claims to improve quality brings its numbers.** Run it on the dev split against
  the reference configuration, commit both result files, and let
  `python -m evals.compare --decide <folder>` decide. Test splits are for the final check only.
- **Labels come from people or from the dataset, never from an LLM.** `evals/schema.py` rejects
  LLM-written labels.
- **No dataset text in git.** Commit ids and scripts that download the data, not the data.
- **No secrets in git.** Keys belong in `.env`, which is ignored.
- **Every new or removed file is listed in `INDEX.md`.** A test checks this.
- New settings go in `src/legal_rag/settings.py`, with a comment saying where the default came
  from.

## Licence

By contributing you agree that your contribution is licensed under the Apache License 2.0, the
licence of this repository.
