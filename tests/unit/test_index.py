"""INDEX.md stays in sync with the repository: every tracked file is listed, and every file it names exists."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "INDEX.md"


def _git(*args: str, check: bool = True) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=check).stdout
    return [p for p in out.split("\0") if p]


@pytest.fixture(scope="module")
def tracked() -> list[str]:
    try:
        return _git("ls-files", "-z")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")


def test_every_tracked_file_is_listed(tracked):
    text = INDEX.read_text(encoding="utf-8")
    missing = [p for p in tracked if f"`{p}`" not in text]
    assert not missing, f"add these files to INDEX.md: {missing}"


def test_every_file_the_index_names_exists(tracked):
    # The committed part of the index (above the git-ignored folders); ignored paths may be absent.
    text = INDEX.read_text(encoding="utf-8").split("## Local folders that git ignores")[0]
    # Paths with a folder and an extension; bare names such as `settings.py` are prose mentions.
    named = {t for t in re.findall(r"`([\w.\-]+/[\w.\-/]+\.[A-Za-z0-9]+)`", text)}
    # git check-ignore exits 1 when nothing is ignored, which is not an error here.
    ignored = set(_git("check-ignore", "-z", "--no-index", *named, check=False)) if named else set()
    gone = sorted(t for t in named - ignored if not (ROOT / t).exists())
    assert not gone, f"INDEX.md names files that do not exist: {gone}"
