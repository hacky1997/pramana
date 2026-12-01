"""Readers and chunking strategies (offline)."""

from __future__ import annotations

import pytest

from legal_rag.ingest.chunking import CHUNKING_STRATEGIES, get_chunker
from legal_rag.ingest.readers import list_corpus_files, read_file

SAMPLE = (
    """
CONTRACT AGREEMENT

SECTION 1. PARTIES
This Agreement is entered into between Alpha Corp ("Company") and Beta LLC ("Contractor").

SECTION 2. TERM
The term of this Agreement shall commence on January 1, 2024 and continue until December 31, 2024.

SECTION 3. TERMINATION
Either party may terminate this Agreement upon 30 days written notice.
"""
    * 10
)


def test_read_txt_and_list(tmp_path):
    (tmp_path / "a.txt").write_text("A legal  document.\n\n\n\nNext para.")
    (tmp_path / "skip.xyz").write_text("x")
    text = read_file(str(tmp_path / "a.txt"))
    assert text == "A legal document.\n\nNext para."
    assert [p.endswith("a.txt") for p in list_corpus_files(str(tmp_path))] == [True]


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "x.xyz"
    path.write_text("content")
    with pytest.raises(ValueError):
        read_file(str(path))


@pytest.mark.parametrize("strategy", CHUNKING_STRATEGIES)
def test_chunking_strategies(strategy):
    chunks = get_chunker(strategy)(SAMPLE, chunk_size=150, chunk_overlap=15)
    assert len(chunks) >= 3
    assert all(isinstance(c, str) and c.strip() for c in chunks)
    assert all(len(c.split()) <= 450 for c in chunks)


def test_structure_pass_never_rewrites_inline_references():
    from legal_rag.ingest.chunking import preserve_legal_structure

    text = (
        "Charged under Section 420 of the IPC; Article 21 applies.\n"
        "SECTION 2: Term\nThe term is one year.\n**Case Name:** A v. B"
    )
    out = preserve_legal_structure(text)
    assert "under Section 420 of the IPC; Article 21 applies." in out  # inline refs untouched
    assert "\n\nSECTION 2: Term\n" in out  # heading kept intact, paragraph break before it
    assert "\n\n**Case Name:** A v. B" in out
    assert out.replace("\n", "") == text.replace("\n", "")  # no characters added except newlines
