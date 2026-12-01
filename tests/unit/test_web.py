"""Web fetch safety."""

from __future__ import annotations

import pytest

from legal_rag.web.search import is_public_http_url


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "http://127.0.0.1:8080/", "http://localhost/", "http://10.0.0.5/", "ftp://x.org"]
)
def test_web_fetch_rejects_non_public_urls(url):
    assert not is_public_http_url(url)
