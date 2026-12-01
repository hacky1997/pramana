# agent/web.py
# Web-search fallback: DuckDuckGo results, fetched defensively.
#
# Scraped pages are untrusted input. We only fetch public http(s) URLs (every
# redirect hop is re-checked), only parse HTML/plain text, and cap bytes read.

from __future__ import annotations

import ipaddress
import re
import socket
import uuid
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import utils
from retrieve.retriever import RetrievedChunk

logger = utils.get_logger(__name__)

_ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
_MAX_REDIRECTS = 3
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LegalRAG/1.0)"}


def is_public_http_url(url: str) -> bool:
    """Reject non-http(s) schemes and hosts resolving to private/loopback/link-local IPs."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError):
        return False
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if not addr.is_global:
            return False
    return bool(infos)


def _fetch_text(url: str, timeout: int, max_bytes: int) -> Optional[str]:
    """Fetch a page, following at most a few redirects, each re-validated."""
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        if not is_public_http_url(current):
            logger.warning("Skipping non-public URL: %s", current)
            return None
        with requests.get(current, headers=_HEADERS, timeout=timeout, stream=True, allow_redirects=False) as resp:
            if resp.is_redirect or resp.is_permanent_redirect:
                location = resp.headers.get("Location")
                if not location:
                    return None
                current = urljoin(current, location)
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "").lower()
            if not ctype.startswith(_ALLOWED_CONTENT_TYPES):
                logger.info("Skipping %s (content-type %r)", current, ctype)
                return None
            body = bytearray()
            for block in resp.iter_content(chunk_size=65536):
                body.extend(block)
                if len(body) >= max_bytes:
                    break
            return bytes(body[:max_bytes]).decode(resp.encoding or "utf-8", errors="replace")
    logger.warning("Too many redirects for %s", url)
    return None


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
        tag.decompose()
    return re.sub(r"\s+", " ", " ".join(soup.stripped_strings)).strip()


def web_search(query: str, config: Dict[str, Any]) -> Tuple[List[RetrievedChunk], Optional[str]]:
    """Return (chunks, error). Chunks carry score 0 - the caller scores them."""
    if not config.get("WEB_SEARCH_ENABLED", True):
        return [], None

    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    num = int(config.get("WEB_SEARCH_NUM_RESULTS", 5))
    timeout = int(config.get("WEB_SEARCH_TIMEOUT", 8))
    max_bytes = int(config.get("WEB_MAX_RESPONSE_BYTES", 2_000_000))
    max_chars = int(config.get("WEB_CHUNK_MAX_CHARS", 3000))
    min_chars = int(config.get("WEB_CHUNK_MIN_CHARS", 150))

    try:
        results = list(DDGS().text(query, max_results=num))
    except DDGSException as exc:
        logger.error("Web search failed: %s", exc)
        return [], f"web_search: {type(exc).__name__}: {exc}"

    chunks: List[RetrievedChunk] = []
    for r in results:
        url = r.get("href") or ""
        if not url:
            continue
        try:
            raw = _fetch_text(url, timeout, max_bytes)
        except requests.exceptions.RequestException as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)
            continue
        if not raw:
            continue
        text = _html_to_text(raw)
        if len(text) < min_chars:
            continue
        chunks.append(
            RetrievedChunk(
                id=f"web::{uuid.uuid4().hex}",
                text=text[:max_chars],
                score=0.0,
                metadata={"source": url, "chunk_index": 0, "source_type": "web"},
            )
        )
    return chunks, None
