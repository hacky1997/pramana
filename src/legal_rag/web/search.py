# Web-search fallback: DuckDuckGo results, fetched defensively.
#
# Scraped pages are untrusted input. We only fetch public http(s) addresses, only parse
# HTML/plain text, cap the bytes read, and stop everything at one hard deadline.
#
# Fetching uses httpcore (the transport under httpx) through its supported extension
# points: a network backend that checks the address every connection actually reached,
# and an optional egress proxy that enforces the policy at the network level.

from __future__ import annotations

import asyncio
import codecs
import ipaddress
import re
import socket
import ssl
import time
import uuid
from collections.abc import Coroutine, Iterable
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Any, TypeVar
from urllib.parse import urljoin, urlparse

import httpcore
from bs4 import BeautifulSoup

from legal_rag.llm import usage
from legal_rag.obs.logging import get_logger
from legal_rag.retrieval.search import RetrievedChunk
from legal_rag.settings import Settings

logger = get_logger(__name__)

T = TypeVar("T")

_ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 3
_HEADERS = [
    (b"User-Agent", b"Mozilla/5.0 (compatible; LegalRAG/1.0)"),
    (b"Accept", b"text/html,application/xhtml+xml,text/plain;q=0.9"),
    (b"Accept-Encoding", b"identity"),  # httpcore does not decompress
]
# Failures of one fetch; each is logged and the fetch is skipped.
_FETCH_ERRORS = (
    httpcore.TimeoutException, httpcore.NetworkError, httpcore.ProtocolError, httpcore.ProxyError,
    httpcore.UnsupportedProtocol, httpcore.LocalProtocolError, ssl.SSLError, OSError, UnicodeError, ValueError,
)  # fmt: skip


class NonPublicAddressError(httpcore.ConnectError):
    """A fetch connected (or would connect) to a private, loopback or link-local address."""


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%", 1)[0])  # drop an IPv6 zone id
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_global


def _is_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname)


def is_public_http_url(url: str) -> bool:
    """Reject non-http(s) schemes and hosts resolving to private/loopback/link-local IPs.

    A pre-check that avoids even opening a connection to an internal address. DNS can answer
    differently when the fetch connects (DNS rebinding), so the connection is checked too
    (``_PublicOnlyBackend``).
    """
    if not _is_http_url(url):
        return False
    parsed = urlparse(url)
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError):
        return False
    return bool(infos) and all(_is_public_ip(str(info[4][0])) for info in infos)


class _PublicOnlyBackend(httpcore.AsyncNetworkBackend):
    """Network backend that refuses a connection whose peer address is not public.

    The address checked is the one the socket actually connected to, after DNS, so a host
    that resolves to a public address for the pre-check and a private one at connect time
    is still refused, before any request bytes are sent.
    """

    def __init__(self) -> None:
        self._inner = httpcore.AnyIOBackend()

    async def connect_tcp(
        self, host: str, port: int, timeout: float | None = None, local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:  # fmt: skip
        stream = await self._inner.connect_tcp(
            host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
        )
        peer = stream.get_extra_info("server_addr")
        ip = str(peer[0]) if peer else ""
        if not ip or not _is_public_ip(ip):
            await stream.aclose()
            raise NonPublicAddressError(f"{host} connected to non-public address {ip or 'unknown'}")
        return stream

    async def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: Iterable[Any] | None = None
    ) -> httpcore.AsyncNetworkStream:
        raise NonPublicAddressError("unix sockets are never fetched")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def _connection_pool(config: Settings) -> httpcore.AsyncConnectionPool:
    """Through WEB_FETCH_PROXY when set: an egress proxy (e.g. Smokescreen) that enforces the
    address policy for the whole network. Otherwise directly, with the connect-time check."""
    n = int(config.web_search_num_results)
    if config.web_fetch_proxy:
        return httpcore.AsyncHTTPProxy(proxy_url=config.web_fetch_proxy, max_connections=n)
    return httpcore.AsyncConnectionPool(network_backend=_PublicOnlyBackend(), max_connections=n)


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> str:
    return next((v.decode("latin-1") for k, v in headers if k.lower() == name), "")


def _charset(content_type: str) -> str:
    m = re.search(r"charset=[\"']?([\w.:-]+)", content_type)
    try:
        return codecs.lookup(m.group(1)).name if m else "utf-8"
    except LookupError:
        return "utf-8"


async def _fetch_text(
    pool: httpcore.AsyncConnectionPool, url: str, timeout: float, max_bytes: int, *, check_dns: bool,
    executor: Executor | None = None,
) -> str | None:  # fmt: skip
    """GET a page, following at most a few redirects, each re-validated. Raises on transport errors."""
    loop = asyncio.get_running_loop()
    ext = {"timeout": {"connect": timeout, "read": timeout, "write": timeout, "pool": timeout}}
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        # DNS is resolved in a worker thread so it cannot block the deadline. Behind a proxy
        # only the scheme is checked: the proxy resolves and enforces the address policy.
        if check_dns:
            allowed = await loop.run_in_executor(executor, is_public_http_url, current)
        else:
            allowed = _is_http_url(current)
        if not allowed:
            logger.warning("Skipping non-public URL: %s", current)
            return None
        async with pool.stream("GET", current, headers=_HEADERS, extensions=ext) as resp:
            if resp.status in _REDIRECT_STATUSES:
                location = _header(resp.headers, b"location")
                if not location:
                    return None
                current = urljoin(current, location)
                continue
            if not 200 <= resp.status < 300:
                logger.info("Skipping %s (HTTP %d)", current, resp.status)
                return None
            ctype = _header(resp.headers, b"content-type").lower()
            if not ctype.startswith(_ALLOWED_CONTENT_TYPES):
                logger.info("Skipping %s (content-type %r)", current, ctype)
                return None
            body = bytearray()
            async for block in resp.aiter_stream():
                body.extend(block)
                if len(body) >= max_bytes:
                    break
            return bytes(body[:max_bytes]).decode(_charset(ctype), errors="replace")
    logger.warning("Too many redirects for %s", url)
    return None


async def _fetch_or_none(
    pool: httpcore.AsyncConnectionPool, url: str, config: Settings, executor: Executor
) -> str | None:
    try:
        return await _fetch_text(
            pool, url, float(config.web_search_timeout), int(config.web_max_response_bytes),
            check_dns=not config.web_fetch_proxy, executor=executor,
        )  # fmt: skip
    except _FETCH_ERRORS as exc:
        logger.warning("Failed to fetch %s: %s: %s", url, type(exc).__name__, exc)
        return None


def _ddgs_text(query: str, num: int, timeout: int) -> list[dict[str, Any]]:
    from ddgs import DDGS

    return list(DDGS(timeout=timeout).text(query, max_results=num))


async def _search_and_fetch(query: str, config: Settings, deadline: float) -> tuple[list[tuple[str, str]], str | None]:
    """Search, then fetch every result in parallel; everything stops at ``deadline``.

    Pages finished by the deadline are kept; fetches still running are cancelled, which
    closes their connections. The search library is synchronous, so it runs in a worker
    thread we stop waiting for at the deadline.
    """
    from ddgs.exceptions import DDGSException

    def left() -> float:
        return max(0.0, deadline - time.monotonic())

    loop = asyncio.get_running_loop()
    num = int(config.web_search_num_results)
    # Our own executor: asyncio.run() would wait for the default one, deadline or not.
    executor = ThreadPoolExecutor(max_workers=num + 1, thread_name_prefix="web")
    try:
        search_timeout = max(1, int(min(config.web_search_timeout, left())))
        search = loop.run_in_executor(executor, _ddgs_text, query, num, search_timeout)
        try:
            results = await asyncio.wait_for(search, left())
        except TimeoutError:
            return [], "web_search: time budget reached during the search"
        except (DDGSException, OSError) as exc:  # OSError: a network failure the library did not wrap
            logger.error("Web search failed: %s: %s", type(exc).__name__, exc)
            return [], f"web_search: {type(exc).__name__}: {exc}"

        urls = [str(r.get("href")) for r in results if r.get("href")]
        if not urls:
            return [], None
        async with _connection_pool(config) as pool:
            tasks = [asyncio.create_task(_fetch_or_none(pool, u, config, executor)) for u in urls]
            done, pending = await asyncio.wait(tasks, timeout=left())
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if pending:
                logger.info("Time budget reached: %d of %d web pages unfinished", len(pending), len(tasks))
            pages = [(u, t.result()) for u, t in zip(urls, tasks, strict=True) if t in done]
        return [(u, text) for u, text in pages if text], None
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _run(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine from synchronous code (graph nodes run in worker threads)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as ex:  # called from inside an event loop
        return ex.submit(asyncio.run, coro).result()


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
        tag.decompose()
    return re.sub(r"\s+", " ", " ".join(soup.stripped_strings)).strip()


def web_search(query: str, config: Settings) -> tuple[list[RetrievedChunk], str | None]:
    """Return (chunks, error). Chunks carry score 0 - the caller scores them.

    The whole search, fetches included, ends by WEB_SEARCH_TOTAL_TIMEOUT or the run's own
    deadline, whichever comes first.
    """
    if not config.web_search_enabled:
        return [], None
    run_left = usage.time_left()
    budget = float(config.web_search_total_timeout)
    if run_left is not None:
        budget = min(budget, run_left)
    if budget <= 0:
        return [], "web_search: time budget reached"

    pages, err = _run(_search_and_fetch(query, config, time.monotonic() + budget))
    chunks: list[RetrievedChunk] = []
    for url, raw in pages:
        text = _html_to_text(raw)
        if len(text) < int(config.web_chunk_min_chars):
            continue
        chunks.append(
            RetrievedChunk(
                id=f"web::{uuid.uuid4().hex}",
                text=text[: int(config.web_chunk_max_chars)],
                score=0.0,
                metadata={"source": url, "chunk_index": 0, "source_type": "web"},
            )
        )
    return chunks, err
