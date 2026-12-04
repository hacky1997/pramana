"""Web fetch safety: address checks (before and at connect), proxy mode, hard deadline."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from contextlib import contextmanager, suppress
from typing import ClassVar

import httpcore
import pytest

from legal_rag.llm import usage
from legal_rag.web import search as web_mod
from legal_rag.web.search import is_public_http_url
from tests.unit.fakes import make_settings

PAGE = b"<html><body><p>Section 420 IPC: cheating and dishonestly inducing delivery of property.</p></body></html>"


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "http://127.0.0.1:8080/", "http://localhost/", "http://10.0.0.5/", "ftp://x.org"]
)
def test_web_fetch_rejects_non_public_urls(url):
    assert not is_public_http_url(url)


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.1.2.3", "169.254.169.254", "::1", "::ffff:127.0.0.1", "fe80::1%lo0"])
def test_private_loopback_link_local_and_mapped_addresses_are_not_public(ip):
    assert not web_mod._is_public_ip(ip)


# ─── a local HTTP server (no network) ─────────────────────────────────────────


@contextmanager
def _local_server(routes):
    """Thread-per-connection HTTP server on 127.0.0.1. ``routes``: path -> respond(conn).
    Yields (port, raw requests received)."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    received: list[bytes] = []

    def handle(conn):
        with conn:
            data = conn.recv(65536)
            received.append(data)
            if not data:
                return
            target = data.split(b" ", 2)[1].decode()
            path = "/" + target.split("/", 3)[3] if target.startswith("http") else target  # proxy form
            with suppress(OSError):  # the client gave up (deadline tests): expected
                routes.get(path, _status(404))(conn)

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    try:
        yield srv.getsockname()[1], received
    finally:
        srv.close()


def _status(code):
    def respond(conn):
        conn.sendall(b"HTTP/1.1 %d X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n" % code)

    return respond


def _page(body: bytes = PAGE, delay: float = 0.0):
    def respond(conn):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                     b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body))  # fmt: skip
        if not delay:
            conn.sendall(body)
            return
        for i in range(len(body)):
            conn.sendall(body[i : i + 1])
            time.sleep(delay)

    return respond


def _fetch(url, *, pool=None, check_dns=True):
    async def go():
        async with pool or httpcore.AsyncConnectionPool(network_backend=web_mod._PublicOnlyBackend()) as p:
            return await web_mod._fetch_text(p, url, 5.0, 100_000, check_dns=check_dns)

    return asyncio.run(go())


def _allow_loopback(monkeypatch):
    """Let 127.0.0.1 stand in for a public host (pre-check and connect-time check)."""
    monkeypatch.setattr(web_mod, "_is_public_ip", lambda ip: True)


# ─── address checks ───────────────────────────────────────────────────────────


def test_dns_rebinding_to_a_private_address_is_refused_at_connect(monkeypatch):
    """The pre-check sees a public address; the connection then resolves to loopback."""
    real = socket.getaddrinfo
    answers = iter(["93.184.216.34"])  # first lookup (the pre-check): public

    def rebinding(host, port, *args, **kwargs):
        if host not in ("rebind.example", b"rebind.example"):  # anyio passes bytes
            return real(host, port, *args, **kwargs)
        ip = next(answers, "127.0.0.1")  # every later lookup: loopback
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, int(port or 80)))]

    monkeypatch.setattr(socket, "getaddrinfo", rebinding)
    with _local_server({"/": _page(b"internal secret")}) as (port, received):
        with pytest.raises(web_mod.NonPublicAddressError):
            _fetch(f"http://rebind.example:{port}/")
        time.sleep(0.1)
    assert not any(received), "no request may be sent to a non-public address"


def test_fetch_reads_a_page_and_follows_a_checked_redirect(monkeypatch):
    _allow_loopback(monkeypatch)

    def redirect(conn):
        conn.sendall(b"HTTP/1.1 302 Found\r\nLocation: /page\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")

    with _local_server({"/old": redirect, "/page": _page()}) as (port, _):
        assert _fetch(f"http://127.0.0.1:{port}/old") == PAGE.decode()


def test_non_text_and_error_responses_are_skipped(monkeypatch):
    _allow_loopback(monkeypatch)

    def pdf(conn):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/pdf\r\nContent-Length: 1\r\n\r\nx")

    with _local_server({"/doc.pdf": pdf}) as (port, _):
        assert _fetch(f"http://127.0.0.1:{port}/doc.pdf") is None
        assert _fetch(f"http://127.0.0.1:{port}/missing") is None


def test_through_an_egress_proxy_no_local_dns_is_needed_and_the_proxy_gets_the_request():
    """WEB_FETCH_PROXY: the proxy resolves and enforces the address policy."""
    with _local_server({"/page": _page()}) as (port, received):
        cfg = make_settings(web_fetch_proxy=f"http://127.0.0.1:{port}")
        pool = web_mod._connection_pool(cfg)
        assert isinstance(pool, httpcore.AsyncHTTPProxy)
        assert _fetch("http://intranet.invalid/page", pool=pool, check_dns=False) == PAGE.decode()
    assert received[0].startswith(b"GET http://intranet.invalid/page ")


# ─── the deadline ─────────────────────────────────────────────────────────────


class _FakeDDGS:
    urls: ClassVar[list[str]] = []

    def __init__(self, *a, **k):
        pass

    def text(self, query, max_results):
        return [{"href": u} for u in self.urls[:max_results]]


def _fake_search(monkeypatch, urls):
    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", type("D", (_FakeDDGS,), {"urls": urls}))


def test_pages_fetched_in_parallel_and_slow_ones_cut_off_at_the_run_deadline(monkeypatch):
    _allow_loopback(monkeypatch)
    slow = _page(PAGE * 3, delay=0.02)  # ~6 s in all, though no single read waits long
    with _local_server({"/a": _page(), "/slow": slow, "/b": _page()}) as (port, _):
        _fake_search(monkeypatch, [f"http://127.0.0.1:{port}/{p}" for p in ("a", "slow", "b")])
        cfg = make_settings(web_search_enabled=True, web_chunk_min_chars=0)
        t0 = time.monotonic()
        with usage.run_scope(timeout_s=1.0):
            chunks, err = web_mod.web_search("cheating", cfg)
        elapsed = time.monotonic() - t0
    assert [c.metadata["source"].rsplit("/", 1)[1] for c in chunks] == ["a", "b"] and err is None
    assert elapsed < 2.0  # the slow page did not hold the run past its deadline


def test_total_web_timeout_applies_outside_a_run(monkeypatch):
    _allow_loopback(monkeypatch)
    with _local_server({"/slow": _page(PAGE * 3, delay=0.02)}) as (port, _):
        _fake_search(monkeypatch, [f"http://127.0.0.1:{port}/slow"])
        cfg = make_settings(web_search_enabled=True, web_search_total_timeout=1.0)
        t0 = time.monotonic()
        chunks, _ = web_mod.web_search("cheating", cfg)
    assert chunks == [] and time.monotonic() - t0 < 2.0


def test_slow_search_itself_is_cut_off(monkeypatch):
    import ddgs

    class SlowDDGS(_FakeDDGS):
        def text(self, query, max_results):
            time.sleep(3)
            return []

    monkeypatch.setattr(ddgs, "DDGS", SlowDDGS)
    t0 = time.monotonic()
    with usage.run_scope(timeout_s=0.5):
        chunks, err = web_mod.web_search("cheating", make_settings(web_search_enabled=True))
    assert chunks == [] and "time budget" in err and time.monotonic() - t0 < 1.5


def test_web_search_does_nothing_once_the_run_is_out_of_time(monkeypatch):
    import ddgs

    def boom(*a, **k):
        raise AssertionError("must not search")

    monkeypatch.setattr(ddgs, "DDGS", boom)
    with usage.run_scope(timeout_s=0):
        chunks, err = web_mod.web_search("cheating", make_settings(web_search_enabled=True))
    assert chunks == [] and "time budget" in err


def test_web_search_works_when_called_inside_an_event_loop(monkeypatch):
    _allow_loopback(monkeypatch)
    with _local_server({"/a": _page()}) as (port, _):
        _fake_search(monkeypatch, [f"http://127.0.0.1:{port}/a"])
        cfg = make_settings(web_search_enabled=True, web_chunk_min_chars=0)

        async def inside():
            return web_mod.web_search("cheating", cfg)

        chunks, _ = asyncio.run(inside())
    assert len(chunks) == 1


def test_a_network_error_from_the_search_library_is_reported_not_raised(monkeypatch):
    import ddgs

    class Down(_FakeDDGS):
        def text(self, query, max_results):
            raise ConnectionResetError("connection reset by peer")

    monkeypatch.setattr(ddgs, "DDGS", Down)
    chunks, err = web_mod.web_search("cheating", make_settings(web_search_enabled=True))
    assert chunks == [] and "ConnectionResetError" in err
