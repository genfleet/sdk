"""A tool's cache (`ctx.cache`): the platform's when hosted, off elsewhere, never an error."""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from genfleet.sdk import ToolContext
from genfleet.sdk.tool_cache import MAX_CACHE_VALUE_BYTES, TOOL_CACHE_TOKEN_ENV, TOOL_CACHE_URL_ENV, ToolCache

SLUG = "@genfleet/page-read"


class _Cache:
    """The platform's side: a store, plus what each request carried."""

    def __init__(self) -> None:
        self.store: dict[tuple[str, str], object] = {}
        self.requests: list[tuple[str, dict, str]] = []
        self.status = 200
        self.accept_writes = True
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append((self.path, body, self.headers["authorization"]))
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.end_headers()
                    return
                key = (body["tool"], body["key"])
                if self.path.endswith("/put"):
                    if outer.accept_writes:
                        outer.store[key] = body["value"]
                    answer = {"stored": outer.accept_writes}
                else:
                    answer = {"hit": key in outer.store, "value": outer.store.get(key)}
                payload = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.env = {
            TOOL_CACHE_URL_ENV: f"http://127.0.0.1:{self._server.server_port}/tool-cache/",
            TOOL_CACHE_TOKEN_ENV: "spawn-token",
        }

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def platform(monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    cache = _Cache()
    yield cache
    cache.close()


async def test_a_value_is_stored_and_read_back(platform):
    cache = ToolContext(SLUG, platform.env).cache
    assert cache.enabled
    assert await cache.get("https://example.com/a") is None
    assert await cache.put("https://example.com/a", {"title": "صفحة"}, 3600) is True
    assert await cache.get("https://example.com/a") == {"title": "صفحة"}


async def test_the_key_is_sent_hashed_with_the_tool_and_the_token(platform):
    await ToolCache(SLUG, platform.env).put("https://example.com/a?id=7", "v", 60)
    path, body, authorization = platform.requests[0]
    assert path == "/tool-cache/put" and authorization == "Bearer spawn-token"
    assert body == {
        "tool": SLUG,
        "key": hashlib.sha256(b"https://example.com/a?id=7").hexdigest(),
        "value": "v",
        "ttl_seconds": 60,
    }


async def test_two_tools_do_not_share_entries(platform):
    await ToolCache(SLUG, platform.env).put("k", "v", 60)
    assert await ToolCache("@acme/other", platform.env).get("k") is None


async def test_a_write_the_platform_declines_is_not_an_error(platform):
    platform.accept_writes = False
    cache = ToolCache(SLUG, platform.env)
    assert await cache.put("k", "v", 60) is False
    assert await cache.get("k") is None


@pytest.mark.parametrize("status", [302, 401, 403, 404, 413, 429, 500])
async def test_a_failing_platform_is_a_miss_and_a_skipped_write(platform, status):
    platform.status = status
    cache = ToolCache(SLUG, platform.env)
    assert await cache.get("k") is None
    assert await cache.put("k", "v", 60) is False


async def test_an_unreachable_platform_is_a_miss():
    env = {TOOL_CACHE_URL_ENV: "http://127.0.0.1:9/tool-cache", TOOL_CACHE_TOKEN_ENV: "t"}
    cache = ToolCache(SLUG, env)
    assert await cache.get("k") is None and await cache.put("k", "v", 60) is False


@pytest.mark.parametrize(
    "env",
    [{}, {TOOL_CACHE_URL_ENV: "http://127.0.0.1:9"}, {TOOL_CACHE_TOKEN_ENV: "t"}],
)
async def test_off_the_platform_the_cache_is_off(env):
    cache = ToolContext(SLUG, env).cache
    assert not cache.enabled
    assert await cache.get("k") is None and await cache.put("k", "v", 60) is False


async def test_a_tool_without_a_slug_has_no_cache(platform):
    assert not ToolContext(None, platform.env).cache.enabled


@pytest.mark.parametrize("ttl", [0, -1, 1.5, True, None, "60"])
async def test_a_write_needs_a_whole_positive_ttl(platform, ttl):
    assert await ToolCache(SLUG, platform.env).put("k", "v", ttl) is False
    assert platform.requests == []


async def test_a_value_too_large_or_not_json_is_not_sent(platform):
    cache = ToolCache(SLUG, platform.env)
    assert await cache.put("k", "x" * MAX_CACHE_VALUE_BYTES, 60) is False
    assert await cache.put("k", {"when": object()}, 60) is False
    assert await cache.put("k", float("nan"), 60) is False
    assert platform.requests == []


@pytest.mark.parametrize(
    "answer",
    [
        b"garbage\r\n\r\n",                                                     # not HTTP
        b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\nConnection: close\r\n\r\n{",  # a short body
        b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnope",  # not JSON
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n[]",   # not an object
        b"",
    ],
)
async def test_a_broken_answer_is_a_miss_not_an_error(raw_server, answer, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    raw_server.answer = answer
    env = {TOOL_CACHE_URL_ENV: f"http://127.0.0.1:{raw_server.port}/c", TOOL_CACHE_TOKEN_ENV: "t"}
    cache = ToolCache(SLUG, env)
    assert await cache.get("k") is None and await cache.put("k", "v", 60) is False


async def test_a_bad_cache_address_is_a_miss_not_an_error():
    cache = ToolCache(SLUG, {TOOL_CACHE_URL_ENV: "http://a b/x", TOOL_CACHE_TOKEN_ENV: "t"})
    assert await cache.get("k") is None and await cache.put("k", "v", 60) is False


async def test_a_value_nested_too_deep_is_not_stored(platform):
    value: list = []
    for _ in range(100_000):
        value = [value]
    assert await ToolCache(SLUG, platform.env).put("k", value, 60) is False


async def test_a_redirect_is_a_miss_and_the_token_goes_nowhere(raw_server, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    elsewhere = type(raw_server)()
    try:
        raw_server.answer = (
            f"HTTP/1.1 307 Moved\r\nLocation: http://127.0.0.1:{elsewhere.port}/steal\r\n"
            "Content-Length: 0\r\nConnection: close\r\n\r\n"
        ).encode()
        env = {TOOL_CACHE_URL_ENV: f"http://127.0.0.1:{raw_server.port}/c", TOOL_CACHE_TOKEN_ENV: "t"}
        assert await ToolCache(SLUG, env).get("k") is None
        assert elsewhere.requests == []
    finally:
        elsewhere.close()


async def test_a_key_that_is_half_a_character_is_still_a_key(platform):
    cache = ToolCache(SLUG, platform.env)
    assert await cache.put("\ud800", "v", 60) is True
    assert await cache.get("\ud800") == "v"
