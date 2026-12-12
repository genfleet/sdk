"""The platform file resolver names the turn, carries the token, and maps refusals."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from genfleet.sdk import Agent
from genfleet.sdk.files import (
    FileAccessError,
    FileExpired,
    FileNotFound,
    FileTooLarge,
    read_part,
)
from genfleet.sdk.parts import part_for
from genfleet.sdk.platform_files import (
    FILES_TOKEN_ENV,
    FILES_URL_ENV,
    PlatformFileResolver,
)


def _agent(**kw):
    return Agent(role="r", model={"model": "catalog-model"}, model_client=_NoModel(), **kw)


class _NoModel:
    async def complete(self, *a, **k):  # never called
        raise AssertionError


REF = "genfleet-file:0b1e6a52-6f1c-4b8e-9d0e-6f5f1a2b3c4d"


class Platform(BaseHTTPRequestHandler):
    calls: list = []
    answer: tuple = (200, b"%PDF-1.7 bytes")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.calls.append((self.path, body, self.headers.get("authorization")))
        status, data = self.answer
        self.send_response(status)
        if 300 <= status < 400:
            self.send_header("location", "http://elsewhere.invalid/")
        self.send_header("content-type", "application/octet-stream")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def platform():
    Platform.calls = []
    Platform.answer = (200, b"%PDF-1.7 bytes")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Platform)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/files/read"
    server.shutdown()


async def test_reads_a_reference_naming_the_running_turn(platform):
    resolver = PlatformFileResolver(platform, "spawn-token")
    data = await resolver.read(REF, max_bytes=1000, metadata={"session_id": "s-1", "turn_id": "t-1", "other": "x"})
    assert data == b"%PDF-1.7 bytes"
    path, body, auth = Platform.calls[0]
    assert path == "/files/read"
    assert body == {"uri": REF, "max_bytes": 1000, "session_id": "s-1", "turn_id": "t-1"}
    assert auth == "Bearer spawn-token"


@pytest.mark.parametrize(
    ("status", "error"),
    [(404, FileNotFound), (410, FileExpired), (413, FileTooLarge), (500, FileAccessError), (302, FileAccessError)],
)
async def test_maps_refusals(platform, status, error):
    Platform.answer = (status, b"{}")
    with pytest.raises(error):
        await PlatformFileResolver(platform, "t").read(REF, max_bytes=1000, metadata={})


async def test_stops_reading_past_the_cap(platform):
    Platform.answer = (200, b"x" * 50)
    with pytest.raises(FileTooLarge):
        await PlatformFileResolver(platform, "t").read(REF, max_bytes=10, metadata={})


async def test_handles_only_platform_references(platform):
    resolver = PlatformFileResolver(platform, "t")
    assert resolver.handles(REF)
    assert not resolver.handles("https://example.com/file.pdf")
    assert not resolver.handles("mem://abc")
    part = part_for("application/pdf", uri="http://169.254.169.254/latest", name="x.pdf")
    from genfleet.sdk.files import UnsupportedReference

    with pytest.raises(UnsupportedReference):
        await read_part(part, max_bytes=100, metadata={}, resolver=resolver)
    assert Platform.calls == []


async def test_unreachable_is_an_access_error():
    with pytest.raises(FileAccessError):
        await PlatformFileResolver("http://127.0.0.1:1/files/read", "t").read(REF, max_bytes=10, metadata={})


def test_from_env(monkeypatch):
    monkeypatch.delenv(FILES_URL_ENV, raising=False)
    monkeypatch.delenv(FILES_TOKEN_ENV, raising=False)
    assert PlatformFileResolver.from_env() is None
    monkeypatch.setenv(FILES_URL_ENV, "http://engine/files/read")
    assert PlatformFileResolver.from_env() is None
    monkeypatch.setenv(FILES_TOKEN_ENV, "t")
    assert isinstance(PlatformFileResolver.from_env(), PlatformFileResolver)


def test_agent_uses_the_platform_resolver_when_configured(monkeypatch):
    monkeypatch.setenv(FILES_URL_ENV, "http://engine/files/read")
    monkeypatch.setenv(FILES_TOKEN_ENV, "t")
    agent = _agent()
    assert isinstance(agent._files, PlatformFileResolver)
    mine = PlatformFileResolver("http://x/files/read", "u")
    assert _agent(files=mine)._files is mine
    monkeypatch.delenv(FILES_URL_ENV)
    assert _agent()._files is None
