"""Reading a file a customer sent, on the platform: ``PlatformFileResolver``.

A file a customer sends reaches the turn as a media part whose ``uri`` is a
platform reference (``genfleet-file:<id>``), never its bytes. This resolver
reads such a reference by asking the platform, naming the running turn
(``session_id`` and ``turn_id`` from the turn's metadata) and presenting the
agent's platform token. The platform decides whether this turn may read the
file; the resolver only carries the answer back. Anything not allowed, gone,
or unknown is ``FileNotFound``: the agent learns nothing about files it may
not read.

``Agent`` uses it on its own when the platform has configured it
(``GENFLEET_FILES_URL`` and ``GENFLEET_FILES_TOKEN``) and no other resolver
was given. Elsewhere it is not configured and a reference is not readable.

During a turn of a customer's conversation an agent can also list the
files that customer has sent, including ones from before this turn, and
read any of them::

    from genfleet.sdk.platform_files import customer_files, read_customer_file

    for f in await customer_files():
        if f.mime_type == "application/pdf":
            data = await read_customer_file(f.uri, max_bytes=5_000_000)

Outside such a turn, or without permission to read customers' files, the
list is empty. Off the platform it is empty too.
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._http import OPENER, is_redirect
from .files import (
    FileAccessError,
    FileExpired,
    FileNotFound,
    FileTooLarge,
    UnsupportedReference,
)
from .parts import PLATFORM_FILE_SCHEME
from .turn import current_turn

FILES_URL_ENV = "GENFLEET_FILES_URL"
FILES_TOKEN_ENV = "GENFLEET_FILES_TOKEN"

#: The scheme of a platform file reference.
SCHEME = PLATFORM_FILE_SCHEME

_TIMEOUT_S = 30
_MAX_REF = 256

_BY_STATUS: dict[int, type[FileAccessError]] = {404: FileNotFound, 410: FileExpired, 413: FileTooLarge}
#: The most entries one listing reads, and the most bytes of its answer.
MAX_LISTED_FILES = 50
_MAX_LIST_BYTES = 64 * 1024


@dataclass(frozen=True)
class CustomerFile:
    """One file the customer of the running conversation sent, newest first in a listing."""

    uri: str
    name: str
    mime_type: str
    size: int
    #: When it arrived, ISO 8601.
    received_at: str


def _turn_ref(metadata: Mapping[str, Any]) -> dict[str, str]:
    """The running turn, named: never trusted here, the platform checks it is running."""
    return {k: v for k in ("session_id", "turn_id") if isinstance(v := metadata.get(k), str) and v}


class PlatformFileResolver:
    """Reads ``genfleet-file:`` references for the running turn (see the module doc)."""

    def __init__(self, url: str, token: str) -> None:
        if not url or not token:
            raise ValueError("PlatformFileResolver needs a URL and a token")
        self._url = url
        self._token = token
        # The folder is listed next to where a file is read.
        self._list_url = url[: -len("/read")] + "/list" if url.endswith("/read") else None

    @classmethod
    def from_env(cls) -> PlatformFileResolver | None:
        """The platform's resolver, or None when the platform has not configured one."""
        url, token = os.environ.get(FILES_URL_ENV), os.environ.get(FILES_TOKEN_ENV)
        return cls(url, token) if url and token else None

    def handles(self, uri: str) -> bool:
        return isinstance(uri, str) and uri.startswith(SCHEME) and len(uri) <= _MAX_REF

    async def read(self, uri: str, *, max_bytes: int, metadata: Mapping[str, Any]) -> bytes:
        if not self.handles(uri):
            raise FileNotFound()
        body: dict[str, Any] = {"uri": uri, "max_bytes": max_bytes, **_turn_ref(metadata)}
        return await asyncio.to_thread(self._read_sync, body, max_bytes)

    async def list(self, *, metadata: Mapping[str, Any]) -> list[CustomerFile]:
        """The files of the running turn's customer, newest first; empty outside a customer's conversation.

        Raises ``FileAccessError`` when the platform can't be asked.
        """
        if self._list_url is None:
            return []
        return await asyncio.to_thread(self._list_sync, _turn_ref(metadata))

    def _list_sync(self, body: dict[str, Any]) -> list[CustomerFile]:
        assert self._list_url is not None
        req = urllib.request.Request(
            self._list_url, data=json.dumps(body).encode(), method="POST",
            headers={"content-type": "application/json", "authorization": f"Bearer {self._token}"},
        )
        try:
            with OPENER.open(req, timeout=_TIMEOUT_S) as response:
                raw = response.read(_MAX_LIST_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError):
            raise FileAccessError() from None
        if len(raw) > _MAX_LIST_BYTES:
            raise FileAccessError()
        try:
            files = json.loads(raw)["files"]
        except (ValueError, KeyError, TypeError):
            raise FileAccessError() from None
        if not isinstance(files, list):
            raise FileAccessError()
        out: list[CustomerFile] = []
        for f in files[:MAX_LISTED_FILES]:
            try:
                listed = CustomerFile(
                    uri=f["uri"], name=f["name"], mime_type=f["mime_type"], size=f["size"], received_at=f["received_at"],
                )
            except (KeyError, TypeError):
                raise FileAccessError() from None
            if not (
                self.handles(listed.uri) and isinstance(listed.name, str) and isinstance(listed.mime_type, str)
                and isinstance(listed.size, int) and isinstance(listed.received_at, str)
            ):
                raise FileAccessError()
            out.append(listed)
        return out

    def _read_sync(self, body: dict[str, Any], max_bytes: int) -> bytes:
        req = urllib.request.Request(
            self._url, data=json.dumps(body).encode(), method="POST",
            headers={"content-type": "application/json", "authorization": f"Bearer {self._token}"},
        )
        try:
            with OPENER.open(req, timeout=_TIMEOUT_S) as response:
                # One byte past the cap tells a file that is too large from one that fits.
                data = response.read(max_bytes + 1)
        except urllib.error.HTTPError as exc:
            if is_redirect(exc.code):
                raise FileAccessError() from None
            raise _BY_STATUS.get(exc.code, FileAccessError)() from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise FileAccessError() from None
        if len(data) > max_bytes:
            raise FileTooLarge()
        return data


async def customer_files(metadata: Mapping[str, Any] | None = None) -> list[CustomerFile]:
    """The files the running conversation's customer sent, newest first (at most ``MAX_LISTED_FILES``).

    Empty outside a customer's conversation, without permission to read
    customers' files, or off the platform. ``metadata`` defaults to the
    running turn's. Raises ``FileAccessError`` when the platform can't be asked.
    """
    resolver = PlatformFileResolver.from_env()
    if resolver is None:
        return []
    return await resolver.list(metadata=current_turn() if metadata is None else metadata)


async def read_customer_file(uri: str, *, max_bytes: int, metadata: Mapping[str, Any] | None = None) -> bytes:
    """The bytes of a file from :func:`customer_files` (or a turn's ``genfleet-file:`` part), at most ``max_bytes``.

    Raises ``FileNotFound`` (also when this turn may not read it),
    ``FileExpired``, ``FileTooLarge``, or ``UnsupportedReference`` off the platform.
    """
    resolver = PlatformFileResolver.from_env()
    if resolver is None:
        raise UnsupportedReference()
    data = await resolver.read(uri, max_bytes=max_bytes, metadata=current_turn() if metadata is None else metadata)
    if len(data) > max_bytes:
        raise FileTooLarge()
    return data


__all__ = [
    "FILES_TOKEN_ENV",
    "FILES_URL_ENV",
    "MAX_LISTED_FILES",
    "SCHEME",
    "CustomerFile",
    "PlatformFileResolver",
    "customer_files",
    "read_customer_file",
]
