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
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from ._http import OPENER, is_redirect
from .files import FileAccessError, FileExpired, FileNotFound, FileTooLarge

FILES_URL_ENV = "GENFLEET_FILES_URL"
FILES_TOKEN_ENV = "GENFLEET_FILES_TOKEN"

#: The scheme of a platform file reference.
SCHEME = "genfleet-file:"

_TIMEOUT_S = 30
_MAX_REF = 256

_BY_STATUS: dict[int, type[FileAccessError]] = {404: FileNotFound, 410: FileExpired, 413: FileTooLarge}


class PlatformFileResolver:
    """Reads ``genfleet-file:`` references for the running turn (see the module doc)."""

    def __init__(self, url: str, token: str) -> None:
        if not url or not token:
            raise ValueError("PlatformFileResolver needs a URL and a token")
        self._url = url
        self._token = token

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
        body: dict[str, Any] = {"uri": uri, "max_bytes": max_bytes}
        # The turn is named, never trusted here: the platform checks it is running.
        for key in ("session_id", "turn_id"):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                body[key] = value
        return await asyncio.to_thread(self._read_sync, body, max_bytes)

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


__all__ = ["FILES_TOKEN_ENV", "FILES_URL_ENV", "SCHEME", "PlatformFileResolver"]
