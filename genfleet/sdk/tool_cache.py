"""A tool's cache (``ctx.cache``): keep a result so the next call can skip the work.

    cached = await ctx.cache.get(url)
    if cached is None:
        cached = fetch(url)
        await ctx.cache.put(url, cached, ttl_seconds=3600)

On the platform the cache belongs to the workspace: every agent of one
workspace that uses the tool shares it, and no other workspace can read it.
The platform decides who may write to it and how much it keeps, so ``put`` may
store nothing. Anywhere else the cache is off: ``get`` returns None and
``put`` returns False.

A cache never fails a tool. Every error is a miss (``get``) or a skipped
write (``put``).

Keys are sent hashed (SHA-256), so a key that is a URL or a query is not
written to any log on the way. Values are JSON.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from ._http import OPENER

__all__ = ["MAX_CACHE_VALUE_BYTES", "TOOL_CACHE_TOKEN_ENV", "TOOL_CACHE_URL_ENV", "ToolCache"]

log = logging.getLogger(__name__)

TOOL_CACHE_URL_ENV = "GENFLEET_TOOL_CACHE_URL"
TOOL_CACHE_TOKEN_ENV = "GENFLEET_TOOL_CACHE_TOKEN"

#: The largest value ``put`` sends, as encoded JSON. A larger one is not stored.
MAX_CACHE_VALUE_BYTES = 256 * 1024

_TIMEOUT_S = 3


class ToolCache:
    """One tool's cache. Built by `ToolContext`; a tool does not make its own."""

    def __init__(self, slug: str | None, env: Mapping[str, str] | None = None) -> None:
        source = os.environ if env is None else env
        self._slug = slug
        self._base = (source.get(TOOL_CACHE_URL_ENV) or "").rstrip("/")
        self._token = source.get(TOOL_CACHE_TOKEN_ENV) or ""

    @property
    def enabled(self) -> bool:
        """Whether there is a cache to talk to."""
        return bool(self._slug and self._base and self._token)

    async def get(self, key: str) -> Any | None:
        """The value stored under ``key``, or None."""
        if not self.enabled:
            return None
        answer = await asyncio.to_thread(self._call, "get", {"tool": self._slug, "key": _hashed(key)})
        if not answer or answer.get("hit") is not True:
            return None
        return answer.get("value")

    async def put(self, key: str, value: Any, ttl_seconds: int) -> bool:
        """Store ``value`` under ``key`` for ``ttl_seconds``. Whether it was stored."""
        if not self.enabled or not isinstance(ttl_seconds, int) or isinstance(ttl_seconds, bool) or ttl_seconds <= 0:
            return False
        try:
            encoded = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            return False
        if len(encoded.encode()) > MAX_CACHE_VALUE_BYTES:
            return False
        body = {"tool": self._slug, "key": _hashed(key), "value": value, "ttl_seconds": ttl_seconds}
        answer = await asyncio.to_thread(self._call, "put", body)
        return bool(answer) and answer.get("stored") is True

    def _call(self, op: str, body: dict[str, Any]) -> dict[str, Any] | None:
        try:
            request = urllib.request.Request(
                f"{self._base}/{op}",
                data=json.dumps(body, allow_nan=False).encode(),
                method="POST",
                headers={"content-type": "application/json", "authorization": f"Bearer {self._token}"},
            )
            with OPENER.open(request, timeout=_TIMEOUT_S) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            # The status only: a body may repeat the request.
            log.debug("tool cache %s refused (%s)", op, exc.code)
            return None
        except Exception as exc:  # noqa: BLE001
            # Everything: a cache must never fail the tool that uses it. A bad
            # URL, a broken answer (`http.client` errors are not `OSError`),
            # a short body, a timeout.
            log.debug("tool cache %s failed (%s)", op, type(exc).__name__)
            return None
        return data if isinstance(data, dict) else None

    def __repr__(self) -> str:
        return f"ToolCache(slug={self._slug!r}, enabled={self.enabled})"


def _hashed(key: str) -> str:
    # "surrogatepass": a key a model wrote can hold half of a character pair,
    # which plain UTF-8 refuses to encode.
    return hashlib.sha256(str(key).encode("utf-8", "surrogatepass")).hexdigest()
