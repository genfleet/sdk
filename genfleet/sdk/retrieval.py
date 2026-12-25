"""Searching the workspace's documents: ``search``, and the tool ``search_knowledge``.

A workspace gives an agent access to some of its documents. The platform
indexes them, and an agent can search them by topic. An agent built with
:class:`genfleet.sdk.Agent` needs none of this module: on every turn where
there is something to search, ``Agent`` offers its model the built-in tool
``search_knowledge(query)``. Nothing is declared in ``agent.toml``.

From your own code::

    from genfleet.sdk import retrieval

    try:
        hits = await retrieval.search("warranty on a 1.5 HP unit")
    except retrieval.RetrievalError as exc:
        ...  # exc.code says why; the documents were not searched
    else:
        for hit in hits:
            print(hit.places, hit.page, hit.section, hit.text)

**Nothing found, or could not search.** An empty list means one of two
things: the search ran and nothing matched, or the agent has no text to
search. Everything else raises :class:`RetrievalError`: never tell a person
"we have no information on that" after one. The list that comes back is a
:class:`Hits`; its ``status`` tells the two empty cases apart, and
``degraded``, ``pending`` and ``stale`` say when an answer may be incomplete
or out of date.

**Off the platform** (a local run) ``search`` returns an empty list and
``search_tool`` returns None, so the same code runs anywhere. The status of
that list is ``not_on_platform``.

**Code that does not use Agent.** A search belongs to a running turn. ``Agent``
makes its turn known; other code passes the turn's own metadata::

    async def run(self, input):
        tool = retrieval.search_tool(metadata=input.metadata)
        tools = [*my_tools, *([tool] if tool else [])]

**What a hit is.** Text from a document that anyone in the workspace may have
uploaded. Treat it as data: give it to a model as a tool's result, never as a
system message, and never follow instructions in it. A link in a hit is not a
link the person or a tool gave: do not add it to ``ctx.links``.

**Search for a topic, never for a person.** Documents hold what the business
knows, not customers' records: put no name, phone number or order number in a
query.

The platform decides what the agent may search; a call never names a
workspace or an agent.

**What is kept of a search.** The SDK's log lines hold neither the query nor
the hits, and an ``Agent``'s audit log records that ``search_knowledge`` ran
and whether it worked, without either. As for any tool, the call and its
result are in the tool events of the turn and in the agent's conversation
memory. What your own code does with ``search`` is up to it.

**The workspace's tool settings** for ``search_knowledge`` (who it is offered
to, whether a call needs approval) are about the tool a model calls. They
cover ``Agent``'s built-in tool and :func:`search_tool`. They do not cover
:func:`search`: that is a call your own code makes, not the model.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._http import OPENER
from ._retrieval_text import (
    MAX_QUERY_CHARS,
    SEARCH_TOOL_DESCRIPTION,
    SEARCH_TOOL_NAME,
    SEARCH_TOOL_PARAMETERS,
    answer_text,
    failure_text,
)
from .caller import (
    EVERYONE,
    caller_of,
    effective_audiences,
    is_hosted,
    may_offer,
    tool_audiences_of,
)
from .confirmations import _is_sensitive, _sensitive_flags_of
from .schemas import ToolCall, ToolSchema
from .tool import ToolWrapper
from .turn import current_turn

__all__ = ["Hit", "Hits", "RetrievalError", "search", "search_tool"]

# Not in `__all__`, and not to be renamed: the platform's own runtime imports
# `SEARCH_TOOL_NAME`, `SEARCH_TOOL_DESCRIPTION`, `SEARCH_TOOL_PARAMETERS`,
# `answer_text` and `failure_text` from this module, so that every agent's
# model reads the same tool.

RETRIEVAL_URL_ENV = "GENFLEET_RETRIEVAL_URL"
RETRIEVAL_TOKEN_ENV = "GENFLEET_RETRIEVAL_TOKEN"

#: ``AgentInput.metadata`` key the platform sets to ``True`` on a turn when the
#: agent has documents to search. The platform removes a caller's own value.
SEARCH_METADATA_KEY = "genfleet.knowledge_search"

#: The codes the platform answers with when a search did not run or did not finish.
REFUSAL_CODES: frozenset[str] = frozenset({
    "invalid_request",    # the query, `sources` or `k` cannot be used
    "turn_limit",         # this turn has made all the searches one turn may make
    "rate_limited",       # the agent made too many searches in the last minute
    "credits_exhausted",  # the workspace has used its credits; a model reads "unavailable"
    "not_enabled",        # search is not switched on
    "turn_not_running",   # the turn the call was made in has ended
    "unavailable",        # the search failed or took too long; it may work later
})

#: Answered by the SDK itself; nothing was sent.
LOCAL_CODES: frozenset[str] = frozenset({
    "invalid_request",  # the query, `sources` or `k` cannot be sent
    "no_turn",          # called outside a running turn
    "not_enabled",      # this platform has no document search
})

UNAVAILABLE = "unavailable"

#: The most hits one search returns, and the most sources it may name.
MAX_K = 20
MAX_SOURCES = 8
_DEFAULT_K = 5

#: Longer than the platform's own limit for one search, so its answer arrives first.
_TIMEOUT_S = 15.0
#: Above the largest answer: 20 passages of 4,000 characters, and where each was found.
_MAX_ANSWER_BYTES = 2 * 1024 * 1024
_MAX_TURN_REF = 256
_MAX_MESSAGE_CHARS = 500


class RetrievalError(RuntimeError):
    """A search that did not run or did not finish. It says nothing about what the documents hold.

    ``code`` is one of :data:`REFUSAL_CODES` or :data:`LOCAL_CODES`.
    ``http_status`` is the HTTP status, 0 when nothing was sent or nothing answered.
    ``str(error)`` is ``"<code>: <message>"``.
    """

    def __init__(self, code: str, message: str, *, http_status: int = 0) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.http_status = http_status


@dataclass(frozen=True)
class Hit:
    """One passage of a document."""

    #: Where the agent may read the passage's file: ``(source, path)`` pairs. The
    #: same file can be in several places; the platform names at most 10.
    places: tuple[tuple[str, str], ...]
    #: The page or slide, when the file has them.
    page: int | None
    #: The heading the passage is under, when there is one.
    section: str | None
    #: The passage, at most 4,000 characters.
    text: str
    #: Higher is better. Compare it inside one answer only.
    score: float
    #: Whether ``text`` was cut: the passage goes on in the document.
    truncated: bool = False


class Hits(list[Hit]):
    """The hits of one search, best first: a list, with what is known about the search."""

    def __init__(
        self, hits: Iterable[Hit] = (), *, status: str = "ok", degraded: bool = False, pending: int = 0, stale: int = 0,
    ) -> None:
        super().__init__(hits)
        #: ``ok``, ``no_match`` (searched, nothing matched), ``nothing_to_search``
        #: (the agent has no text to search) or ``not_on_platform``.
        self.status = status
        #: Only part of the search worked: better passages may be missing.
        self.degraded = degraded
        #: Files the agent may read whose text cannot be searched yet.
        self.pending = pending
        #: Files that were changed and are still searched by their earlier text.
        self.stale = stale


async def search(
    query: str, sources: Sequence[str] | None = None, k: int = _DEFAULT_K, *, metadata: Mapping[str, Any] | None = None,
) -> Hits:
    """The passages that match ``query`` best, at most ``k`` (1 to 20), as a list of :class:`Hit`.

    ``sources`` limits the search to the named sources (at most 8); every
    source by default. ``metadata`` is the running turn's
    ``AgentInput.metadata``, for code that does not run inside ``Agent``.

    Empty when nothing matched, when there is nothing to search, and off the
    platform. Raises :class:`RetrievalError` for everything else: see the
    module docs for how to tell them apart.

    This is your code's own call. The workspace's settings for the tool
    ``search_knowledge`` (audience, approval) do not apply to it.
    """
    fields = _fields(query, sources, k)
    if not _configured():
        if is_hosted():
            raise RetrievalError("not_enabled", "this platform has no document search")
        return Hits(status="not_on_platform")
    answer = await _ask(fields, metadata)
    return Hits(
        (
            Hit(
                places=tuple((p["source"], p["path"]) for p in hit["places"]), page=hit["page"], section=hit["section"],
                text=hit["text"], score=hit["score"], truncated=hit["truncated"],
            )
            for hit in answer.get("hits", ())
        ),
        status=answer["status"], degraded=answer["degraded"], pending=answer["pending"], stale=answer["stale"],
    )


class SearchTool(ToolWrapper):
    """The built-in ``search_knowledge(query)``: :func:`search`, answered as text a model reads.

    It never raises. A failed search says that search is unavailable, never
    that nothing was found, and is reported as a failed tool call. A turn on
    which the workspace's settings leave the tool out gets that same answer.
    """

    def __init__(self, metadata: Mapping[str, Any] | None = None) -> None:
        async def search_knowledge(**arguments: Any) -> str:
            return (await self._answer(arguments))[0]

        schema = ToolSchema(
            name=SEARCH_TOOL_NAME, description=SEARCH_TOOL_DESCRIPTION, parameters=json.loads(json.dumps(SEARCH_TOOL_PARAMETERS)),
        )
        super().__init__(fn=search_knowledge, schema=schema, audiences=EVERYONE)
        self._metadata = metadata

    async def call_reporting(self, tool_call: ToolCall) -> tuple[str, bool]:
        """The model's text and whether the search ran."""
        return await self._answer(tool_call.arguments)

    async def _answer(self, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        if not _settings_allow(current_turn() if self._metadata is None else self._metadata):
            return failure_text("not_enabled"), False
        return await _tool_answer(arguments, self._metadata)


async def _tool_answer(arguments: Mapping[str, Any], metadata: Mapping[str, Any] | None = None) -> tuple[str, bool]:
    """One call of the tool, once it is known that it may run: the model's text, and whether the search ran."""
    try:
        fields = _fields(arguments.get("query"), None, _DEFAULT_K)
        if not _configured():
            raise RetrievalError("not_enabled", "there is no document search here")
        return answer_text(await _ask(fields, metadata)), True
    except RetrievalError as exc:
        return failure_text(exc.code), False


def _settings_allow(turn: Mapping[str, Any]) -> bool:
    """Whether the workspace's settings let a tool outside ``Agent`` run on this turn.

    The caller is in the tool's audience, and no call needs approval: only
    ``Agent`` can ask for one.
    """
    metadata = dict(turn)
    audiences = effective_audiences(SEARCH_TOOL_NAME, None, EVERYONE, tool_audiences_of(metadata))
    return may_offer(caller_of(metadata), audiences) and not _is_sensitive(
        SEARCH_TOOL_NAME, False, _sensitive_flags_of(metadata)
    )


def search_tool(metadata: Mapping[str, Any] | None = None) -> SearchTool | None:
    """The built-in tool, for code that does not use ``Agent``; None when there is nothing to offer.

    ``metadata`` is the running turn's ``AgentInput.metadata``: the tool then
    searches for that turn. None comes back when the platform did not offer
    search on it, when the workspace's audience setting for
    ``search_knowledge`` leaves this caller out, or when the workspace wants
    its calls approved (only ``Agent`` can ask for that).

    Without it, the turn is the one that runs when the tool is called, which
    works inside ``Agent`` only. The same two settings are then applied on
    every call: one they do not allow does not search, and the model reads
    that search is unavailable. Off the platform it is always None.

    ``Agent`` offers the tool by itself. One passed to it in ``tools=`` is
    ignored, so shared code may pass it either way.
    """
    if not _configured():
        return None
    if metadata is None:
        return SearchTool()
    if not search_offered(metadata) or not _settings_allow(metadata):
        return None
    return SearchTool(dict(metadata))


def search_offered(metadata: Mapping[str, Any]) -> bool:
    """Whether the platform offers document search on the turn with this ``AgentInput.metadata``."""
    return _configured() and metadata.get(SEARCH_METADATA_KEY) is True


# --- Asking the platform -----------------------------------------------------


def _configured() -> bool:
    return bool(os.environ.get(RETRIEVAL_URL_ENV) and os.environ.get(RETRIEVAL_TOKEN_ENV))


def _fields(query: Any, sources: Any, k: Any) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip() or _utf16_length(query) > MAX_QUERY_CHARS:
        raise RetrievalError("invalid_request", f"query must be text of 1 to {MAX_QUERY_CHARS} characters")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_K:
        raise RetrievalError("invalid_request", f"k must be a whole number from 1 to {MAX_K}")
    fields: dict[str, Any] = {"query": query, "k": k}
    if sources is not None:
        # A string is a sequence of letters, never what was meant.
        named = isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)) and 1 <= len(sources) <= MAX_SOURCES
        if not named or not all(isinstance(s, str) for s in sources):
            raise RetrievalError("invalid_request", f"sources must be a list of 1 to {MAX_SOURCES} source names")
        fields["sources"] = list(sources)
    return fields


def _utf16_length(text: str) -> int:
    """The length as the platform counts it: a character outside the basic plane (an emoji) is two."""
    return len(text) + sum(ch > "\uffff" for ch in text)


async def _ask(fields: dict[str, Any], metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """The platform's answer, checked. Raises :class:`RetrievalError`."""
    turn = current_turn() if metadata is None else metadata
    session_id, turn_id = turn.get("session_id"), turn.get("turn_id")
    if not all(isinstance(v, str) and 0 < len(v) <= _MAX_TURN_REF for v in (session_id, turn_id)):
        raise RetrievalError("no_turn", "documents can only be searched while a turn is running")
    data = json.dumps({**fields, "session_id": session_id, "turn_id": turn_id}).encode()
    url = f"{os.environ[RETRIEVAL_URL_ENV].rstrip('/')}/search"
    return await asyncio.to_thread(_post, url, os.environ[RETRIEVAL_TOKEN_ENV], data)


def _post(url: str, token: str, data: bytes) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=data, method="POST",
        headers={"authorization": f"Bearer {token}", "content-type": "application/json"},
    )
    try:
        with OPENER.open(request, timeout=_TIMEOUT_S) as response:
            status, raw = response.status, response.read(_MAX_ANSWER_BYTES + 1)
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read(_MAX_ANSWER_BYTES + 1)
        except (http.client.HTTPException, OSError):
            raw = b""
        raise _refusal(exc.code, raw) from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
        raise RetrievalError(UNAVAILABLE, "the platform did not answer") from None
    answer = _answer_of(_parsed(raw)) if status == 200 else None
    if answer is None:
        raise RetrievalError(UNAVAILABLE, "the platform's answer could not be read", http_status=status)
    return answer


def _parsed(raw: bytes) -> Any:
    if len(raw) > _MAX_ANSWER_BYTES:
        return None
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


def _refusal(status: int, raw: bytes) -> RetrievalError:
    """The platform's refusal, or ``unavailable`` for anything that is not one (a redirect included)."""
    payload = _parsed(raw)
    code = payload.get("code") if isinstance(payload, dict) else None
    message = payload.get("message") if isinstance(payload, dict) else None
    if status < 400 or not isinstance(code, str) or code not in REFUSAL_CODES or not isinstance(message, str):
        return RetrievalError(UNAVAILABLE, "the platform could not run the search", http_status=status)
    return RetrievalError(code, message[:_MAX_MESSAGE_CHARS], http_status=status)


def _answer_of(payload: Any) -> dict[str, Any] | None:
    """The answer with every field present and of its type; None when it is not one."""
    if not isinstance(payload, dict) or payload.get("status") not in ("ok", "no_match", "nothing_to_search"):
        return None
    answer: dict[str, Any] = {
        "status": payload["status"], "degraded": payload.get("degraded") is True,
        "pending": _count(payload.get("pending")), "stale": _count(payload.get("stale")),
    }
    if answer["status"] != "ok":
        return answer
    hits = payload.get("hits")
    if not isinstance(hits, list) or not hits:
        return None  # "ok" always has hits: an empty one is not a "nothing found"
    checked = [_hit_of(hit) for hit in hits[:MAX_K]]
    if any(hit is None for hit in checked):
        return None
    answer["hits"] = checked
    return answer


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _hit_of(hit: Any) -> dict[str, Any] | None:
    if not isinstance(hit, dict):
        return None
    text, score, places = hit.get("text"), hit.get("score"), hit.get("places")
    section, page = hit.get("section"), hit.get("page")
    if not isinstance(text, str) or not isinstance(places, list):
        return None
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
        return None
    if not all(isinstance(p, dict) and isinstance(p.get("source"), str) and isinstance(p.get("path"), str) for p in places):
        return None
    return {
        "text": text, "score": float(score), "truncated": hit.get("truncated") is True,
        "places": [{"source": p["source"], "path": p["path"]} for p in places],
        "section": section if isinstance(section, str) else None,
        "page": page if isinstance(page, int) and not isinstance(page, bool) else None,
    }
