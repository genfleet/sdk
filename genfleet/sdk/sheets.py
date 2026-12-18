"""Calculation sheets: run a calculation the workspace defined, and list the ones there are.

A workspace can give an agent *calculation sheets*: named calculations with
declared inputs, fixed settings, formulas and outputs, each versioned and
tested by the workspace. The agent supplies the inputs; the platform runs
the sheet and answers the outputs with every intermediate value, the sheet's
version and the settings it used::

    from genfleet.sdk.sheets import SheetError, calculate, list_sheets

    for sheet in await list_sheets():
        print(sheet["sheet"], [i["name"] for i in sheet["inputs"]])

    try:
        result = await calculate("delivery-price", {"distance": 20, "weight": 3})
    except SheetError as exc:
        ...  # exc.code says why; nothing was calculated
    else:
        for output in result["outputs"]:
            print(output["label"], output["value"], output["unit"])

These are plain functions, not tools: an agent that wants its model to run
a sheet wraps them in a tool of its own (see the README).

**What comes back.** :func:`calculate` returns the platform's answer::

    {
        "sheet": "delivery-price", "version": 3, "versionId": "...",
        "outputs":  [{"name": "price", "label": "Price", "unit": "USD", "value": 2000}],
        "cells":    [{"name": "price", "value": 2000}, ...],      # every cell, in order
        "settings": [{"name": "rate", "unit": "per km", "value": 100}, ...],
    }

:func:`list_sheets` returns the sheets the agent can run now, each with
``sheet`` (the name to call it by), ``name``, ``description``, ``version``,
``inputs`` (each input's name, label, type, unit and range) and ``outputs``
(name, label, unit).

**When it fails.** Every failure raises :class:`SheetError`; there is no
partial or estimated result. ``str(error)`` is ``"<code>: <message>"``,
ready to hand to a model as a tool's answer. A caller must never replace a
failed calculation with a figure of its own.

The agent always runs its own sheets: a call names a sheet and its inputs,
never a workspace, an agent or a version. Sheets are used during a turn;
outside one a call raises ``no_turn``, and off the platform
``not_on_platform``, without sending anything.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from ._http import OPENER
from .turn import current_turn

__all__ = [
    "LOCAL_CODES",
    "REFUSAL_CODES",
    "SHEETS_TOKEN_ENV",
    "SHEETS_URL_ENV",
    "SheetError",
    "calculate",
    "list_sheets",
]

SHEETS_URL_ENV = "GENFLEET_CALC_URL"
SHEETS_TOKEN_ENV = "GENFLEET_CALC_TOKEN"

#: The codes the platform refuses a call with. Nothing was calculated.
REFUSAL_CODES: frozenset[str] = frozenset({
    "invalid_request",     # the call could not be read as sent
    "unknown_sheet",       # the agent has no sheet turned on with that name
    "invalid_inputs",      # an input is missing, unknown, of the wrong type or out of range (`problems`)
    "calculation_error",   # the sheet ran into an error or one of its own checks (`reason`, `cell`)
    "sheet_unavailable",   # the sheet has to be saved again by the workspace
    "rate_limited",        # too many calls; wait before trying again
    "credits_exhausted",   # the workspace has used its credits
    "turn_not_running",    # the turn the call was made in has ended
})

#: Answered by the SDK itself; nothing was sent.
LOCAL_CODES: frozenset[str] = frozenset({
    "not_on_platform",  # the platform's variables are not set (a local run)
    "no_turn",          # called outside a running turn
    "invalid_request",  # the sheet name or the inputs cannot be sent
})

#: No usable answer came: the platform is down, slow, or said something this SDK cannot read.
UNAVAILABLE = "unavailable"

_TIMEOUT_S = 20.0
#: The most bytes sent in one call, and read from one answer.
_MAX_REQUEST_BYTES = 32 * 1024
_MAX_ANSWER_BYTES = 256 * 1024
_MAX_SHEET_NAME = 63
_MAX_TURN_REF = 256
_MAX_MESSAGE_CHARS = 500


class SheetError(RuntimeError):
    """A calculation, or the list of sheets, that the platform did not answer with a result.

    ``code`` is one of :data:`REFUSAL_CODES`, :data:`LOCAL_CODES` or
    ``"unavailable"``. ``status`` is the HTTP status, 0 when nothing was sent
    or nothing answered. For ``invalid_inputs``, ``problems`` lists each
    input and what is wrong with it (``[{"input": ..., "problem": ...}]``);
    for ``calculation_error``, ``reason`` names the error and ``cell`` the
    cell it happened in, when there is one.
    """

    def __init__(
        self, code: str, message: str, *, status: int = 0,
        problems: tuple[Mapping[str, str], ...] = (), reason: str | None = None, cell: str | None = None,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status
        self.problems = problems
        self.reason = reason
        self.cell = cell


async def calculate(sheet: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Run the agent's calculation sheet ``sheet`` with ``inputs`` (input name → value).

    Returns the platform's answer: ``sheet``, ``version``, ``versionId``,
    ``outputs``, ``cells`` and ``settings`` (see the module docs). Raises
    :class:`SheetError` when there is no result; nothing is ever estimated.
    """
    if not isinstance(sheet, str) or not 0 < len(sheet) <= _MAX_SHEET_NAME:
        raise SheetError("invalid_request", "sheet must be the name of a calculation sheet")
    if not isinstance(inputs, Mapping) or not all(isinstance(name, str) for name in inputs):
        raise SheetError("invalid_request", "inputs must map input names to values")
    answer = await _call("calculate", {"sheet": sheet, "inputs": dict(inputs)})
    if (
        not isinstance(answer.get("sheet"), str) or not _is_int(answer.get("version"))
        or not all(_is_rows(answer.get(key)) for key in ("outputs", "cells", "settings"))
    ):
        raise SheetError(UNAVAILABLE, "the platform's answer could not be read", status=200)
    return answer


async def list_sheets() -> list[dict[str, Any]]:
    """The calculation sheets the agent can run now, by name, with their inputs and outputs.

    Empty when the workspace has turned none on. Raises :class:`SheetError`
    when the platform cannot be asked.
    """
    sheets = (await _call("list", {})).get("sheets")
    if not _is_rows(sheets):
        raise SheetError(UNAVAILABLE, "the platform's answer could not be read", status=200)
    return sheets


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_rows(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(row, dict) for row in value)


async def _call(op: str, fields: dict[str, Any]) -> dict[str, Any]:
    url, token = os.environ.get(SHEETS_URL_ENV), os.environ.get(SHEETS_TOKEN_ENV)
    if not url or not token:
        raise SheetError("not_on_platform", f"calculation sheets need the platform: {SHEETS_URL_ENV} and {SHEETS_TOKEN_ENV} are not set")
    turn = current_turn()
    session_id, turn_id = turn.get("session_id"), turn.get("turn_id")
    if not all(isinstance(v, str) and 0 < len(v) <= _MAX_TURN_REF for v in (session_id, turn_id)):
        raise SheetError("no_turn", "calculation sheets can only be used while a turn is running")
    try:
        # JSON has no NaN or infinity, and a sheet takes neither.
        data = json.dumps({**fields, "session_id": session_id, "turn_id": turn_id}, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise SheetError("invalid_request", "inputs must hold JSON values only (finite numbers, text, true or false)") from None
    if len(data) > _MAX_REQUEST_BYTES:
        raise SheetError("invalid_request", "the inputs are too large")
    return await asyncio.to_thread(_post, f"{url.rstrip('/')}/{op}", token, data)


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
        raise SheetError(UNAVAILABLE, "the platform did not answer") from None
    parsed = _parsed(raw)
    if status != 200 or not isinstance(parsed, dict):
        raise SheetError(UNAVAILABLE, "the platform's answer could not be read", status=status)
    return parsed


def _parsed(raw: bytes) -> Any:
    if len(raw) > _MAX_ANSWER_BYTES:
        return None
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


def _refusal(status: int, raw: bytes) -> SheetError:
    """The platform's refusal, or ``unavailable`` for anything that is not one (a redirect included)."""
    payload = _parsed(raw)
    code = payload.get("code") if isinstance(payload, dict) else None
    message = payload.get("message") if isinstance(payload, dict) else None
    if not 400 <= status < 500 or code not in REFUSAL_CODES or not isinstance(message, str):
        return SheetError(UNAVAILABLE, "the platform could not run the calculation", status=status)
    problems = payload.get("problems")
    reason, cell = payload.get("reason"), payload.get("cell")
    return SheetError(
        code, message[:_MAX_MESSAGE_CHARS], status=status,
        problems=tuple(
            {"input": p["input"], "problem": p["problem"]}
            for p in (problems if isinstance(problems, list) else [])
            if isinstance(p, dict) and isinstance(p.get("input"), str) and isinstance(p.get("problem"), str)
        ),
        reason=reason if isinstance(reason, str) else None,
        cell=cell if isinstance(cell, str) else None,
    )
