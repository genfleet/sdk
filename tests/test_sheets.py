"""Calculation sheets are asked of the platform, for the running turn.

A stdlib server stands in for the platform's endpoint: the wire shape (path,
bearer token, the turn reference, the sheet and inputs and nothing else),
the answer as it is returned, and every failure as a ``SheetError``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from genfleet.sdk import Agent, AgentInput, AgentOutput, ToolCall, sheets
from genfleet.sdk.schemas import TOOL_EVENT_KEY
from genfleet.sdk.sheets import (
    SHEETS_TOKEN_ENV,
    SHEETS_URL_ENV,
    SheetError,
    calculate,
    list_sheets,
)
from genfleet.sdk.tool import tool
from genfleet.sdk.turn import call_within

TURN = {"session_id": "session-1", "turn_id": "turn-1"}
ANSWER = {
    "sheet": "delivery-price", "versionId": "v-3", "version": 3,
    "outputs": [{"name": "price", "label": "Price", "unit": "USD", "value": 2000}],
    "cells": [{"name": "base", "value": 1800}, {"name": "price", "value": 2000}],
    "settings": [{"name": "rate", "unit": "per km", "value": 100}],
}
LISTING = {"sheets": [{
    "sheet": "delivery-price", "name": "Delivery price", "description": "", "version": 3,
    "inputs": [{"name": "distance", "label": "Distance", "type": "number", "unit": "km", "min": 1, "max": 500}],
    "outputs": [{"name": "price", "label": "Price", "unit": "USD"}],
}]}


class _Platform(BaseHTTPRequestHandler):
    calls: ClassVar[list[tuple[str, dict, str | None]]] = []
    response: ClassVar[tuple[int, object]] = (200, ANSWER)

    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        _Platform.calls.append((self.path, json.loads(self.rfile.read(length)), self.headers.get("authorization")))
        status, payload = _Platform.response
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        if 300 <= status < 400:
            self.send_header("location", "http://127.0.0.1:9/elsewhere")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture
def platform(monkeypatch):
    _Platform.calls = []
    _Platform.response = (200, ANSWER)
    server = HTTPServer(("127.0.0.1", 0), _Platform)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setenv(SHEETS_URL_ENV, f"http://127.0.0.1:{server.server_port}/calc")
    monkeypatch.setenv(SHEETS_TOKEN_ENV, "spawn-token")
    yield _Platform
    server.shutdown()


async def _in_turn(call, turn: dict = TURN):
    return await call_within(turn, call)


async def _error(call, turn: dict = TURN) -> SheetError:
    with pytest.raises(SheetError) as caught:
        await _in_turn(call, turn)
    return caught.value


# --- The request ---------------------------------------------------------------


async def test_calculate_posts_the_turn_the_sheet_and_the_inputs_and_returns_the_answer(platform):
    result = await _in_turn(calculate("delivery-price", {"distance": 20, "weight": 3}))
    assert result == ANSWER
    assert platform.calls == [(
        "/calc/calculate",
        {"sheet": "delivery-price", "inputs": {"distance": 20, "weight": 3}, "session_id": "session-1", "turn_id": "turn-1"},
        "Bearer spawn-token",
    )]


async def test_list_sheets_posts_the_turn_only_and_returns_the_sheets(platform):
    platform.response = (200, LISTING)
    assert await _in_turn(list_sheets()) == LISTING["sheets"]
    assert platform.calls == [("/calc/list", {"session_id": "session-1", "turn_id": "turn-1"}, "Bearer spawn-token")]


async def test_a_workspace_with_no_sheets_lists_none(platform):
    platform.response = (200, {"sheets": []})
    assert await _in_turn(list_sheets()) == []


async def test_a_call_names_no_workspace_agent_or_version(platform):
    """There is nothing to choose a scope with: the functions take a sheet's name and inputs."""
    await _in_turn(calculate("delivery-price", {"tenantId": "other", "agentName": "other"}))
    sent = platform.calls[0][1]
    assert set(sent) == {"sheet", "inputs", "session_id", "turn_id"}
    assert sent["inputs"] == {"tenantId": "other", "agentName": "other"}  # inputs, for the sheet to refuse


# --- Nothing is sent -----------------------------------------------------------


async def test_off_the_platform_nothing_is_sent(monkeypatch):
    monkeypatch.delenv(SHEETS_URL_ENV, raising=False)
    monkeypatch.delenv(SHEETS_TOKEN_ENV, raising=False)
    assert (await _error(calculate("delivery-price", {}))).code == "not_on_platform"
    assert (await _error(list_sheets())).code == "not_on_platform"


@pytest.mark.parametrize("turn", [{}, {"session_id": "s"}, {"turn_id": "t"}, {"session_id": "", "turn_id": "t"}, {"session_id": "s", "turn_id": "t" * 257}])
async def test_outside_a_running_turn_nothing_is_sent(platform, turn):
    error = await _error(calculate("delivery-price", {"distance": 1}), turn)
    assert (error.code, error.status) == ("no_turn", 0)
    assert (await _error(list_sheets(), turn)).code == "no_turn"
    assert platform.calls == []


@pytest.mark.parametrize(("sheet", "inputs"), [
    ("", {}), (None, {}), ("x" * 64, {}), ("delivery-price", None), ("delivery-price", [1, 2]), ("delivery-price", {1: 2}),
    ("delivery-price", {"distance": float("nan")}), ("delivery-price", {"distance": float("inf")}), ("delivery-price", {"distance": object()}),
    ("delivery-price", {"note": "x" * 40_000}),
])
async def test_a_call_that_cannot_be_sent_is_refused_here(platform, sheet, inputs):
    error = await _error(calculate(sheet, inputs))
    assert (error.code, error.status) == ("invalid_request", 0)
    assert platform.calls == []


# --- Failures ------------------------------------------------------------------


@pytest.mark.parametrize(("status", "payload"), [
    (404, {"code": "unknown_sheet", "message": "this agent has no calculation sheet turned on with that name"}),
    (422, {"code": "sheet_unavailable", "message": "this calculation sheet cannot be used; a member has to save it again"}),
    (429, {"code": "rate_limited", "message": "too many calculations; try again in a minute"}),
    (402, {"code": "credits_exhausted", "message": "this workspace has used its credits; nothing was calculated"}),
    (409, {"code": "turn_not_running", "message": "a calculation can only be asked for while a turn is running"}),
    (400, {"code": "invalid_request", "message": "the request holds sheet and inputs only"}),
])
async def test_a_refusal_raises_with_the_platforms_code_and_message(platform, status, payload):
    platform.response = (status, payload)
    error = await _error(calculate("delivery-price", {"distance": 20}))
    assert (error.code, error.message, error.status) == (payload["code"], payload["message"], status)
    assert str(error) == f"{payload['code']}: {payload['message']}"
    assert payload["code"] in sheets.REFUSAL_CODES


async def test_inputs_out_of_range_say_which_input(platform):
    platform.response = (422, {
        "code": "invalid_inputs", "message": "the inputs do not fit the sheet; nothing was calculated",
        "problems": [{"input": "distance", "problem": "out_of_range"}, {"input": "weight", "problem": "missing", "extra": 1}, "junk"],
    })
    error = await _error(calculate("delivery-price", {"distance": 9000}))
    assert error.code == "invalid_inputs"
    assert error.problems == ({"input": "distance", "problem": "out_of_range"}, {"input": "weight", "problem": "missing"})


async def test_a_check_cell_that_refuses_says_which_cell(platform):
    platform.response = (422, {"code": "calculation_error", "message": "the calculation failed: a check did not hold", "reason": "check_failed", "cell": "within_limit"})
    error = await _error(calculate("delivery-price", {"distance": 20}))
    assert (error.code, error.reason, error.cell) == ("calculation_error", "check_failed", "within_limit")


@pytest.mark.parametrize("response", [
    (500, {"error": "calculation failed"}),
    (502, {"detail": "calculation backend unavailable"}),
    (503, {"detail": "calculation backend is not configured"}),
    (401, {"detail": "invalid calculation token"}),
    (422, {"code": "something_new", "message": "m"}),
    (404, b"<html>not found</html>"),
    (302, {"code": "unknown_sheet", "message": "m"}),
    (200, b"not json"),
    (200, [1, 2]),
    (200, {"sheet": "delivery-price", "version": 3, "outputs": [], "cells": []}),  # no settings
    (200, {"sheet": "delivery-price", "version": True, "outputs": [], "cells": [], "settings": []}),
    (200, {"sheet": "delivery-price", "version": 3, "outputs": [1], "cells": [], "settings": []}),
    (200, {"outputs": [{"name": "price", "value": 2000}]}),
    (201, ANSWER),
])
async def test_anything_else_is_unavailable_never_a_result(platform, response):
    platform.response = response
    error = await _error(calculate("delivery-price", {"distance": 20}))
    assert error.code == "unavailable"
    assert "10.0." not in str(error) and "html" not in str(error)
    platform.response = response if response[0] != 200 else (200, {"sheets": "none"})
    assert (await _error(list_sheets())).code == "unavailable"


async def test_no_answer_at_all_is_unavailable(monkeypatch):
    monkeypatch.setenv(SHEETS_URL_ENV, "http://127.0.0.1:9/calc")
    monkeypatch.setenv(SHEETS_TOKEN_ENV, "spawn-token")
    error = await _error(calculate("delivery-price", {"distance": 20}))
    assert (error.code, error.status) == ("unavailable", 0)


async def test_an_oversized_answer_is_not_a_result(platform):
    platform.response = (200, {**ANSWER, "cells": [{"name": "c", "value": 1, "pad": "x" * 300_000}]})
    assert (await _error(calculate("delivery-price", {"distance": 20}))).code == "unavailable"


async def test_a_redirect_never_carries_the_token(raw_server, monkeypatch):
    raw_server.answer = b"HTTP/1.1 307 Temporary Redirect\r\nlocation: http://127.0.0.1:9/x\r\ncontent-length: 0\r\n\r\n"
    monkeypatch.setenv(SHEETS_URL_ENV, f"http://127.0.0.1:{raw_server.port}/calc")
    monkeypatch.setenv(SHEETS_TOKEN_ENV, "spawn-token")
    assert (await _error(calculate("delivery-price", {"distance": 20}))).code == "unavailable"
    assert len(raw_server.requests) == 1


# --- Inside an agent's own tool ------------------------------------------------


class _Model:
    def __init__(self, *rounds: list[AgentOutput]) -> None:
        self.rounds = list(rounds)
        self.results: list[str] = []
        self.complete = self._complete

    async def _complete(self, messages, tools, stream=True) -> AsyncIterator[AgentOutput]:
        self.results += [m["content"] for m in messages if m.get("role") == "tool"]
        for chunk in self.rounds.pop(0):
            yield chunk


@tool
async def run_sheet(sheet: str, inputs: dict) -> str:
    """Run a calculation sheet."""
    try:
        return json.dumps(await calculate(sheet, inputs))
    except SheetError as exc:
        return f"{exc}. Nothing was calculated."


async def _run(model: _Model) -> list[dict]:
    agent = Agent(role="r", model={"model": "openai/gpt-4o-mini", "api_key": "k"}, tools=[run_sheet])
    agent._provider = model
    events = [o async for o in agent.run(AgentInput(message="price it", metadata=TURN))]
    return [e.metadata[TOOL_EVENT_KEY] for e in events if TOOL_EVENT_KEY in (e.metadata or {})]


def _asks(call_id: str, distance: int) -> list[AgentOutput]:
    return [AgentOutput(tool_calls=[ToolCall(id=call_id, name="run_sheet", arguments={"sheet": "delivery-price", "inputs": {"distance": distance}})])]


async def test_a_tool_that_calculates_is_one_tool_call_per_calculation(platform):
    """What the platform counts: each calculation a model asks for is one announced tool call."""
    model = _Model(_asks("1", 20), _asks("2", 30), [AgentOutput(content="done", done=True)])
    events = await _run(model)
    calls = [e for e in events if e["type"] == "tool_call"]
    assert [(c["id"], c["name"]) for c in calls] == [("1", "run_sheet"), ("2", "run_sheet")]
    assert len([e for e in events if e["type"] == "tool_result"]) == 2
    assert len(platform.calls) == 2
    # The turn the tool ran in is the one the calculation names.
    assert {(c[1]["session_id"], c[1]["turn_id"]) for c in platform.calls} == {("session-1", "turn-1")}
    assert json.loads(model.results[0]) == ANSWER


async def test_a_refused_calculation_reaches_the_model_as_the_refusal_not_a_number(platform):
    platform.response = (422, {"code": "invalid_inputs", "message": "the inputs do not fit the sheet; nothing was calculated",
                               "problems": [{"input": "distance", "problem": "out_of_range"}]})
    model = _Model(_asks("1", 9000), [AgentOutput(content="done", done=True)])
    await _run(model)
    assert model.results == ["invalid_inputs: the inputs do not fit the sheet; nothing was calculated. Nothing was calculated."]
