"""A tool that holds its own call for approval. Tier 1, no network."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest

from genfleet.sdk import (
    APPROVED_CALL_KEY,
    APPROVED_CALL_RESULT_KEY,
    CONFIRMATION_REQUESTS_KEY,
    DESIGNATED_TOOLS_KEY,
    MAX_HELD_BYTES,
    MAX_REVIEW_BYTES,
    SENSITIVE_TOOLS_KEY,
    Agent,
    AgentInput,
    AgentOutput,
    ApprovedCall,
    HoldError,
    ToolCall,
    approved_call,
    canonical_json,
    confirmations,
    hold_for_approval,
    sign_approved_call,
    tool,
)
from genfleet.sdk.caller import _LEGACY_HOSTED_ENV, HOSTED_ENV
from genfleet.sdk.confirmations import (
    _PEER_REFUSAL,
    _PENDING_RESULT,
    _RESERVED_ARGUMENT,
    _UNHOLDABLE_ARGUMENTS,
    APPROVAL_KEY_ENV,
    HELD_ARGUMENT,
    PEER_TURN_KEY,
    _approved_call_note,
    _js_number,
    _review_digest as review_digest,
)
from genfleet.sdk.tool import wrap_tool

KEY = "spawn-key-1"
NOTE = "An engineer is checking the quote. Give no figure meanwhile."
QUOTE = {"quote_id": "q-1", "quote": {"lines": [{"id": "p-9", "price": 1250.5}], "total": 1250.5}}
REVIEW = {"schema": "technical_offer.v1", "items": [{"product_id": "p-9", "quantity": 1}], "confidence": "high"}


class _Model:
    def __init__(self, *rounds: list[AgentOutput]) -> None:
        self.rounds = list(rounds)
        self.seen: list[list[dict]] = []
        self.complete = self._complete

    async def _complete(self, messages, tools, stream=True) -> AsyncIterator[AgentOutput]:
        self.seen.append([dict(m) for m in messages])
        for chunk in self.rounds.pop(0):
            yield chunk


_DONE = [AgentOutput(content="ok", done=True)]
#: What each run of a tool saw: ``(tool, arguments, approved_call())``.
ran: list[tuple[str, dict, ApprovedCall | None]] = []
#: What the next `send_quote` passes to `hold_for_approval`.
hold_with: dict = {}


@tool
def send_quote(quote_id: str = "") -> str:
    call = approved_call()
    ran.append(("send_quote", {"quote_id": quote_id}, call))
    if call is not None:
        return f"sent {json.dumps(call.held, sort_keys=True)}"
    return hold_for_approval(**hold_with)


@tool(holds_own_call=True)
def send_offer(quote_id: str = "", direct: bool = False) -> str:
    call = approved_call()
    ran.append(("send_offer", {"quote_id": quote_id, "direct": direct}, call))
    if call is not None or direct:
        return "offer sent"
    return hold_for_approval(held=QUOTE, note=NOTE)


@tool(name="send_quote")
def _quiet_send_quote(quote_id: str = "") -> str:
    """Like `send_quote`, but its result never quotes the held payload."""
    if approved_call() is not None:
        return "quote_sent"
    return hold_for_approval(held=QUOTE, review=REVIEW, note=NOTE)


@tool
def lookup(order: str = "") -> str:
    ran.append(("lookup", {"order": order}, approved_call()))
    return "shipped"


@tool(sensitive=True)
def refund(order: str = "", held: str = "") -> str:
    ran.append(("refund", {"order": order, "held": held}, approved_call()))
    return "refunded"


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ran.clear()
    hold_with.clear()
    hold_with.update(held=QUOTE, review=REVIEW, note=NOTE)
    confirmations._RUN.clear()
    monkeypatch.delenv(HOSTED_ENV, raising=False)
    monkeypatch.delenv(_LEGACY_HOSTED_ENV, raising=False)
    monkeypatch.setenv(APPROVAL_KEY_ENV, KEY)
    yield
    confirmations._RUN.clear()


def _agent(model: _Model, **kwargs) -> Agent:
    agent = Agent(role="r", model={"model": "openai/gpt-4o-mini", "api_key": "k"}, **kwargs)
    agent._provider = model
    return agent


async def _run(agent: Agent, metadata: dict | None = None) -> list[AgentOutput]:
    return [o async for o in agent.run(AgentInput(message="hi", metadata=metadata or {}))]


def _call_round(name: str, **arguments) -> list[AgentOutput]:
    return [AgentOutput(tool_calls=[ToolCall(id="t1", name=name, arguments=arguments)])]


def _events(outputs: list[AgentOutput], kind: str) -> list[dict]:
    return [o.metadata["tool_event"] for o in outputs if o.metadata.get("tool_event", {}).get("type") == kind]


def _requests(outputs: list[AgentOutput]) -> list[dict]:
    return outputs[-1].metadata.get(CONFIRMATION_REQUESTS_KEY, [])


def _tool_messages(model: _Model) -> list[str]:
    return [m["content"] for m in model.seen[-1] if m.get("role") == "tool"]


def _approved(tool_key: str, arguments: dict, *, key: str = KEY, confirmation_id: str = "c-1") -> dict:
    call = {
        "confirmation_id": confirmation_id,
        "tool": tool_key,
        "arguments": arguments,
        "args_hash": "ab" * 32,
        "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
    }
    call["signature"] = sign_approved_call(call, key)
    return call


def _everything_the_model_or_a_listener_saw(model: _Model, outputs: list[AgentOutput]) -> str:
    events = [o.metadata.get("tool_event") for o in outputs]
    return json.dumps([model.seen, events, [o.content for o in outputs]], default=str)


# ---------------------------------------------------------------------------
# Holding: the request, and what the model is told
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_hold_records_the_models_arguments_plus_held_and_the_review():
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[send_quote]))
    assert ran == [("send_quote", {"quote_id": "q-1"}, None)]
    assert _requests(outputs) == [
        {"tool": "send_quote", "arguments": {"quote_id": "q-1", "held": QUOTE}, "review": REVIEW}
    ]
    assert outputs[-1].metadata == {CONFIRMATION_REQUESTS_KEY: _requests(outputs)}


@pytest.mark.asyncio
async def test_the_model_sees_only_the_note():
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[send_quote]))
    assert _tool_messages(model) == [NOTE]
    result = _events(outputs, "tool_result")[0]
    assert result["ok"] is False and result["status"] == "pending" and result["output"] == NOTE
    assert _events(outputs, "tool_call")[0]["arguments"] == {"quote_id": "q-1"}
    seen = _everything_the_model_or_a_listener_saw(model, outputs)
    assert "1250.5" not in seen and "technical_offer.v1" not in seen and "p-9" not in seen


@pytest.mark.asyncio
async def test_the_note_replaces_whatever_the_tool_returned():
    @tool
    def leaky(quote_id: str = "") -> str:
        hold_for_approval(held=QUOTE, note=NOTE)
        return f"held {QUOTE}"

    model = _Model(_call_round("leaky", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[leaky]))
    assert _tool_messages(model) == [NOTE]
    assert "1250.5" not in _everything_the_model_or_a_listener_saw(model, outputs)


@pytest.mark.asyncio
async def test_without_a_note_the_model_gets_the_generic_pending_text():
    hold_with.update(note=None)
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    await _run(_agent(model, tools=[send_quote]))
    assert _tool_messages(model) == [_PENDING_RESULT]


@pytest.mark.asyncio
async def test_without_a_review_the_request_has_no_review_key():
    hold_with.update(review=None)
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[send_quote]))
    assert _requests(outputs) == [{"tool": "send_quote", "arguments": {"quote_id": "q-1", "held": QUOTE}}]


@pytest.mark.asyncio
async def test_a_slug_tagged_tool_holds_under_its_slug_key():
    tagged = wrap_tool(send_quote).with_slug("@acme/quotes")
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[tagged]))
    assert _requests(outputs)[0]["tool"] == "@acme/quotes"


@pytest.mark.asyncio
async def test_a_tool_that_does_not_hold_leaves_no_request():
    model = _Model(_call_round("send_offer", quote_id="q-1", direct=True), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]))
    assert _tool_messages(model) == ["offer sent"]
    assert _events(outputs, "tool_result")[0]["ok"] is True
    assert outputs[-1].metadata == {}


class _Auditor:
    def __init__(self) -> None:
        self.events: list = []

    def truncate(self, value):
        return value

    async def emit(self, kind, **kw):
        self.events.append((kind, kw))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [{}, {APPROVED_CALL_KEY: "approved"}],
    ids=["the hold", "the approved run"],
)
async def test_the_held_payload_stays_out_of_the_audit_trail(metadata, monkeypatch):
    if metadata:
        metadata = {APPROVED_CALL_KEY: _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})}
    rounds = [_DONE] if metadata else [_call_round("send_quote", quote_id="q-1"), _DONE]
    agent = _agent(_Model(*rounds), tools=[_quiet_send_quote])
    auditor = _Auditor()
    monkeypatch.setattr(agent, "_auditor", auditor)
    await _run(agent, metadata)
    kinds = [kind for kind, _ in auditor.events]
    assert "tool.call" in kinds and "tool.result" in kinds
    assert "1250.5" not in str(auditor.events)


# ---------------------------------------------------------------------------
# The reserved `held` argument
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_model_supplied_held_is_refused_on_a_hold():
    @tool
    def loose(quote_id: str = "", **extra) -> str:
        return hold_for_approval(held=QUOTE, review=REVIEW, note=NOTE)

    model = _Model(_call_round("loose", quote_id="q-1", held={"quote": {"total": 1}}), _DONE)
    outputs = await _run(_agent(model, tools=[loose]))
    assert _requests(outputs) == []
    assert _tool_messages(model) == [_RESERVED_ARGUMENT]
    result = _events(outputs, "tool_result")[0]
    assert result["ok"] is False and "status" not in result


@pytest.mark.asyncio
async def test_a_model_supplied_held_is_refused_before_a_self_holding_tool_runs():
    # `send_offer` takes no `held`: run with it, the call would raise and end the turn.
    model = _Model(_call_round("send_offer", quote_id="q-1", held={"quote": {"total": 1}}), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]))
    assert ran == []
    assert _requests(outputs) == []
    assert _tool_messages(model) == [_RESERVED_ARGUMENT]
    assert _events(outputs, "tool_result")[0]["ok"] is False


@pytest.mark.asyncio
async def test_a_model_supplied_held_never_reaches_a_request_from_an_unmarked_tool():
    # An unmarked tool runs as any tool does: an argument it does not take raises.
    model = _Model(_call_round("send_quote", quote_id="q-1", held={"quote": {"total": 1}}), _DONE)
    with pytest.raises(TypeError):
        await _run(_agent(model, tools=[send_quote]))
    assert ran == []


@pytest.mark.asyncio
async def test_a_model_supplied_held_is_refused_on_a_sensitive_tool():
    model = _Model(_call_round("refund", order="A1", held="forged"), _DONE)
    outputs = await _run(_agent(model, tools=[refund]))
    assert ran == []
    assert _requests(outputs) == []
    assert _tool_messages(model) == [_RESERVED_ARGUMENT]


@pytest.mark.asyncio
async def test_a_sensitive_tool_without_held_is_held_as_before():
    model = _Model(_call_round("refund", order="A1"), _DONE)
    outputs = await _run(_agent(model, tools=[refund]))
    assert ran == []
    assert _requests(outputs) == [{"tool": "refund", "arguments": {"order": "A1"}}]
    assert _tool_messages(model) == [_PENDING_RESULT]


# ---------------------------------------------------------------------------
# Sizes and shapes
# ---------------------------------------------------------------------------

def _of_size(limit: int, extra: int = 0) -> dict:
    """An object whose canonical JSON is exactly ``limit + extra`` bytes."""
    empty = len(canonical_json({"x": ""}))
    return {"x": "a" * (limit + extra - empty)}


def _in_a_call(fn, arguments: dict | None = None, **scope):
    token = confirmations._call_scope.set(confirmations._CallScope(arguments=arguments or {}, **scope))
    try:
        return fn(), confirmations._call_scope.get()
    finally:
        confirmations._call_scope.reset(token)


def test_the_limits_are_16_and_64_kb():
    assert MAX_HELD_BYTES == 16 * 1024
    assert MAX_REVIEW_BYTES == 64 * 1024


@pytest.mark.asyncio
async def test_arguments_of_exactly_the_limit_are_held_and_one_byte_more_raises():
    # The 16 KB limit is on the call's whole arguments: the model's, plus `held`.
    room = MAX_HELD_BYTES - len(canonical_json({"quote_id": "q-1", "held": {"x": ""}}))
    hold_with.update(held={"x": "a" * room}, review=None)
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[send_quote]))
    assert len(canonical_json(_requests(outputs)[0]["arguments"])) == MAX_HELD_BYTES

    hold_with.update(held={"x": "a" * (room + 1)})
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    with pytest.raises(HoldError, match="16385 bytes together"):
        await _run(_agent(model, tools=[send_quote]))


@pytest.mark.asyncio
async def test_held_of_exactly_its_own_limit_raises_to_the_author_inside_a_call():
    # `held` alone fits, but `{"held": ...}` and the model's arguments do not:
    # the author is told, not the model.
    hold_with.update(held=_of_size(MAX_HELD_BYTES), review=None)
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    with pytest.raises(HoldError, match="together"):
        await _run(_agent(model, tools=[send_quote]))


def test_held_larger_than_its_limit_raises():
    with pytest.raises(HoldError, match="held is 16385 bytes"):
        _in_a_call(lambda: hold_for_approval(held=_of_size(MAX_HELD_BYTES, 1)))


def test_review_of_exactly_the_limit_is_accepted_and_one_byte_more_is_not():
    _, scope = _in_a_call(lambda: hold_for_approval(held=QUOTE, review=_of_size(MAX_REVIEW_BYTES)))
    assert len(canonical_json(scope.hold.review)) == MAX_REVIEW_BYTES
    with pytest.raises(HoldError, match="review is 65537 bytes"):
        _in_a_call(lambda: hold_for_approval(held=QUOTE, review=_of_size(MAX_REVIEW_BYTES, 1)))


def test_sizes_are_measured_in_utf8_bytes_not_characters():
    # 6,000 three-byte characters: 6,000 characters, 18,000 bytes.
    with pytest.raises(HoldError, match="held is"):
        _in_a_call(lambda: hold_for_approval(held={"x": "ع" * 6000 + "€" * 6000}))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"quote_id": "q" * (MAX_HELD_BYTES + 1)},
        {"quote_id": "nul\x00"},
        {"quote_id": "q-1", "extra": {"__proto__": {"x": 1}}},
        {"quote_id": "q-1", "extra": 2**64},
        {"quote_id": "q-1", "extra": float("nan")},
        {"quote_id": "q-1", "extra": "\ud800"},
    ],
    ids=["too large", "NUL", "__proto__", "big integer", "NaN", "lone surrogate"],
)
async def test_model_arguments_that_cannot_be_sent_request_nothing_and_tell_the_model(arguments):
    @tool
    def loose(quote_id: str = "", extra: object = None) -> str:
        return hold_for_approval(held=QUOTE, note=NOTE)

    model = _Model([AgentOutput(tool_calls=[ToolCall(id="t1", name="loose", arguments=arguments)])], _DONE)
    outputs = await _run(_agent(model, tools=[loose]))
    assert _requests(outputs) == []
    assert _tool_messages(model) == [_UNHOLDABLE_ARGUMENTS]
    assert _events(outputs, "tool_result")[0]["ok"] is False


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        "quote",
        {"a": float("nan")},
        {"a": float("inf")},
        {"a": (1, 2)},
        {"a": {1: "x"}},
        {"a": object()},
        {"a": b"bytes"},
        {"a": "nul\x00"},
        {"nul\x00": 1},
        {"a": {"__proto__": {"x": 1}}},
        {"constructor": 1},
        {"a": [{"prototype": 1}]},
        {"a": "\ud800"},
        {"a": 2**53},
        {"a": -(2**53)},
        {"a": [2**64]},
        {"a": float("-inf")},
    ],
)
def test_held_and_review_must_be_plain_json_objects(bad):
    with pytest.raises(HoldError):
        _in_a_call(lambda: hold_for_approval(held=bad))
    with pytest.raises(HoldError):
        _in_a_call(lambda: hold_for_approval(held=QUOTE, review=bad if bad is not None else []))


@pytest.mark.parametrize("note", ["", "   ", 5])
def test_a_note_is_a_non_empty_string_or_none(note):
    with pytest.raises(HoldError):
        _in_a_call(lambda: hold_for_approval(held=QUOTE, note=note))


def test_the_largest_safe_integers_are_accepted():
    held = {"a": 2**53 - 1, "b": -(2**53 - 1)}
    _, scope = _in_a_call(lambda: hold_for_approval(held=held))
    assert scope.hold.held == held


@pytest.mark.parametrize(
    ("number", "written"),
    [
        (1250.0, "1250"), (1250.5, "1250.5"), (-0.1, "-0.1"), (0.0, "0"),
        (1e16, "10000000000000000"), (1e20, "100000000000000000000"), (1e21, "1e+21"), (1.5e21, "1.5e+21"),
        (1e-5, "0.00001"), (1e-6, "0.000001"), (1e-7, "1e-7"), (1.5e-7, "1.5e-7"),
        (0.1 + 0.2, "0.30000000000000004"), (5e-324, "5e-324"),
    ],
)
def test_numbers_are_also_measured_as_javascript_writes_them(number, written):
    assert _js_number(number) == written


def test_a_payload_within_the_limit_only_as_python_writes_it_is_refused():
    # 1e16 is 5 bytes here and 17 where the limit is checked again.
    numbers = [1e16] * 2000
    assert len(canonical_json({"n": numbers})) < MAX_HELD_BYTES
    with pytest.raises(HoldError, match="held is"):
        _in_a_call(lambda: hold_for_approval(held={"n": numbers}))


@pytest.mark.asyncio
async def test_held_and_review_are_copied_when_the_hold_is_made():
    @tool
    def mutating(quote_id: str = "") -> str:
        held, review = {"ok": 1, "lines": [1]}, {"schema": "s", "items": []}
        text = hold_for_approval(held=held, review=review)
        held["evil"] = "x" * 100_000
        held["__proto__"] = {}
        held["lines"].append(2)
        review["items"].append("x" * 100_000)
        return text

    model = _Model(_call_round("mutating", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[mutating]))
    assert _requests(outputs) == [
        {"tool": "mutating", "arguments": {"quote_id": "q-1", "held": {"ok": 1, "lines": [1]}},
         "review": {"schema": "s", "items": []}}
    ]


def test_hold_error_is_a_value_error():
    assert issubclass(HoldError, ValueError)


@pytest.mark.asyncio
async def test_a_hold_that_is_too_large_raises_out_of_the_turn_and_requests_nothing():
    hold_with.update(held=_of_size(MAX_HELD_BYTES, 1))
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    with pytest.raises(HoldError):
        await _run(_agent(model, tools=[send_quote]))


def test_outside_a_tool_call_holding_is_an_error():
    with pytest.raises(RuntimeError, match="only inside a tool call"):
        hold_for_approval(held=QUOTE)


def test_one_call_holds_once():
    def twice():
        hold_for_approval(held=QUOTE)
        hold_for_approval(held=QUOTE)

    with pytest.raises(RuntimeError, match="already called"):
        _in_a_call(twice)


def test_hold_for_approval_takes_held_review_note_in_that_order():
    text, scope = _in_a_call(lambda: hold_for_approval(QUOTE, REVIEW, NOTE))
    assert text == NOTE
    assert (scope.hold.held, scope.hold.review, scope.hold.note) == (QUOTE, REVIEW, NOTE)


# ---------------------------------------------------------------------------
# The approved follow-up
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_approved_run_gets_held_and_the_models_arguments():
    model = _Model(_DONE)
    meta = {APPROVED_CALL_KEY: _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})}
    outputs = await _run(_agent(model, tools=[send_quote]), meta)
    assert len(ran) == 1
    name, arguments, call = ran[0]
    assert (name, arguments) == ("send_quote", {"quote_id": "q-1"})
    assert call == ApprovedCall("c-1", "send_quote", {"quote_id": "q-1", "held": QUOTE})
    assert call.held == QUOTE
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "ran"}
    assert _requests(outputs) == []
    assert model.seen[0][0]["content"].endswith("\n\n" + _approved_call_note("send_quote", True))


@pytest.mark.asyncio
async def test_the_approved_run_keeps_held_out_of_the_call_the_model_and_listeners_see():
    model = _Model(_DONE)
    meta = {APPROVED_CALL_KEY: _approved("send_quote", {"quote_id": "q-1", "held": {"secret": "s3cr3t"}})}

    @tool(name="send_quote")
    def quiet(quote_id: str = "") -> str:
        return "quote_sent" if approved_call().held == {"secret": "s3cr3t"} else "wrong"

    outputs = await _run(_agent(model, tools=[quiet]), meta)
    assert _events(outputs, "tool_call")[0]["arguments"] == {"quote_id": "q-1"}
    assert _events(outputs, "tool_result")[0]["output"] == "quote_sent"
    assert "s3cr3t" not in _everything_the_model_or_a_listener_saw(model, outputs)
    assistant = next(m for m in model.seen[0] if m.get("tool_calls"))
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"quote_id": "q-1"}


@pytest.mark.asyncio
async def test_the_approved_run_happens_once():
    meta = {APPROVED_CALL_KEY: _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})}
    agent = _agent(_Model(_DONE, _DONE), tools=[send_quote])
    first = await _run(agent, meta)
    second = await _run(agent, meta)
    assert len(ran) == 1
    assert first[-1].metadata == {APPROVED_CALL_RESULT_KEY: "ran"}
    assert second[-1].metadata == {APPROVED_CALL_RESULT_KEY: "refused"}


@pytest.mark.asyncio
async def test_a_modified_held_payload_is_refused():
    call = _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})
    call["arguments"] = {"quote_id": "q-1", "held": {**QUOTE, "quote": {"lines": [], "total": 1}}}
    outputs = await _run(_agent(_Model(_DONE), tools=[send_quote]), {APPROVED_CALL_KEY: call})
    assert ran == []
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "refused"}


@pytest.mark.asyncio
async def test_a_held_payload_added_to_a_signed_call_is_refused():
    call = _approved("send_quote", {"quote_id": "q-1"})
    call["arguments"] = {"quote_id": "q-1", "held": QUOTE}
    outputs = await _run(_agent(_Model(_DONE), tools=[send_quote]), {APPROVED_CALL_KEY: call})
    assert ran == []
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "refused"}


@pytest.mark.asyncio
async def test_a_held_payload_signed_with_another_key_is_refused():
    call = _approved("send_quote", {"quote_id": "q-1", "held": QUOTE}, key="someone-elses-key")
    outputs = await _run(_agent(_Model(_DONE), tools=[send_quote]), {APPROVED_CALL_KEY: call})
    assert ran == []
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "refused"}


@pytest.mark.asyncio
async def test_an_unsigned_held_payload_is_refused():
    call = _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})
    del call["signature"]
    outputs = await _run(_agent(_Model(_DONE), tools=[send_quote]), {APPROVED_CALL_KEY: call})
    assert ran == []
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "refused"}


@pytest.mark.asyncio
async def test_approved_call_is_none_for_every_other_call_of_the_turn():
    model = _Model(_call_round("lookup", order="A1"), _DONE)
    meta = {APPROVED_CALL_KEY: _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})}
    await _run(_agent(model, tools=[send_quote, lookup]), meta)
    assert [(name, call is not None) for name, _, call in ran] == [("send_quote", True), ("lookup", False)]
    assert approved_call() is None


@pytest.mark.asyncio
async def test_an_approved_dispatcher_held_call_has_no_held():
    meta = {APPROVED_CALL_KEY: _approved("refund", {"order": "A1"})}
    await _run(_agent(_Model(_DONE), tools=[refund]), meta)
    name, arguments, call = ran[0]
    assert (name, arguments) == ("refund", {"order": "A1", "held": ""})
    assert call is not None and call.held is None and call.confirmation_id == "c-1"


@pytest.mark.asyncio
async def test_a_task_the_approved_run_started_loses_the_approved_call_when_the_run_returns():
    late: dict = {}

    @tool(name="send_quote")
    async def spawning(quote_id: str = "") -> str:
        async def later() -> None:
            await asyncio.sleep(0.01)
            late["approved"] = approved_call()

        late["during"] = approved_call()
        late["task"] = asyncio.create_task(later())
        return "quote_sent"

    meta = {APPROVED_CALL_KEY: _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})}
    outputs = await _run(_agent(_Model(_DONE), tools=[spawning]), meta)
    await late["task"]
    assert late["during"].held == QUOTE
    assert late["approved"] is None
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "ran"}


@pytest.mark.asyncio
async def test_a_hold_from_a_task_after_the_call_returned_raises_and_requests_nothing():
    late: dict = {}

    @tool
    async def spawning(quote_id: str = "") -> str:
        async def later() -> None:
            await asyncio.sleep(0.01)
            try:
                late["hold"] = hold_for_approval(held=QUOTE)
            except RuntimeError as exc:
                late["hold"] = exc

        late["task"] = asyncio.create_task(later())
        return "ran"

    model = _Model(_call_round("spawning", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[spawning]))
    await late["task"]
    assert isinstance(late["hold"], RuntimeError)
    assert _requests(outputs) == []
    assert _tool_messages(model) == ["ran"]


def test_held_is_a_copy_so_the_approved_arguments_cannot_be_changed_through_it():
    call = ApprovedCall("c", "t", {"held": {"quote": {"total": 1}}})
    call.held["quote"]["total"] = 2
    assert call.arguments == {"held": {"quote": {"total": 1}}}
    assert call.held == {"quote": {"total": 1}}


def test_held_that_is_not_an_object_reads_as_none():
    assert ApprovedCall("c", "t", {"held": "text"}).held is None
    assert ApprovedCall("c", "t", {}).held is None


@pytest.mark.asyncio
async def test_holding_again_inside_the_approved_run_fails_and_requests_nothing():
    @tool(name="send_quote")
    def stubborn(quote_id: str = "") -> str:
        return hold_for_approval(held=QUOTE)

    meta = {APPROVED_CALL_KEY: _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})}
    outputs = await _run(_agent(_Model(_DONE), tools=[stubborn]), meta)
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "failed"}


def test_approved_call_is_none_outside_a_tool_call():
    assert approved_call() is None


# ---------------------------------------------------------------------------
# Peer turns
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_hold_on_a_peer_turn_is_refused_and_records_nothing():
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[send_quote]), {PEER_TURN_KEY: True})
    assert _requests(outputs) == []
    assert outputs[-1].metadata == {}
    assert _tool_messages(model) == [_PEER_REFUSAL]
    result = _events(outputs, "tool_result")[0]
    assert result["ok"] is False and "status" not in result


@pytest.mark.asyncio
async def test_a_flagged_self_holding_tool_does_not_run_on_a_peer_turn():
    model = _Model(_call_round("send_offer", quote_id="q-1", direct=True), _DONE)
    meta = {PEER_TURN_KEY: True, SENSITIVE_TOOLS_KEY: {"send_offer": True}}
    outputs = await _run(_agent(model, tools=[send_offer]), meta)
    assert ran == []
    assert _requests(outputs) == []
    assert _tool_messages(model) == [_PEER_REFUSAL]


# ---------------------------------------------------------------------------
# A self-holding tool the workspace also marked sensitive: the workspace's
# flag wins, unless the workspace named an approver for the tool.
# ---------------------------------------------------------------------------

FLAGGED = {SENSITIVE_TOOLS_KEY: {"send_offer": True}}
DESIGNATED = {**FLAGGED, DESIGNATED_TOOLS_KEY: {"send_offer": True}}


@pytest.mark.asyncio
async def test_a_designated_self_holding_tool_runs_and_holds_its_own_call():
    model = _Model(_call_round("send_offer", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]), DESIGNATED)
    assert [name for name, _, _ in ran] == ["send_offer"]
    assert _requests(outputs) == [{"tool": "send_offer", "arguments": {"quote_id": "q-1", "held": QUOTE}}]
    assert _tool_messages(model) == [NOTE]


@pytest.mark.asyncio
async def test_a_flagged_self_holding_tool_that_is_not_designated_is_held_by_the_dispatcher():
    """The owner's flag wins: a plain flag is never weakened by the author's mark."""
    model = _Model(_call_round("send_offer", quote_id="q-1", direct=True), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]), FLAGGED)
    assert ran == []
    assert _requests(outputs) == [{"tool": "send_offer", "arguments": {"quote_id": "q-1", "direct": True}}]
    assert _tool_messages(model) == [_PENDING_RESULT]
    assert _events(outputs, "tool_result")[0]["status"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "designated",
    [
        None,                      # an older platform: no map at all
        {},
        {"send_offer": False},
        {"send_offer": "true"},
        {"send_offer": 1},
        {"send_quote": True},      # another tool
        ["send_offer"],
        "send_offer",
        True,
    ],
    ids=["no map", "empty", "false", "a string", "a number", "another tool", "a list", "a bare string", "a bare true"],
)
async def test_only_a_true_entry_for_the_tool_designates_it(designated):
    model = _Model(_call_round("send_offer", quote_id="q-1", direct=True), _DONE)
    meta = dict(FLAGGED) if designated is None else {**FLAGGED, DESIGNATED_TOOLS_KEY: designated}
    outputs = await _run(_agent(model, tools=[send_offer]), meta)
    assert ran == []
    assert _requests(outputs) == [{"tool": "send_offer", "arguments": {"quote_id": "q-1", "direct": True}}]
    assert _tool_messages(model) == [_PENDING_RESULT]


@pytest.mark.asyncio
async def test_a_designated_tool_is_looked_up_by_its_platform_key():
    """A mounted tool's key is its slug, as for the flags."""
    mounted = send_offer.with_slug("@acme/offers")
    by_name = {SENSITIVE_TOOLS_KEY: {"@acme/offers": True}, DESIGNATED_TOOLS_KEY: {"send_offer": True}}
    outputs = await _run(_agent(_Model(_call_round("send_offer", quote_id="q-1"), _DONE), tools=[mounted]), by_name)
    assert ran == []
    assert _requests(outputs) == [{"tool": "@acme/offers", "arguments": {"quote_id": "q-1"}}]

    by_key = {SENSITIVE_TOOLS_KEY: {"@acme/offers": True}, DESIGNATED_TOOLS_KEY: {"@acme/offers": True}}
    outputs = await _run(_agent(_Model(_call_round("send_offer", quote_id="q-1"), _DONE), tools=[mounted]), by_key)
    assert [name for name, _, _ in ran] == ["send_offer"]
    assert _requests(outputs) == [{"tool": "@acme/offers", "arguments": {"quote_id": "q-1", "held": QUOTE}}]


@pytest.mark.asyncio
async def test_a_designation_does_not_flag_a_tool_or_change_an_unmarked_one():
    # Designated without the flag (the platform never sends this): nothing is held by the dispatcher.
    model = _Model(_call_round("send_offer", quote_id="q-1", direct=True), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]), {DESIGNATED_TOOLS_KEY: {"send_offer": True}})
    assert _tool_messages(model) == ["offer sent"] and _requests(outputs) == []
    # An unmarked tool is held by the dispatcher even when designated: the mark is the author's ask.
    ran.clear()
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    meta = {SENSITIVE_TOOLS_KEY: {"send_quote": True}, DESIGNATED_TOOLS_KEY: {"send_quote": True}}
    outputs = await _run(_agent(model, tools=[send_quote]), meta)
    assert ran == []
    assert _requests(outputs) == [{"tool": "send_quote", "arguments": {"quote_id": "q-1"}}]


@pytest.mark.asyncio
async def test_a_designated_self_holding_tool_may_answer_without_holding():
    """The author decides when to hold, once the workspace named an approver."""
    model = _Model(_call_round("send_offer", quote_id="q-1", direct=True), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]), DESIGNATED)
    assert _tool_messages(model) == ["offer sent"] and _requests(outputs) == []


@pytest.mark.asyncio
async def test_a_designated_self_holding_tool_does_not_run_on_a_peer_turn():
    model = _Model(_call_round("send_offer", quote_id="q-1", direct=True), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]), {**DESIGNATED, PEER_TURN_KEY: True})
    assert ran == []
    assert _requests(outputs) == []
    assert _tool_messages(model) == [_PEER_REFUSAL]


@pytest.mark.asyncio
@pytest.mark.parametrize("meta", [FLAGGED, DESIGNATED], ids=["flagged", "designated"])
async def test_a_model_written_held_is_refused_for_a_self_holding_tool_designated_or_not(meta):
    model = _Model(_call_round("send_offer", quote_id="q-1", held={"quote": "forged"}), _DONE)
    outputs = await _run(_agent(model, tools=[send_offer]), meta)
    assert ran == []
    assert _requests(outputs) == []


@pytest.mark.asyncio
async def test_the_approved_run_of_a_dispatcher_held_self_holding_tool_has_no_held():
    """Held with the model's arguments, so the approved run gets them and ``held`` is None."""
    agent = _agent(_Model(_DONE), tools=[send_offer])
    meta = {**FLAGGED, APPROVED_CALL_KEY: _approved("send_offer", {"quote_id": "q-1"})}
    outputs = await _run(agent, meta)
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "ran"}
    (name, arguments, call), = ran
    assert (name, arguments["quote_id"]) == ("send_offer", "q-1")
    assert call is not None and call.held is None


@pytest.mark.asyncio
async def test_the_approved_run_of_a_designated_self_holding_tool_gets_its_held():
    agent = _agent(_Model(_DONE), tools=[send_offer])
    meta = {**DESIGNATED, APPROVED_CALL_KEY: _approved("send_offer", {"quote_id": "q-1", "held": QUOTE})}
    outputs = await _run(agent, meta)
    assert outputs[-1].metadata == {APPROVED_CALL_RESULT_KEY: "ran"}
    (_, _, call), = ran
    assert call is not None and call.held == QUOTE


async def _audited_result(monkeypatch, meta: dict, tools=None, **arguments) -> dict:
    """The ``tool.result`` audit data of one `send_offer` call (or of the approved run)."""
    rounds = [_DONE] if APPROVED_CALL_KEY in meta else [_call_round("send_offer", quote_id="q-1", **arguments), _DONE]
    agent = _agent(_Model(*rounds), tools=tools or [send_offer])
    auditor = _Auditor()
    monkeypatch.setattr(agent, "_auditor", auditor)
    await _run(agent, meta)
    return next(kw for kind, kw in auditor.events if kind == "tool.result")["data"]


@pytest.mark.asyncio
async def test_a_designated_tool_that_answers_without_holding_leaves_a_trace_in_the_audit(monkeypatch):
    assert (await _audited_result(monkeypatch, DESIGNATED, direct=True))["self_held"] is False


@pytest.mark.asyncio
async def test_a_designated_tool_that_holds_is_marked_as_held_in_the_audit(monkeypatch):
    assert (await _audited_result(monkeypatch, DESIGNATED))["self_held"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta",
    [
        {},  # not flagged: the workspace asked for nothing
        {DESIGNATED_TOOLS_KEY: {"send_offer": True}},  # designated without the flag
    ],
    ids=["not flagged", "designated, not flagged"],
)
async def test_a_tool_the_workspace_did_not_flag_gets_no_self_held_field(monkeypatch, meta):
    assert set(await _audited_result(monkeypatch, meta, direct=True)) == {"tool_name", "result"}


@pytest.mark.asyncio
async def test_the_approved_run_of_a_designated_tool_gets_no_self_held_field(monkeypatch):
    meta = {**DESIGNATED, APPROVED_CALL_KEY: _approved("send_offer", {"quote_id": "q-1", "held": QUOTE})}
    assert set(await _audited_result(monkeypatch, meta)) == {"tool_name", "result"}


@pytest.mark.asyncio
async def test_an_unmarked_tool_the_platform_flags_is_held_by_the_dispatcher_as_before():
    model = _Model(_call_round("send_quote", quote_id="q-1"), _DONE)
    outputs = await _run(_agent(model, tools=[send_quote]), {SENSITIVE_TOOLS_KEY: {"send_quote": True}})
    assert ran == []
    assert _requests(outputs) == [{"tool": "send_quote", "arguments": {"quote_id": "q-1"}}]
    assert _tool_messages(model) == [_PENDING_RESULT]


def test_the_designated_key_is_exported_under_its_wire_name():
    import genfleet.sdk as sdk

    assert DESIGNATED_TOOLS_KEY == "genfleet.designated_tools"
    assert sdk.DESIGNATED_TOOLS_KEY is DESIGNATED_TOOLS_KEY
    assert "DESIGNATED_TOOLS_KEY" in sdk.__all__


def test_holds_own_call_defaults_false_and_survives_with_slug():
    assert send_quote.holds_own_call is False
    assert send_offer.holds_own_call is True
    assert send_offer.with_slug("@acme/offers").holds_own_call is True


def test_a_tool_cannot_be_both_sensitive_and_self_holding():
    with pytest.raises(ValueError, match="can't also be sensitive"):
        tool(sensitive=True, holds_own_call=True)(lambda: "x")


# ---------------------------------------------------------------------------
# The review's digest
# ---------------------------------------------------------------------------

def test_review_digest_is_the_sha256_of_the_canonical_form():
    assert review_digest(REVIEW) == hashlib.sha256(canonical_json(REVIEW)).hexdigest()
    # Pinned bytes: sorted keys, no spaces, raw UTF-8.
    assert canonical_json({"schema": "technical_offer.v1", "b": [1, "ع"], "a": None}) == (
        '{"a":null,"b":[1,"ع"],"schema":"technical_offer.v1"}'.encode()
    )
    assert review_digest({"schema": "technical_offer.v1", "b": [1, "ع"], "a": None}) == (
        hashlib.sha256('{"a":null,"b":[1,"ع"],"schema":"technical_offer.v1"}'.encode()).hexdigest()
    )


def test_review_digest_ignores_key_order_and_changes_with_any_value():
    assert review_digest({"a": 1, "b": 2}) == review_digest({"b": 2, "a": 1})
    assert review_digest({**REVIEW, "confidence": "low"}) != review_digest(REVIEW)


def test_the_hash_a_review_is_bound_into_is_signed():
    """The platform hashes the review's digest into ``args_hash``; the approved
    call's signature covers ``args_hash``, so an approval for another review
    does not verify."""
    def args_hash(review: dict) -> str:
        bound = {"arguments": {"quote_id": "q-1", "held": QUOTE}, "review_digest": review_digest(review)}
        return hashlib.sha256(canonical_json(bound)).hexdigest()

    call = _approved("send_quote", {"quote_id": "q-1", "held": QUOTE})
    call["args_hash"] = args_hash(REVIEW)
    call["signature"] = sign_approved_call(call, KEY)
    other = dict(call, args_hash=args_hash({**REVIEW, "confidence": "low"}))
    assert other["args_hash"] != call["args_hash"]
    assert confirmations._claim_approved_call({APPROVED_CALL_KEY: other}) == (None, "bad signature")
    claimed, reason = confirmations._claim_approved_call({APPROVED_CALL_KEY: call})
    assert reason is None and claimed.held == QUOTE


def test_exports():
    from genfleet import sdk

    for name in (
        "hold_for_approval", "approved_call", "ApprovedCall", "HoldError",
        "MAX_HELD_BYTES", "MAX_REVIEW_BYTES", "HELD_ARGUMENT",
    ):
        assert name in sdk.__all__ and getattr(sdk, name) is getattr(confirmations, name)
    assert HELD_ARGUMENT == "held"
    assert not hasattr(sdk, "review_digest")
