"""Sensitive tools and their confirmations.

A **sensitive** tool does not run when the model calls it. The ``Agent``
answers the model that the action needs approval from an approver in the
workspace, and reports the request to the platform on the turn's final chunk,
under :data:`CONFIRMATION_REQUESTS_KEY`. The platform records it, an approver
approves it in the dashboard (with step-up), and the platform then
starts a follow-up turn carrying the **approved call**
(:data:`APPROVED_CALL_KEY`). The ``Agent`` runs that one call first, exactly
once, before the model takes over again, and says how it went on the turn's
final chunk, under :data:`APPROVED_CALL_RESULT_KEY`: ``"ran"``, ``"failed"``
(the tool raised, or an MCP call failed) or ``"refused"`` (no key, malformed,
a bad signature, expired, already run, an unknown tool, or not offered to
this caller). It is the agent's own report, so the platform treats it as
advisory: the ``tool.call`` / ``tool.result`` audit events back it up, and a
turn that ends without it leaves the outcome unconfirmed, not "did not run".

Which tools are sensitive:

- the author's marking, ``@tool(sensitive=True)``;
- the platform's per-tool flags on a hosted turn (:data:`SENSITIVE_TOOLS_KEY`,
  ``{key: bool}``), keyed like audiences: a manifest tool's slug key, any
  other tool's name. **They are add-only:** a flag can mark a tool sensitive,
  but ``false`` never unmarks one its author marked. The map is unsigned, so
  a forged one must not be able to switch an approval off. (Letting an owner
  waive an author's marking would need a signed map: a possible follow-up.)
- ``remember`` (the engine's memory tool) is never sensitive.

**The approved call is signed.** At spawn the engine gives each sandbox its
own key in :data:`APPROVAL_KEY_ENV`. It signs every approved call with it:
HMAC-SHA256 over :func:`canonical_json` of the call's fields, ``expires_at``
included. The ``Agent`` runs an approved call only when the signature
verifies, it has not expired, and its ``confirmation_id`` has not already run
in this process. The key sits in the agent's own environment, so the
signature stops **other agents and direct callers** from forging an
approval. It does not stop the agent's own code, which could run any tool
anyway. For code that does not use ``Agent``, all of this is advisory, as a
caller's role is.

**Peer turns fail closed.** On a turn another agent started
(:data:`PEER_TURN_KEY`), a sensitive tool is refused outright: nobody can
approve a peer's call.

**A tool can hold its own call.** A tool that is not sensitive runs when the
model calls it, and may then decide to wait for approval itself, with
arguments its own code builds: :func:`hold_for_approval`. The request the
``Agent`` reports is ``{"tool", "arguments": {**model_arguments, "held":
held}, "review"}`` (``review`` only when given). The model is told ``note``
and never sees ``held`` or ``review``. On the approved follow-up the ``Agent``
calls the same tool with the model's arguments (``held`` taken out), and
:func:`approved_call` returns the verified call while it runs, ``.held``
included. That is the only place a tool may trust ``held`` from:

- ``held`` is a **reserved argument name**. A request never leaves with a
  ``held`` the model wrote, on either path (a sensitive tool's call that
  carries one is refused, and so is a hold), so a ``held`` in an approved
  call was built by code.
- ``held`` travels inside the signed ``arguments``, so changing it breaks the
  signature.
- ``review`` is what the approver reads. It does not come back with the
  approved call. The platform binds it to the approval through the signed
  ``args_hash``, which covers a digest of the ``review`` it recorded.
- ``held`` and ``review`` are copied when the hold is made, so the checks
  cover exactly what is sent.

Sizes, as :func:`canonical_json`: ``held`` at most :data:`MAX_HELD_BYTES`,
the call's whole ``arguments`` (the model's plus ``held``) at most the same,
and ``review`` at most :data:`MAX_REVIEW_BYTES`.

A tool marked ``@tool(holds_own_call=True)`` asks to decide its own holds.
The workspace's flag still wins: a flagged tool is held by the dispatcher
before it runs, marked or not, unless the workspace also named an approver
for it. The platform lists those tools per turn
(:data:`DESIGNATED_TOOLS_KEY`, ``{key: true}``, keyed like the flags), and
only for a key in it does a marked, flagged tool run and hold its own call.
So the author's mark never weakens a plain flag. Like the flags the map is
unsigned; a forged one would lift a hold, so the platform removes any a
caller sent, and a turn without the map designates nothing. On a peer turn a
flagged tool is refused whatever the mark, and :func:`hold_for_approval` on a
peer turn gives the peer refusal and requests nothing.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

#: ``AgentInput.metadata``: the platform's per-tool sensitive flags, ``{key: bool}``.
SENSITIVE_TOOLS_KEY = "genfleet.sensitive_tools"
#: ``AgentInput.metadata``: the flagged tools the workspace named an approver
#: for, ``{key: true}``. Only these may hold their own call (``holds_own_call``).
DESIGNATED_TOOLS_KEY = "genfleet.designated_tools"
#: ``AgentInput.metadata``: one approved call to run first, signed by the engine.
APPROVED_CALL_KEY = "genfleet.approved_call"
#: ``AgentInput.metadata``: the turn was started by another agent (a peer call).
PEER_TURN_KEY = "genfleet.peer_turn"
#: The final ``AgentOutput.metadata``: this turn's requests for approval.
CONFIRMATION_REQUESTS_KEY = "genfleet.confirmation_requests"
#: The final ``AgentOutput.metadata``: what became of the turn's approved call.
APPROVED_CALL_RESULT_KEY = "genfleet.approved_call_result"
#: The values under :data:`APPROVED_CALL_RESULT_KEY`.
ApprovedCallResult = Literal["ran", "failed", "refused"]
#: Set by the engine in each sandbox: the per-spawn key approved calls are signed with.
APPROVAL_KEY_ENV = "GENFLEET_APPROVAL_KEY"

# Model-facing texts. They name "the person you are talking to", never "the
# user" (a small model reads that as a third party to pass a message on to),
# and none of them lets the model claim an action happened when it did not.
#: What the model is told instead of a result.
_PENDING_RESULT = (
    "Not run yet: this action needs approval from an approver in the workspace. "
    "An approval request was sent; the action runs once it is approved. "
    "Let the person you are talking to know it is waiting for approval."
)
_PEER_REFUSAL = "Error: this tool needs an approver's approval and can't be used on a call from another agent."
#: Added to the system prompt: the approval that came with the turn could not be verified.
_APPROVAL_UNVERIFIED_NOTE = (
    "An approval arrived with this message but could not be verified, so the action did not run. "
    "Let the person you are talking to know it did not run."
)
#: Added to the system prompt: the approved tool is not offered to this caller now.
_APPROVAL_UNAVAILABLE_NOTE = (
    "An approved action can't run for this caller now, so it did not run. "
    "Let the person you are talking to know it did not run."
)


def _approved_call_note(tool: str, ok: bool) -> str:
    """Added to the system prompt once the approved call was dispatched."""
    if ok:
        return (
            f"An approver in the workspace approved `{tool}`, and it has run (its result follows). "
            "Tell the person you are talking to what the result says."
        )
    return (
        f"An approver in the workspace approved `{tool}`, but it failed (the error follows), "
        "so it is not confirmed as done. Let the person you are talking to know it failed and was "
        "not confirmed as done, and that someone should check before they ask for it again."
    )

#: The argument a held call's code-built payload travels under. Reserved: a
#: call the model wrote with this argument is never sent for approval.
HELD_ARGUMENT = "held"
#: The most ``held`` may be, and the call's whole ``arguments`` with it, as canonical JSON.
MAX_HELD_BYTES = 16 * 1024
#: The most ``review`` may be, as canonical JSON.
MAX_REVIEW_BYTES = 64 * 1024

#: What the model is told when its call carries the reserved argument.
_RESERVED_ARGUMENT = (
    f"Error: `{HELD_ARGUMENT}` is a reserved argument name and can't be passed to this tool. "
    "Nothing ran and nothing was sent for approval."
)
#: What the model is told when its own arguments leave no room for the held call.
_UNHOLDABLE_ARGUMENTS = (
    "Error: this call's arguments can't be sent for approval (too large, or not plain JSON). "
    "Nothing was sent for approval."
)

#: The largest integer that survives JSON on the way (2**53 - 1).
_MAX_SAFE_INTEGER = 2**53 - 1

#: Keys the platform refuses at any depth of a request.
_FORBIDDEN_KEYS = frozenset({"__proto__", "constructor", "prototype"})

#: The fields an approved call is signed over, in this exact set.
_SIGNED_FIELDS = ("confirmation_id", "tool", "arguments", "args_hash", "expires_at")

#: Never sensitive, whatever the flags say.
_NEVER_SENSITIVE = frozenset({"remember"})

#: ``confirmation_id`` s already claimed in this process (one spawn): an
#: approved call is run at most once, however often it is delivered.
_RUN: set[str] = set()

_SIGNATURE = re.compile(r"[0-9a-f]{64}")


def canonical_json(value: Any) -> bytes:
    """The one byte form both sides sign: sorted keys, compact separators, UTF-8.

    ``NaN`` and infinities are refused (``ValueError``), and so are lone
    surrogates (``UnicodeEncodeError``): neither has one agreed byte form.
    """
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sign_approved_call(call: dict[str, Any], key: str | bytes) -> str:
    """The hex HMAC-SHA256 of ``call``'s signed fields (the engine signs with this)."""
    payload = canonical_json({field: call.get(field) for field in _SIGNED_FIELDS})
    secret = key.encode("utf-8") if isinstance(key, str) else key
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def _review_digest(review: Any) -> str:
    """The hex sha256 of ``review``'s :func:`canonical_json`.

    Informational: the construction the platform uses to bind an approval to
    the ``review`` it recorded (its hash, ``args_hash``, covers that digest
    and is part of what an approved call's signature covers). The platform
    hashes its own copy and compares nothing with this value.
    """
    return hashlib.sha256(canonical_json(review)).hexdigest()


@dataclass(frozen=True)
class ApprovedCall:
    confirmation_id: str
    #: The tool's key: a manifest tool's slug key, any other tool's name.
    tool: str
    #: The approved arguments exactly as signed, ``held`` included when the
    #: tool held its own call. The tool itself is called without ``held``.
    arguments: dict[str, Any]

    @property
    def held(self) -> dict[str, Any] | None:
        """What the tool's code passed to :func:`hold_for_approval`, or None
        for a call the dispatcher held (a sensitive tool). A copy each time:
        changing it does not change the approved ``arguments``."""
        held = self.arguments.get(HELD_ARGUMENT)
        return copy.deepcopy(held) if isinstance(held, dict) else None


class HoldError(ValueError):
    """``held`` or ``review`` can't be sent for approval: not a plain JSON object, or too large."""


@dataclass(frozen=True)
class _Hold:
    held: dict[str, Any]
    review: dict[str, Any] | None
    note: str | None


@dataclass
class _CallScope:
    """One tool call as `Agent` dispatches it; what the two functions below read and write."""

    #: The arguments the model wrote (on the approved run, without ``held``).
    arguments: dict[str, Any] = field(default_factory=dict)
    peer_turn: bool = False
    #: The workspace flagged this tool and named an approver for it, and its
    #: author marked it ``holds_own_call``: it runs because its code holds.
    designated: bool = False
    #: Set only while the approved call itself runs.
    approved: ApprovedCall | None = None
    hold: _Hold | None = None
    #: The call asked to hold but nothing may be requested; what the model is told.
    refusal: str | None = None
    #: The dispatch is over. A task the tool left running still holds this
    #: scope, so it is closed, not only taken out of the context.
    closed: bool = False

    def close(self) -> None:
        self.approved = None
        self.closed = True


_call_scope: ContextVar[_CallScope | None] = ContextVar("genfleet_sdk_call_scope", default=None)


def approved_call() -> ApprovedCall | None:
    """The approved call this tool call is the run of, or None.

    Not None only inside the one tool call ``Agent`` runs first on an approved
    follow-up turn, after it verified the platform's signature, and only
    until that call returns: a task the tool started gets None once the tool
    has returned. Every other call, in that turn or any other, gets None.
    ``.held`` is what the tool passed to :func:`hold_for_approval` when it
    asked.
    """
    scope = _call_scope.get()
    return scope.approved if scope is not None else None


def hold_for_approval(
    held: dict[str, Any],
    review: dict[str, Any] | None = None,
    note: str | None = None,
) -> str:
    """Hold the running tool call for approval, and return what the model is told.

    Call it from a tool and return its result. The call is then reported to
    the platform as a request for approval with ``held`` added to the model's
    arguments, and ``review`` next to it for the approver to read. The model
    gets ``note`` (a generic "waiting for approval" text when None) and never
    ``held`` or ``review``. Once approved, the tool is called again with the
    model's arguments, and :func:`approved_call` gives it ``held`` back.

    ``held`` and ``review`` are JSON objects (dicts of plain JSON values), and
    both are **copied here**: a change made to either afterwards is not sent.
    `HoldError` when one is not plain JSON, when ``held`` is larger than
    :data:`MAX_HELD_BYTES` or ``review`` than :data:`MAX_REVIEW_BYTES`, or
    when ``held`` and the model's arguments together are larger than
    :data:`MAX_HELD_BYTES` (the limit is on the call's whole arguments, so
    leave room for the model's). One call holds once.

    Nothing is requested, and the returned text says so to the model, when
    the turn came from another agent, when the model's call has an argument
    named ``held``, or when the model's own arguments can't be sent (not plain
    JSON, or larger than the limit on their own).

    Raises `RuntimeError` outside a tool call run by ``Agent`` (a task still
    running after the tool returned is outside it), and inside the approved
    run itself (it is already approved).
    """
    scope = _call_scope.get()
    if scope is None or scope.closed:
        raise RuntimeError("hold_for_approval works only inside a tool call that Agent runs")
    if scope.approved is not None:
        raise RuntimeError("hold_for_approval can't be used in the approved run of a call")
    if scope.hold is not None or scope.refusal is not None:
        raise RuntimeError("hold_for_approval was already called for this tool call")
    held = _bounded_object("held", held, MAX_HELD_BYTES)
    if review is not None:
        review = _bounded_object("review", review, MAX_REVIEW_BYTES)
    if note is not None and not (isinstance(note, str) and note.strip()):
        raise HoldError("note must be a non-empty string, or None")
    if scope.peer_turn:
        scope.refusal = _PEER_REFUSAL
    elif HELD_ARGUMENT in scope.arguments:
        scope.refusal = _RESERVED_ARGUMENT
    elif not _sendable(scope.arguments):
        scope.refusal = _UNHOLDABLE_ARGUMENTS
    else:
        size = _wire_size({**scope.arguments, HELD_ARGUMENT: held})
        if size > MAX_HELD_BYTES:
            raise HoldError(
                f"held and the call's own arguments are {size} bytes together as canonical JSON; "
                f"the limit on a call's arguments is {MAX_HELD_BYTES}"
            )
        scope.hold = _Hold(held=held, review=review, note=note)
        return note or _PENDING_RESULT
    return scope.refusal


def _sendable(arguments: dict[str, Any]) -> bool:
    """Whether the model's own arguments can go into a request at all."""
    try:
        return _is_plain_json(arguments) and _wire_size(arguments) <= MAX_HELD_BYTES
    except (TypeError, ValueError, RecursionError):  # a lone surrogate
        return False


def _bounded_object(name: str, value: Any, limit: int) -> dict[str, Any]:
    """A copy of ``value`` as the platform will receive it, or `HoldError`."""
    if not isinstance(value, dict):
        raise HoldError(f"{name} must be a JSON object (a dict)")
    if not _is_plain_json(value):
        raise HoldError(
            f"{name} must be plain JSON: dicts with string keys, lists, strings, finite numbers, "
            f"integers within ±{_MAX_SAFE_INTEGER}, booleans and None, with no NUL character and "
            "no key named " + ", ".join(sorted(_FORBIDDEN_KEYS))
        )
    try:
        size = _wire_size(value)
        snapshot = json.loads(canonical_json(value))
    except (TypeError, ValueError, RecursionError) as exc:  # a lone surrogate
        raise HoldError(f"{name} has no canonical JSON form") from exc
    if size > limit:
        raise HoldError(f"{name} is {size} bytes as canonical JSON; the limit is {limit}")
    return snapshot


def _wire_size(value: Any) -> int:
    """``value``'s size in bytes, by the larger of the two measures it is held to.

    The limits are checked twice on the way: on :func:`canonical_json`, and on
    the same form with numbers written the way JavaScript writes them
    (``1250.0`` as ``1250``, ``1e-05`` as ``0.00001``, ``1e+16`` as
    ``10000000000000000``). Whichever is longer counts here, so a payload
    this accepts is not refused further on for its size.
    """
    return max(len(canonical_json(value)), len(_js_json(value).encode("utf-8")))


def _js_json(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{_js_json(value[k])}" for k in sorted(value)) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_js_json(v) for v in value) + "]"
    if isinstance(value, float):
        return _js_number(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _js_number(number: float) -> str:
    """A finite float as JavaScript's ``String(number)`` writes it."""
    if number == 0:
        return "0"
    sign, digits, exponent = Decimal(repr(number)).as_tuple()
    text = "".join(map(str, digits)).rstrip("0") or "0"
    exponent += len(digits) - len(text)
    point = len(text) + exponent  # where the decimal point falls, counted from the first digit
    if 0 < point <= 21:
        body = text.ljust(point, "0") if point >= len(text) else f"{text[:point]}.{text[point:]}"
    elif -6 < point <= 0:
        body = "0." + "0" * -point + text
    else:
        mantissa = text[0] + ("." + text[1:] if len(text) > 1 else "")
        body = f"{mantissa}e{'+' if point > 0 else '-'}{abs(point - 1)}"
    return ("-" if sign else "") + body


def _is_plain_json(value: Any, depth: int = 0) -> bool:
    """Whether ``value`` survives the trip unchanged: what is sent is what comes back.

    An integer beyond ±(2**53 - 1) does not (it is rounded on the way), nor
    does a NaN or an infinity, a NUL character, or a key the platform refuses.
    """
    if depth > 64:
        return False
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, int):
        return abs(value) <= _MAX_SAFE_INTEGER
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, str):
        return "\x00" not in value
    if isinstance(value, list):
        return all(_is_plain_json(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and "\x00" not in k and k not in _FORBIDDEN_KEYS and _is_plain_json(v, depth + 1)
            for k, v in value.items()
        )
    return False


def _claim_approved_call(
    metadata: dict[str, Any] | None,
    *,
    now: datetime | None = None,
    key: str | None = None,
) -> tuple[ApprovedCall | None, str | None]:
    """The turn's approved call, verified **and claimed**: ``(call, None)``.

    Verifying and claiming are one step: a call returned here is recorded as
    run before the caller dispatches it, so it never runs twice in this
    process. ``(None, reason)`` when one is present but must not run (no key
    in this environment, malformed, a bad signature, expired, already run).
    ``(None, None)`` when the turn carries none.
    """
    raw = (metadata or {}).get(APPROVED_CALL_KEY)
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        return None, "malformed"
    secret = key if key is not None else os.environ.get(APPROVAL_KEY_ENV)
    if not secret:
        return None, "no approval key in this environment"
    signature = raw.get("signature")
    if not isinstance(signature, str) or not _SIGNATURE.fullmatch(signature):
        return None, "malformed"
    try:
        expected = sign_approved_call(raw, secret)
    except (TypeError, ValueError):  # unserialisable, NaN, a lone surrogate
        return None, "malformed"
    if not hmac.compare_digest(signature, expected):
        return None, "bad signature"
    confirmation_id, tool, arguments = raw.get("confirmation_id"), raw.get("tool"), raw.get("arguments")
    if not (isinstance(confirmation_id, str) and confirmation_id and isinstance(tool, str) and tool):
        return None, "malformed"
    if not isinstance(arguments, dict):
        return None, "malformed"
    expires = _parse_time(raw.get("expires_at"))
    if expires is None:
        return None, "malformed"
    if (now or datetime.now(UTC)) >= expires:
        return None, "expired"
    if confirmation_id in _RUN:
        return None, "already run"
    _RUN.add(confirmation_id)
    return ApprovedCall(confirmation_id, tool, arguments), None


def _is_sensitive(key: str, author: bool, flags: dict[str, bool]) -> bool:
    """Add-only: the author's marking, or the platform's ``true``; never ``remember``."""
    if key in _NEVER_SENSITIVE:
        return False
    return author or flags.get(key) is True


def _sensitive_flags_of(metadata: dict[str, Any] | None) -> dict[str, bool]:
    """The platform's sensitive flags by key. Anything not a ``{str: bool}`` entry is ignored."""
    raw = (metadata or {}).get(SENSITIVE_TOOLS_KEY)
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and k and isinstance(v, bool)}


def _designated_tools_of(metadata: dict[str, Any] | None) -> frozenset[str]:
    """The keys the platform designated: the workspace named an approver for them.

    Only a ``{str: True}`` entry counts. Anything else, or no map at all (an
    older platform), designates nothing, so a flagged tool is held.
    """
    raw = (metadata or {}).get(DESIGNATED_TOOLS_KEY)
    if not isinstance(raw, dict):
        return frozenset()
    return frozenset(k for k, v in raw.items() if isinstance(k, str) and k and v is True)


def _is_peer_turn(metadata: dict[str, Any] | None) -> bool:
    return (metadata or {}).get(PEER_TURN_KEY) is True


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else None
