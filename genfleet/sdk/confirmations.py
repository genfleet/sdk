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
  ``args_hash``, which covers :func:`review_digest` of it.

Sizes, as :func:`canonical_json`: ``held`` at most :data:`MAX_HELD_BYTES`,
the call's whole ``arguments`` (the model's plus ``held``) at most the same,
and ``review`` at most :data:`MAX_REVIEW_BYTES`.

A tool marked ``@tool(holds_own_call=True)`` is never held by the dispatcher,
even when the platform's flags mark it sensitive: its code decides when to
hold. On a peer turn such a flagged tool is refused like any sensitive tool,
and :func:`hold_for_approval` on a peer turn gives the peer refusal and
requests nothing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

#: ``AgentInput.metadata``: the platform's per-tool sensitive flags, ``{key: bool}``.
SENSITIVE_TOOLS_KEY = "genfleet.sensitive_tools"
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
_PEER_REFUSAL = "Error: this tool needs an owner's approval and can't be used on a call from another agent."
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


def review_digest(review: Any) -> str:
    """The hex sha256 of ``review``'s :func:`canonical_json`.

    The platform binds an approval to a hash that covers a digest of the
    ``review`` it recorded, and that hash (``args_hash``) is part of what an
    approved call's signature covers. The platform computes its own digest
    from its own copy: this function is the same construction for your tests
    and logs, not a value the platform compares. The two can differ for a
    float with a whole value (``1250.0`` is written ``1250`` by the
    platform), so use integers, or strings, for amounts you want to match.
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
        for a call the dispatcher held (a sensitive tool)."""
        held = self.arguments.get(HELD_ARGUMENT)
        return held if isinstance(held, dict) else None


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
    #: Set only while the approved call itself runs.
    approved: ApprovedCall | None = None
    hold: _Hold | None = None
    #: The call asked to hold but nothing may be requested; what the model is told.
    refusal: str | None = None


_call_scope: ContextVar[_CallScope | None] = ContextVar("genfleet_sdk_call_scope", default=None)


def approved_call() -> ApprovedCall | None:
    """The approved call this tool call is the run of, or None.

    Not None only inside the one tool call ``Agent`` runs first on an approved
    follow-up turn, after it verified the platform's signature. Every other
    call, in that turn or any other, gets None. ``.held`` is what the tool
    passed to :func:`hold_for_approval` when it asked.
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

    ``held`` and ``review`` are JSON objects (dicts of plain JSON values).
    ``held`` is at most :data:`MAX_HELD_BYTES` and ``review`` at most
    :data:`MAX_REVIEW_BYTES` as :func:`canonical_json`; `HoldError` otherwise.
    One call holds once.

    Nothing is requested, and the returned text says so to the model, when
    the turn came from another agent, when the model's call has an argument
    named ``held``, or when the model's own arguments leave no room for
    ``held`` within :data:`MAX_HELD_BYTES`.

    Raises `RuntimeError` outside a tool call run by ``Agent``, and inside the
    approved run itself (it is already approved).
    """
    scope = _call_scope.get()
    if scope is None:
        raise RuntimeError("hold_for_approval works only inside a tool call that Agent runs")
    if scope.approved is not None:
        raise RuntimeError("hold_for_approval can't be used in the approved run of a call")
    if scope.hold is not None or scope.refusal is not None:
        raise RuntimeError("hold_for_approval was already called for this tool call")
    _bounded_object("held", held, MAX_HELD_BYTES)
    if review is not None:
        _bounded_object("review", review, MAX_REVIEW_BYTES)
    if note is not None and not (isinstance(note, str) and note.strip()):
        raise HoldError("note must be a non-empty string, or None")
    if scope.peer_turn:
        scope.refusal = _PEER_REFUSAL
    elif HELD_ARGUMENT in scope.arguments:
        scope.refusal = _RESERVED_ARGUMENT
    elif not _fits({**scope.arguments, HELD_ARGUMENT: held}, MAX_HELD_BYTES):
        scope.refusal = _UNHOLDABLE_ARGUMENTS
    else:
        scope.hold = _Hold(held=held, review=review, note=note)
        return note or _PENDING_RESULT
    return scope.refusal


def _bounded_object(name: str, value: Any, limit: int) -> None:
    if not isinstance(value, dict):
        raise HoldError(f"{name} must be a JSON object (a dict)")
    if not _is_plain_json(value):
        raise HoldError(
            f"{name} must be plain JSON: dicts with string keys, lists, strings, finite numbers, "
            "booleans and None, with no NUL character and no key named "
            + ", ".join(sorted(_FORBIDDEN_KEYS))
        )
    try:
        size = len(canonical_json(value))
    except (TypeError, ValueError, RecursionError) as exc:  # a lone surrogate
        raise HoldError(f"{name} has no canonical JSON form") from exc
    if size > limit:
        raise HoldError(f"{name} is {size} bytes as canonical JSON; the limit is {limit}")


def _fits(value: Any, limit: int) -> bool:
    try:
        return len(canonical_json(value)) <= limit
    except (TypeError, ValueError, RecursionError):  # not JSON, NaN, a lone surrogate
        return False


def _is_plain_json(value: Any, depth: int = 0) -> bool:
    """Whether ``value`` survives the trip unchanged: what is sent is what comes back."""
    if depth > 64:
        return False
    if value is None or isinstance(value, bool | int):
        return True
    if isinstance(value, float):
        return value == value and value not in (float("inf"), float("-inf"))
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
