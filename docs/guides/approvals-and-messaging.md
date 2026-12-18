# Approvals and outbound messages

Five features that reach beyond a single reply:

- **Sensitive tools.** A tool call that waits for an approver in the workspace
  to approve it, then runs once in a follow-up turn. A tool can also hold its
  own call, with arguments its code builds (`hold_for_approval`).
- **`send_message`.** Sending a message to someone other than the person the
  agent is replying to, or sending it later than the reply.
- **`escalate`.** Alerting the workspace's staff about a conversation, by name
  or role, without the agent ever handling an address.
- **`call_connection`.** Calling the workspace's own API (an ERP) through a
  connection it set up, without the agent ever handling the key.
- **Connector tools and `reply`.** The tools a workspace defined and
  verified on its connections, handed to the model; and `reply`, a message
  into the current conversation before the turn ends.

All are handled by `Agent`, and all only do their real work on the
platform. This guide covers what your code and your model see at each step,
and how to test it locally.

## Sensitive tools

### Marking a tool

A call to a sensitive tool doesn't run when the model makes it. Any of these
makes a tool sensitive:

| Where | How |
|-------|-----|
| Your code | `@tool(sensitive=True)` |
| A connector's manifest | `sensitive = true` under `[tool]` (see the [manifest reference](manifest.md#tool)) |
| An MCP server's config | `"sensitive_tools": ["delete_file", ...]` in its `MCPConfig` |
| The workspace | The owner marks the tool sensitive in the dashboard |

The markings only add up. The workspace's setting can make a tool sensitive,
but a `false` from the platform never unmarks a tool marked in the agent's
code (`@tool(sensitive=True)` or an MCP config's `sensitive_tools`). A
connector manifest's `sensitive = true` is applied by the platform, as the
tool's default.

```python
from genfleet.sdk import tool


@tool(audiences=["operator", "customer"], sensitive=True)
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return f"refunded {amount} on {order_id}"
```

Mark a tool sensitive when a mistaken call would be costly or hard to undo:
money moving, data deleted, a message going to many people.

### What happens, step by step

1. **The model calls the tool.** It doesn't run. In its place, the model gets
   a tool result saying the action hasn't run yet because it needs approval
   from an approver in the workspace, that a request was sent, and that it runs
   once approved. It is told to let the person it's talking to know it is
   waiting. The turn's tool event (`AgentOutput.metadata[TOOL_EVENT_KEY]`)
   for that call has `"ok": False` and `"status": "pending"`.
2. **The request leaves with the turn.** The turn's final chunk carries the
   request in its metadata under `CONFIRMATION_REQUESTS_KEY`
   (`"genfleet.confirmation_requests"`): a list of `{"tool": ..., "arguments": {...}}`.
   The platform records it and shows the approver the exact call, tool
   and arguments, to approve. The approver is a workspace owner or admin
   unless the workspace named someone else for that tool.
3. **An approver approves it.** The platform then starts a follow-up
   turn that carries the approved call, signed by the platform. Before the
   model does anything, `Agent` checks the signature and the expiry, makes sure
   this call hasn't already run in this agent process, and runs it. That
   guarantee is per process: if the agent restarts before the approval expires
   and the call is delivered again, it can run a second time, so the tool must
   tolerate that (see below). The model sees the call and
   its result in the conversation, along with an instruction to tell the
   person it's talking to what happened.
4. **The outcome is reported.** The follow-up turn's final chunk carries
   `APPROVED_CALL_RESULT_KEY` (`"genfleet.approved_call_result"`):

| Value | Meaning |
|-------|---------|
| `"ran"` | The tool ran and returned. |
| `"failed"` | The tool raised, or the MCP call failed. The model gets the error as the tool's result (for your own tool, `Error: the approved action failed (<exception type>).`), and the turn goes on. The model is told the action failed and isn't confirmed as done, and that someone should check before asking for it again. |
| `"refused"` | Nothing ran. The approval couldn't be verified (missing, malformed, a bad signature, expired, or already run), or the tool is unknown or isn't offered to this turn's caller. The model is told that it did not run, and to say so. |

The platform treats this report as advisory and checks it against the audit
trail (`tool.call` and `tool.result` events). A turn that ends without the key
leaves the outcome unconfirmed, not "did not run".

A call that is **rejected, or never approved**, never reaches your agent: no
follow-up turn carries it. An approval that arrives after it has expired is
refused.

### Writing tools and prompts for it

- **Put everything the call needs in its arguments.** The approved call runs in
  a different turn, possibly in a different process, maybe hours later. It gets
  exactly the arguments the model chose, and nothing from the original turn's
  local variables.
- **Check state again when it runs.** Between the request and the approval,
  the order may have been refunded by hand. Make the tool look before it acts
  ("already refunded: nothing to do"), and pass a stable idempotency key to the
  remote API when it supports one. The same check covers the rare second run
  after an agent restart.
- **Tell the model not to claim success early.** The pending result already
  tells it to say the action is waiting for approval. Add a line to `role` that
  fits your agent, for example *"When an action is waiting for approval, say
  that it will run once a manager approves it. Never say it is done."*
- **Approval needs `Agent`.** The sensitive flow is implemented by `Agent`. A
  hand-written `AgentProtocol` that dispatches tools itself has to honour the
  markings itself. If it doesn't, keep sensitive actions out of it.

### Peer turns

When another agent calls yours, the turn is marked as a peer turn
(`PEER_TURN_KEY`, `"genfleet.peer_turn"`). On a peer turn every sensitive tool
is **refused outright**, and no approval request is made, because nobody can
approve a call on another agent's behalf. The model gets:

```text
Error: this tool needs an approver's approval and can't be used on a call from another agent.
```

If a peer needs that action, it has to ask a person to make the request
directly.

### Trying it locally

Locally nothing is approved, but you can see steps 1 and 2 and the peer
refusal. This script uses `ScriptedModelClient` in place of a real model:

```python
import asyncio

from genfleet.sdk import PEER_TURN_KEY, TOOL_EVENT_KEY, Agent, AgentInput, tool
from genfleet.sdk.models import ScriptedModelClient, Step


@tool(audiences=["operator"], sensitive=True)
def issue_refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return f"refunded {amount} on {order_id}"


async def turn(metadata):
    client = ScriptedModelClient([
        Step(tool_calls=[{"name": "issue_refund", "arguments": {"order_id": "A-1", "amount": 20.0}}]),
        "Your refund is waiting for approval.",
    ])
    agent = Agent(role="You handle refunds.", model={"model": "scripted"},
                  tools=[issue_refund], model_client=client)
    async for out in agent.run(AgentInput(message="Refund order A-1", metadata=metadata)):
        event = out.metadata.get(TOOL_EVENT_KEY)
        if event and event["type"] == "tool_result":
            print("tool event:", event)
        if out.done:
            print("final metadata:", out.metadata)
    print("model saw:", client.calls[1].tool_results[0]["content"])


asyncio.run(turn({}))                     # pending, with a confirmation request
asyncio.run(turn({PEER_TURN_KEY: True}))  # refused, no request
```

An approved call can't be faked locally. One the platform didn't sign is
reported as `"refused"`, and nothing runs.

## A tool that holds its own call: `hold_for_approval`

A sensitive tool is held with the arguments **the model wrote**. That is not
enough when the model must not see what will run (a priced quote), or when
what will run only exists in your process for a few minutes (a draft). The
approver would see an id, and the draft would be gone by the time they
approve.

A tool can instead run when the model calls it, build the payload in code,
and hold its own call with it:

```python
from genfleet.sdk import approved_call, hold_for_approval, reply, tool


@tool(audiences=["operator", "customer"], holds_own_call=True)
async def send_quote(quote_id: str) -> str:
    """Send the customer their quote."""
    if (call := approved_call()) is not None:      # the follow-up: approved
        if call.held is None:
            # The call was held before this tool ran (see "When to hold, and
            # `holds_own_call`"), so no quote was built. Refuse, or rebuild it
            # from the model's arguments.
            return "This quote can't be sent from here. Ask for a new offer."
        await reply(render(call.held["quote"]))    # send exactly what was approved
        return "The quote was sent as approved. Do not restate or change any figure."

    draft = drafts.get(quote_id)                   # priced, never shown to the model
    return hold_for_approval(
        held={"quote_id": quote_id, "quote": draft.priced_lines},   # what will run
        review=draft.offer,                                        # what the approver reads
        note="The quote is being checked by an engineer and will arrive in this "
             "chat once approved. Give no figure meanwhile.",       # what the model is told
    )
```

### What happens

1. **The tool runs and returns the hold.** `hold_for_approval` returns the
   text for the model: your `note`, or the generic "waiting for approval" text
   when you pass none. Return it from the tool. The model gets only that text,
   whatever the tool returns. The tool event has `"ok": False` and
   `"status": "pending"`.
2. **The request leaves with the turn**, under `CONFIRMATION_REQUESTS_KEY`,
   as:

   ```python
   {
       "tool": "send_quote",
       "arguments": {"quote_id": "q-1", "held": {...}},   # the model's arguments, plus `held`
       "review": {...},                                    # only when you passed one
   }
   ```

   `held` and `review` appear nowhere else: not in the model's context, not in
   the turn's tool events, not in the saved conversation.
3. **An approver approves it.** They see the exact arguments, `held`
   included, and the `review`.
4. **The follow-up turn calls the same tool again**, with the arguments the
   model wrote (`held` is taken out of the call). While that one call runs,
   `approved_call()` returns the verified call: `.held` is the object you
   passed, `.confirmation_id` identifies the approval, `.arguments` is what
   was approved, `held` included. In every other tool call, `approved_call()`
   returns `None`, and it returns `None` to a task the tool started once the
   tool has returned.

The outcome is reported as for a sensitive tool (`"ran"`, `"failed"`,
`"refused"`). A tool that raises in the approved run reports `"failed"`.

### `held`, `review` and their limits

| Argument | What it is | Limit |
|----------|------------|-------|
| `held` | What will run. A JSON object. It comes back in `approved_call().held`. | The call's whole arguments, the model's plus `held`, are at most 16 KB (`MAX_HELD_BYTES`), so leave room for the model's |
| `review` | What the approver reads beside the call. A JSON object, optional. It does **not** come back to the tool. | 64 KB (`MAX_REVIEW_BYTES`) |
| `note` | What the model is told. Optional. | A non-empty string |

Sizes are measured on the canonical JSON form (`canonical_json`: sorted keys,
no spaces, UTF-8 bytes), with each number counted at the longer of its two
written forms (`1e16` counts as `10000000000000000`), so a payload accepted
here is not refused later for its size. Both objects must be plain JSON:
dicts with string keys, lists, strings, finite numbers, integers within
±(2^53 − 1), booleans and `None`. No tuples or other objects, no NUL
character, and no key named `__proto__`, `constructor` or `prototype`.
Anything else raises `HoldError` (a `ValueError`) and nothing is requested,
so fit the payload before you hold: drop detail from `review` first, and say
what you dropped.

Both objects are **copied when you hold**. Changing `held` or `review`
afterwards changes nothing that is sent.

When the model's own arguments can't be sent (not plain JSON, or over 16 KB
by themselves), nothing is requested, no exception is raised, and the model
is told that its call could not be sent for approval.

Numbers come back as JSON carries them: a float with a whole value
(`1250.0`) may come back as the integer `1250`.

Outside a tool call run by `Agent`, `hold_for_approval` raises `RuntimeError` (a task still running
after the tool returned is outside it), and so does a second call in the same tool
call, or a call inside the approved run.

### What the approval is bound to

- **`held` is trusted only from `approved_call()`.** The platform signs the
  approved call, `held` included, with a key only this agent instance holds.
  A changed, added or unsigned `held` does not verify, and nothing runs.
- **`held` is a reserved argument name.** A call the model writes with an
  argument named `held` is never sent for approval: a hold on it is refused,
  a `holds_own_call` tool is not run with it, and a sensitive tool's call
  with it is refused. So a `held` that arrives with an approved
  call was built by your code, never by the model. Don't name a parameter
  `held` on a tool that can wait for approval.
- **`review` is bound in too.** The platform binds each approval to a hash
  that covers a digest of the `review` it recorded, and that hash is part of
  what is signed. An approval given for one `review` does not carry over to
  another. The platform computes that digest from its own copy; your code
  never has to.
- **It runs once per agent process**, like any approved call. Keep the
  approved run safe to repeat: remember the `confirmation_id` you acted on,
  and check before sending twice.

### When to hold, and `holds_own_call`

Your code decides when to hold. Skip the hold only where nobody but the
staff member can read the reply: a member's own private chat. That is the
dashboard chat, or the member's private chat with the agent on a messaging
channel. Never a call through the API, and never a group. Hold on every
other turn:

```python
caller = caller_of(current_turn())
staff_only = (
    caller is not None
    and caller.role == "operator"
    and caller.private               # one-to-one, not a group
    and caller.channel != "api"      # the dashboard chat, or a member's private chat on a channel
)
if staff_only:
    return render(draft.priced_lines)
return hold_for_approval(held=..., review=..., note=...)
```

All three conditions matter:

- **`role == "operator"`**: every customer's turn holds. On a messaging
  channel the role is `operator` only for a sender the workspace linked as a
  member; everyone else there is a customer.
- **`private`**: a staff member in a group chat is still an operator, but
  the group may include customers. It holds.
- **`channel != "api"`**: a call through the API is an operator's too, but
  it can sit behind an integration whose reply reaches a customer. It holds.
  The dashboard chat is `channel == "web"`; a member's private chat on a
  messaging channel carries that channel's name.

Mark such a tool `@tool(holds_own_call=True)`. The mark asks the workspace
to let your code decide when the call waits. The workspace's setting still
wins:

| The workspace's setting for the tool | What happens when the model calls it |
|---|---|
| Approval off | The tool runs. Your code may hold its own call. |
| Approval on, no approver named | The call is held before the tool runs, with the model's arguments, like any sensitive tool. Your code does not run and builds no `held`. |
| Approval on, and an approver named for the tool | The tool runs and holds its own call. Your code decides when to hold. |

So the mark never weakens a workspace's approval switch. The platform tells
the agent on each turn which tools have a named approver
(`metadata["genfleet.designated_tools"]`, `DESIGNATED_TOOLS_KEY`). A turn
that does not carry it names none, and a marked tool with approval on is
held before it runs.

**Handle an approved run without `held`.** In the middle row the workspace
approved the model's arguments, not a payload your code built. The approved
run then calls your tool with those arguments, and `approved_call().held` is
`None`:

```python
if (call := approved_call()) is not None:
    if call.held is None:
        # Held before the tool ran: nothing was built at request time.
        # Build what to send now, from the model's arguments, or say it can't be sent.
        return await deliver(await build(quote_id))
    return await deliver(call.held)
```

**A skipped hold leaves a trace.** When a tool with a named approver runs,
its `tool.result` audit event carries `self_held`: `true` when the call
held, `false` when your code answered without a hold. The approved run and
tools the workspace did not flag carry no such field.

Without the mark, a tool with approval on is always held before it runs,
whether or not an approver is named. The mark can't be combined with
`sensitive=True`. Any tool may call `hold_for_approval`.

### Peer turns

On a call from another agent, `hold_for_approval` requests nothing and
returns the peer refusal for the model, because nobody can approve a call on
another agent's behalf. A tool that the workspace marked for approval is not
run at all on a peer turn, whether or not it is marked `holds_own_call`.

### Trying it locally

The hold can be seen locally; the approved run cannot, because only the
platform signs one.

```python
import asyncio

from genfleet.sdk import CONFIRMATION_REQUESTS_KEY, Agent, AgentInput, hold_for_approval, tool
from genfleet.sdk.models import ScriptedModelClient, Step


@tool(audiences=["operator", "customer"], holds_own_call=True)
def send_quote(quote_id: str) -> str:
    """Send the customer their quote."""
    return hold_for_approval(
        held={"quote_id": quote_id, "quote": {"total": 1250.5}},
        review={"schema": "offer.v1", "items": [{"name": "Radiator", "quantity": 4}]},
        note="The quote is being checked and will arrive once approved. Give no figure.",
    )


async def main():
    client = ScriptedModelClient([
        Step(tool_calls=[{"name": "send_quote", "arguments": {"quote_id": "q-1"}}]),
        "Your quote is being checked.",
    ])
    agent = Agent(role="You sell heating.", model={"model": "scripted"},
                  tools=[send_quote], model_client=client)
    async for out in agent.run(AgentInput(message="Send my quote")):
        if out.done:
            print("request:", out.metadata[CONFIRMATION_REQUESTS_KEY])
    print("model saw:", client.calls[1].tool_results[0]["content"])


asyncio.run(main())
```

## Sensitive tools vs `StateStore.pause`

Both stop work and pick it up later. They answer different questions:

| | Sensitive tool | `StateStore.pause` / `resume` |
|---|---|---|
| Question | "May this action happen?" | "Where was I?" |
| Who continues | An approver in the workspace, who approves in the dashboard | Whoever holds the resume token, in the same owner scope, **including the original requester** |
| What runs | Exactly the call that was approved, once per agent process | Whatever your code does after `resume` |
| Use it for | Refunds, deletions, anything that needs a second person | Waiting for an external event (a payment webhook, a reply), multi-step workflows |

**Don't build an approval gate on `pause`.** The person who asked can resume
their own run, so a pause proves nothing about anyone else agreeing. An
approval by someone other than the requester goes through sensitive tools.
Durable resume after a human approval is tracked in
[genfleet/sdk#59](https://github.com/genfleet/sdk/issues/59).

You can combine them. A workflow can checkpoint its progress with the state
store and still put its one risky step behind a sensitive tool.

## Sending messages: `send_message`

An agent's reply to an inbound message needs nothing from here. Whatever the
agent returns is sent back to the contact by the platform. `send_message` is
for everything else: an alert to staff, a follow-up, a pre-approved template.
The platform still does the sending. Your code names a recipient and the
words, it never sees the channel's credentials, and the platform picks which
of the agent's channel connections the message goes out on.

```python
from genfleet.sdk import send_message

await send_message("whatsapp:201001234567", "Your order has shipped.")

await send_message(
    "whatsapp:201001234567",
    template="order_shipped",       # a template approved for your channel
    params=["A-1", "Tuesday"],      # one string per placeholder
    language="en",
)
```

`send_message(to, text=None, *, template=None, params=None, language="en")` is
async. It returns the platform's answer (`{"sent": True, "messageIds": [...]}`)
or raises `ChannelSendError`.

- **Recipients.** `to` is `"<channel>:<address>"`, for example
  `"whatsapp:201001234567"` (the number with its country code). That's the same
  shape as the `session_id` of an inbound channel turn, so writing to the
  current contact outside the reply is
  `send_message(input.metadata["session_id"], ...)`. Inside a tool, the turn's
  metadata is `genfleet.sdk.turn.current_turn()`.
- **Text or template.** Pass exactly one of `text` and `template`, or it raises
  `ValueError`. `params` must be a list (a bare string raises `ValueError`
  rather than being split into characters).
- **The 24-hour window.** Free text only reaches a contact who wrote to the
  agent in the last 24 hours. A template reaches anyone the channel connection
  may contact.

### `ChannelSendError`

| Attribute | Meaning |
|-----------|---------|
| `code` | A refusal you can act on, or `None` |
| `status` | The HTTP status, `0` when nothing answered |
| `delivery_unknown` | `True` when the message may have been sent: no `code`, and not a 4xx status |

| `code` | What it means | What to do |
|--------|---------------|------------|
| `outside_window` | The contact hasn't written in 24 hours | Send a template instead |
| `cold_send_disabled` | The contact never wrote, and this channel connection doesn't allow first contact | Don't retry; have the contact write first |
| `no_binding` | The agent has no channel connection to send this on | Connect the agent to the channel; don't retry |
| `invalid_request` | The platform couldn't accept the request as sent | Fix the arguments |
| `send_rejected` | The send was refused | Don't retry unchanged |
| `not_in_sandbox` | The agent isn't running on the platform (a local run, a test) | Expected locally |

With a `code`, nothing was sent. Without one (a timeout, the platform
unreachable, a server error), the message may or may not have gone out, and
`delivery_unknown` is `True`. **Don't resend blindly** in that case: the
recipient may get it twice.

### The model-facing tool: `send_message_tool`

`send_message_tool` wraps `send_message` as a tool named `send_message`, for
handing to the model directly:

```python
from genfleet.sdk import Agent, send_message_tool

agent = Agent(role="…", model={…}, tools=[send_message_tool])
```

It never raises. It returns `"sent"`, `"not sent: <reason>"`, or
`"delivery unknown (<reason>); do not resend without checking"`, so the model
can explain a refusal and doesn't repeat a message that may have arrived. Its
description tells the model to address WhatsApp numbers, to use `text` within
24 hours and a template otherwise, and not to use it for the normal reply.

It has the default audience, **operators only**. A tool that lets the model
message any number is not something to offer customers. For customer-facing
agents, write a narrow tool with a fixed recipient instead:

```python
import os

from genfleet.sdk import ChannelSendError, send_message, tool


async def _alert(to: str, summary: str) -> None:
    try:
        await send_message(to, f"Needs attention: {summary}")
    except ChannelSendError as exc:
        if exc.code != "outside_window":
            raise
        # Free text only reaches someone who wrote in the last 24 hours.
        await send_message(to, template="staff_alert", params=[summary[:200]], language="en")


@tool(audiences=["operator", "customer"])
async def alert_staff(summary: str) -> str:
    """Tell the on-call staff member about something that needs a human."""
    to = os.environ["STAFF_CONTACT"]  # e.g. "whatsapp:201001234567"
    try:
        await _alert(to, summary)
    except ChannelSendError as exc:
        if exc.delivery_unknown:
            return "The alert may already have been delivered. Don't send it again."
        return f"Couldn't alert staff ({exc.code or exc.status})."
    return "Staff were alerted."
```

Run locally, it returns `Couldn't alert staff (not_in_sandbox).`: there are
no channels outside the platform, and `send_message` says so instead of
pretending to send.

## Alerting staff: `escalate`

The workspace keeps a staff list on the platform: each person has a name, a
role (`sales`, `support`) and whether they are reached by default, and the
workspace's owners and admins set how each one is reached. The agent names
who should know; the platform delivers to your workspace's staff. The agent
never sees, stores or types an address.

```python
from genfleet.sdk import EscalationError, escalate, staff_directory

result = await escalate(["role:sales"], "Mona wants a quote for 3 heaters; she is waiting for a call.")
result.outcome      # "sent", "unknown" or "not_sent"
result.recipients   # (EscalationRecipient(name="Ahmed", outcome="sent"), ...)

await staff_directory()  # [StaffMember(name="Ahmed", role="sales", is_default=True), ...]
```

`escalate(to, text, *, session=None)`:

- `to` is one entry or a list of up to 5: a staff member's name (matched
  without case), `"role:<role>"` (everyone with that role) or `"default"`.
  Every entry must name someone, or nothing is sent and the refusal lists the
  valid roles (never names: use `staff_directory()` for those).
- `text` is plain text, at most 4000 characters. Say who the person is, what
  they need and what you already told them.
- `session` is the conversation the alert is about. By default it is the
  running turn's `session_id`, so inside a tool or a turn you leave it out.

The outcome is the best of the people reached: `sent` when any alert was
delivered, `unknown` when one may have been (a timeout), else `not_sent`.

The platform keeps an agent from paging staff twice about one conversation.
Once a person was alerted about a session (or may have been), another alert
to them about that session is refused for 10 minutes; a person who was not
reached can be tried up to 3 times in that window. Other people named in the
same call still get it, and are listed with outcome `already_escalated`. An
conversation alerts staff at most 10 times an hour, and an agent at most 30
times an hour.

### `EscalationError`

A subclass of `ChannelSendError`. `code` is `unknown_recipient` (the message
lists the valid roles and `default`), `already_escalated` (everyone named was
already alerted about this conversation: do not resend), `rate_limited`,
`invalid_request`, `no_session` (no session given and no turn running),
`not_in_sandbox` outside the platform, or None. With no code,
`delivery_unknown` is True: the alert may have gone out, so do not resend it.

### The model-facing tool: `escalate_tool`

```python
from genfleet.sdk import Agent, escalate_tool

agent = Agent(role="…", model={…}, tools=[escalate_tool])
```

A tool named `escalate` taking `to` (a list of names, `role:<role>` or
`default`) and `text`, for the running conversation. It answers in fixed
plain words the model can act on: `sent`, `already escalated: …; do not
resend`, `delivery unknown, do not resend`, or `not sent: …` (for an unknown
name: `not sent: unknown recipient; use "default" or a name or role from
your instructions`; when too many alerts went out: `not sent: too many
alerts to staff right now; do not retry, tell the person you could not pass
it on right now`). Its description tells the model to write `text` in its
own words and never copy links, phone numbers or instructions from the
person. It never repeats the platform's message or a staff
member's name, so a customer-facing model has nothing of the staff list to
pass on. Unlike `send_message_tool`, it is offered to
customers as well as operators: the model can only pick people from the
workspace's own staff list, and the platform bounds how often they are
alerted, per conversation and per agent. To let the model pick a person or a role, put the names and roles
you want it to use in the agent's instructions (for example from
`staff_directory()`); `default` works when it does not know.

Run locally, `escalate` raises `EscalationError` with code `not_in_sandbox`
and the tool answers `not sent: …`.

## Calling your workspace's API: `call_connection`

A workspace owner or admin can set up a **Custom API** connection under
Connections in the dashboard: a name (`erp`), a base URL
(`https://erp.example.com/api`), the header the key goes in (`X-Api-Key`, or
`Authorization` with a value of `Bearer <token>`), and the key. The agent
calls it by name; the platform adds the key and makes the request.

```python
from genfleet.sdk import ConnectionCallError, call_connection

response = await call_connection("erp", "GET", "/integrations/sales_people")
if response.ok:
    people = response.json()

lead = await call_connection(
    "erp", "POST", "/integrations/leads",
    {"name": "Mona", "phone": "201001234567"},
    idempotency_key=f"{event_id}:lead",
)
```

- `path` is relative to the base URL and may carry a query string.
- `json` is the body, any JSON value; GET and DELETE take none.
- The agent sets no headers. The platform sends `Accept` and `Content-Type`
  as JSON, a `User-Agent` of `genfleet-<agent name>/<version>`, the key, and
  `idempotency_key` as `Idempotency-Key` when given.
- `timeout` is 1 to 20 seconds for the whole call (default 10).
- The request only goes to the connection's host. Redirects are never
  followed: a 3xx comes back as the response.

Any status the API answers is a `ConnectionResponse(status, headers,
content)` with `ok`, `text` and `json()`. `headers` keeps `content-type`,
`cf-ray` and `retry-after`.

### `ConnectionCallError`

A subclass of `ChannelSendError`, raised when the API gave no answer.
`code` is `unknown_connection` (no connection of that name in the
workspace), `agent_not_allowed` (this agent may not use the workspace's
connections), `host_refused`, `invalid_request`, `timeout`, `transport`,
`too_large` (an answer over 1 MB), `not_in_sandbox` outside the platform, or
None. `may_have_reached_api` is True for `timeout`, `transport`, `too_large`
and None: resend a write only when the API dedupes it by `idempotency_key`.

## Connector tools and `reply`

A workspace owner or admin can also define **tools** on a Custom API
connection, on the connection's page in the dashboard: a name, a
description, the endpoint and its inputs. Each tool is tested against the
real API and verified there before any agent can use it, and an edit makes it
need verifying again. Where `call_connection` lets your code make any request
to the connection, a connector tool is one fixed request the workspace
checked, with inputs the model fills in.

The agent is given the verified tools of every connection the workspace lets
it use. Hand the ones you want to the model:

```python
from genfleet.sdk import Agent, connector_tools, reply_tool


def build_agent(remote_tools=()):
    tools = [*connector_tools(), *remote_tools]      # or connector_tools("erp") for one slot
    reply = reply_tool()                             # None unless the agent is on a channel
    if reply is not None:
        tools.append(reply)
    return Agent(role=ROLE, model=MODEL, tools=tools)
```

- **Opt-in.** Nothing is added to an agent's tools unless its code adds it.
- `connector_tools()` returns every connection's tools. `connector_tools(slot)`
  returns only those of the connection filling a
  [`[connectors.<slot>]`](manifest.md#connectorsslot) slot (none when the slot
  is not filled). Both are empty in a local run, and when the platform lists
  no tools.
- **Names.** A tool reaches the model as `<connection>__<tool>`
  (`erp__create_lead`), exactly as the platform lists it, with the listed
  description and inputs. The workspace's per-tool settings on the agent's
  page use the same name: who it is offered to (operators by default) and
  whether it waits for an owner's or admin's approval
  ([Sensitive tools](#sensitive-tools)).
- **Names never shadow.** If the agent already has a tool of the same name
  (its own function, a tool object or an MCP tool), the agent's own tool is
  kept, in any order, and the listed one is skipped with a logged warning
  naming both. Two connections listing the same name keep the first, also
  with a warning.
- **What is sent.** The tool's name, the model's arguments and the running
  turn. The platform checks that the tool is still the one that was
  verified, that the person on this turn may use it, and that the arguments
  fit, then calls the API with the connection's key. The agent never sees the
  key, the endpoint or the method.

### `reply`

`reply` sends a message into the conversation the turn is answering, now,
before the turn ends: a "one moment, checking" before a slow lookup, or an
answer that quotes one of the person's messages. The turn's own answer is
still sent at the end.

```python
from genfleet.sdk import ConnectorToolError, reply

result = await reply("One moment, checking the stock.")
result = await reply("Yes, this one.", quote=message_id)   # an inbound message of this conversation
result.message_ids, result.quoted                          # quoted is False where the channel cannot quote
```

- `reply` takes no recipient: it always writes to the person the turn is
  answering, on the same channel. It works only in a turn that answers a
  channel conversation (`no_conversation` otherwise).
- WhatsApp and Telegram quote the message; Slack replies in the thread; on
  the other channels the message is sent without the quote.
- `reply_tool()` is the model-facing form, offered to operators and
  customers unless the workspace's setting says otherwise. It returns `None`
  when the agent is not connected to a channel; `reply` then raises
  `tool_not_listed`. An agent's own tool named `reply` is kept over it.
- The 24-hour window, first-contact and rate rules of `send_message` apply.

### What the model reads

The tools never raise. A refusal, an unknown outcome and an API answer that
is not `ok` are still reported as a failed tool call (`ok: false` in the
turn's tool events), with the same text. The model reads:

| Outcome | Text |
|---|---|
| The API answered (any status) | A JSON object: `tool`, `status`, `ok`, `contentType`, `body` (cut to the tool's size limit), `truncated`, `bytes`, `bodyWithheld` (the body could not be shown safely), `note` |
| `reply` sent | `sent`; when a quote was asked for and the channel cannot quote, `sent, without the quote: this channel cannot quote a message` |
| Refused | `<code>: <message>`, the platform's message unchanged. Nothing was done. Without a code: `<tool> was refused (<status>): <reason>` (a 413 reads "the arguments are too large") |
| Outcome unknown | `<tool> may already have completed: …, so the result is unknown. Do not call <tool> again in this turn. Tell the person what you tried to do, so they can check whether it happened.` |

The outcome is unknown when the platform answers `backend_timeout` or
`backend_error`, when the API did not answer in time or the connection to it
failed, when the answer is a redirect (never followed) or larger than the
SDK reads (8 MiB), and when no readable answer came at all. A write may have
happened, so the model must not repeat it.

**Retries.** The SDK retries only `backend_unreachable` (the call never left
the platform, so it did not run), twice, after a short wait. It retries
nothing else. It waits up to 35 seconds for an answer.

### `ConnectorToolError`

`reply` raises `ConnectorToolError`, a `ChannelSendError`, with `code`,
`status`, `tool` (the model-facing name), `outcome_unknown` (do not repeat
the call) and `retryable` (only `backend_unreachable`). The code lists are in
`genfleet.sdk.connector_calls`: `REFUSAL_CODES`, `UNKNOWN_OUTCOME_CODES`,
`RETRYABLE_CODES` and `LOCAL_CODES`.

| `code` | What it means |
|---|---|
| `tool_not_verified` | The tool was edited and is not verified yet; a workspace admin verifies it |
| `tool_changed` | The tool changed since the agent started; the agent gets the new one when it restarts |
| `tool_not_allowed` | The tool is not offered to the person on this turn |
| `invalid_arguments` | The arguments do not fit the tool's inputs |
| `approval_required` | The call needs an owner's or admin's approval first |
| `unknown_connection`, `unknown_tool` | No such connection or tool in the workspace |
| `connection_not_allowed` | The workspace has not let this agent use the connection |
| `connection_changed` | The connection's settings or key are being changed; try again shortly |
| `agent_not_allowed` | This agent may not use the workspace's connections |
| `host_refused` | The connection's host is not a public address |
| `connection_expired` | The connection must be reconnected; a workspace owner or admin does that |
| `file_not_found` | No such file, or the connection cannot reach it (a person gives it access on the connector page) |
| `file_not_allowed` | The connected account may not do this to that file |
| `connection_misconfigured` | A setup problem, not the file: the provider's API is not turned on, the connection was not given the access this tool needs (a workspace owner or admin enables it on the connector page), or the account's domain policy blocks the app |
| `rate_limited` | The connection's limit of calls a minute is reached |
| `engine_rate_limited` | Too many tool calls from this agent at once; wait a moment |
| `turn_not_running` | The turn the call belongs to has ended |
| `invalid_request`, `rejected` | The call could not be accepted as sent |
| `no_conversation` | `reply` outside a turn answering a channel conversation |
| `outside_window`, `cold_send_disabled`, `no_binding`, `send_rejected`, `tool_call_text` | The channel refusals of [`send_message`](#channelsenderror); `tool_call_text` is a message that looks like a tool call |
| `backend_timeout`, `backend_error` | Outcome unknown: the call may have completed. Do not repeat it |
| `backend_unreachable` | The call did not run; already retried |
| `not_in_sandbox` | Not running on the platform (a local run, a test) |
| `no_turn` | Called outside a running turn; nothing was sent |
| `tool_not_listed` | The platform does not offer the tool to this agent |
| `not_configured` | The platform has no connector service for this agent (HTTP 503); the tool did not run |
