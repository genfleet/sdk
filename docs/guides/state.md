# Workflow state

Workflow state is separate from conversation memory. Use it when a task spans
multiple steps, needs to pause and resume later, or performs external side
effects that must be deduplicated with idempotency keys.

Two backends implement the async `StateStore` protocol (selected via
`state_for(...)` or `Agent(state=...)`):

- **Hosted (`PlatformStateStore`)**: an `Agent` running on the platform selects
  `PlatformStateStore` automatically, and `agent.state` is kept by the
  platform. Passing `Agent(state="platform")` states this explicitly and fails
  fast when the agent is not hosted. Inside a turn, every platform memory and
  state call carries the turn's id in the `x-genfleet-turn-id` header (the
  turn's `turn_id`, else `request_id`, else `message_id`).
- **Local / self-hosted (`LocalStateStore`)**: `LocalStateStore(path)` wraps an
  SQLite store on a worker thread. It refuses to open on a hosted agent, whose
  local files do not survive a restart.

## Runs, checkpoints, pause/resume, and effect claims

```python
from genfleet.sdk import LocalStateStore

store = LocalStateStore("/var/lib/my-agent/runs.sqlite3")

run = await store.create(
    "orders-agent",
    verified_caller_id,
    {"order_id": order_id},
    subject=customer_id,
)

# Save progress before waiting for an external event (not an approval).
run, resume_token = await store.pause(
    run.run_id,
    agent="orders-agent",
    owner=verified_caller_id,
    version=run.version,
    state={"order_id": order_id, "step": "waiting"},
    ttl_seconds=3600,
)

# A later process atomically consumes the resume token once.
run = await store.resume(
    run.run_id,
    agent="orders-agent",
    owner=verified_caller_id,
    token=resume_token,
)

# Record intent before an external side effect to get a stable idempotency key.
effect = await store.claim_effect(
    run.run_id,
    "charge-order",
    agent="orders-agent",
    owner=verified_caller_id,
)
receipt = payment_client.charge(order_id, idempotency_key=effect.idempotency_key)
await store.complete_effect(
    run.run_id,
    "charge-order",
    agent="orders-agent",
    owner=verified_caller_id,
    result={"receipt": receipt.id},
)

run = await store.complete(
    run.run_id,
    agent="orders-agent",
    owner=verified_caller_id,
    version=run.version,
    state={"order_id": order_id, "step": "done"},
)
```

Each run is returned as a `RunState` (`run_id`, `status`, `version`, `state`,
`subject`, timestamps) and each effect claim as an `EffectState` (`effect_id`,
`status`, `idempotency_key`, `result`).

- `checkpoint(...)` updates a running run's state without pausing.
- State writes require optimistic concurrency via the last returned `version`.
- A pause lasts at most **30 days** on both backends. Keep resume tokens private.
- `cancel(...)` closes an expired or abandoned run.
- `purge(...)` removes the owner's runs and effect records; `purge_subject(...)`
  deletes one subject's runs within the agent (refused on a customer turn).

### Effect claims and crash recovery

`claim_effect` records intent before the remote call and returns a stable
`idempotency_key` to pass to the remote API. A second claim for the same
`effect_id` is rejected, even after a restart.

If a worker crashes between `claim_effect` and `complete_effect`, `get_effect`
reports status `"claimed"`: the remote outcome is uncertain and must be
reconciled before proceeding. The store never silently replays a side effect.

## Scope: who a run belongs to

Every store call accepts `agent` and `owner`:

- **Locally**: you choose both. Pass a stable agent id and the caller id your
  ingress verified (for example `caller_of(input.metadata).id`).
- **Hosted**: the platform stamps workspace, agent instance, and owner from the
  **verified caller of the running turn** (role included — `customer` and
  `operator` runs never mix). `owner` is ignored when hosted, and one
  `PlatformStateStore` keeps one `agent` value (passing a different one raises
  `StateError`).
- Calls made outside any turn use the agent's **background scope**, which no
  customer turn can read. A call naming a turn that has already ended is
  refused. See [Scheduled and event-driven work](triggers.md#workflow-state-and-the-background-scope)
  for running background tasks cleanly.

## Pause/resume is not an approval

A paused run can be resumed by whoever holds its resume token within the same
owner scope, including the requester. Do not build a human approval gate on
`pause`/`resume`: use `@tool(sensitive=True)` for actions that require a
workspace owner or admin's approval (see
[Approvals and outbound messages](approvals-and-messaging.md)).

## Limits and errors

| Exception | When it is raised |
|-----------|-------------------|
| `StateError` | Base class for every state store failure (version conflict, invalid transition, bad token, etc.) |
| `StateTooLarge` | State or effect result payload exceeds **64 KiB** |
| `StateQuotaExceeded` | Hosted quota exceeded (runs per agent, effects per run, stored bytes, or request rate) |
| `PlatformStateError` | Hosted store failure; carries HTTP `.status` (`0` when unreachable) and `.op` |
| `StorageLimitExceeded` | Workspace reached its storage limit (HTTP 402). Subclasses both `PlatformStateError` and `PlatformMemoryError`. Carries `limit_bytes`, `current`, `required_bytes`, and `categories` (each `None` if omitted). Never retried — free space or raise the workspace limit first. |
