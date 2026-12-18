# Scheduled and Event-Driven Work — Reference

`genfleet-sdk` has no built-in scheduler or event bus. An agent runs only when a turn arrives (chat, channel message, or A2A request). Build recurring or event-driven jobs by combining an external caller with an idempotent operator-only tool.

## The pattern

1. **Operator-only tool**: `@tool(audiences=["operator"])` taking a deterministic job key (e.g., date `YYYY-MM-DD`, period `2026-W43`, or the sender's webhook event id). Customers never see it.
2. **Literal role mapping**: instruct the agent in `role=` to call that tool with the key when prompted.
3. **Idempotency before the side effect**:
   - Record/claim the key before acting.
   - If read-only preparation fails before the side effect, release the claim so a retry can run.
   - If the side effect itself fails or times out, mark the key `uncertain` (never blindly retry) until reconciled.
   - Pass the job key as an idempotency key to downstream APIs whenever supported.
4. **External caller**:
   - **Self-served (`serve()`)**: cron or webhook runner posts a JSON-RPC `SendMessage` with a dedicated `contextId` (e.g. `"jobs:daily-report"`). Bind `serve()` to `127.0.0.1` or place auth in front that strips all `genfleet.*` keys from request `metadata`. Check both HTTP status and JSON-RPC `.error == null` + `TASK_STATE_COMPLETED`.
   - **Hosted on Genfleet**: run `gf agents chat <agent> "<trigger message>"` from a dedicated low-privilege account. Because hosted agents have no durable local disk, keep idempotency in the target API, a check-before-write query, or your own service (not local SQLite).

## Workflow state and background scope

When a job spans multiple steps on the platform, use `agent.state` (`StateStore`). Scope is stamped automatically from the running turn:

- **Inside a turn**: scoped to the turn's verified caller (operator vs customer runs never mix). Calls referencing an ended turn are refused.
- **Outside any turn**: scoped to the agent's **background scope** (unreadable by customer turns).

Because `asyncio.create_task` copies the current `contextvars.Context` (including the active turn), a background task spawned from a tool must start in a fresh context if it outlives the turn:

```python
import asyncio
import contextvars

_background: set[asyncio.Task] = set()

def start_in_background(coro) -> None:
    task = asyncio.create_task(coro, context=contextvars.Context())
    _background.add(task)
    task.add_done_callback(_background.discard)
```

Locally (`LocalStateStore`), pass a fixed `owner` (such as `"jobs"`) for scheduled work.
