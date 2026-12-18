---
title: A2A Server (serve)
description: Expose any AgentProtocol as an A2A v1.0 HTTP and SSE server with serve() and create_app().
---

Install the `[serve]` extra:

```bash
pip install "genfleet-sdk[serve]"
```

## `serve()` and `create_app()`

```python
from genfleet.sdk.serve import create_app, serve

serve(
    agent,
    name="my-agent",
    description="Answers customer questions",
    host="0.0.0.0",
    port=8000,
    public_url=None,
    accept_history=False,
    accepted_input_types=None,
    output_types=None,
    max_body_bytes=8 * 1024 * 1024,
)

# Or mount the FastAPI app yourself:
app = create_app(agent, name="my-agent")
```

:::caution[Authentication]
`serve()` has no built-in authentication and binds `0.0.0.0` by default. Bind `127.0.0.1` for local use, or place your own auth proxy in front before exposing it publicly. Have your proxy strip all `genfleet.*` keys from incoming request `metadata`.
:::

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/.well-known/agent-card.json` | A2A v1.0 agent card |
| `POST` | `/` | JSON-RPC 2.0: `SendMessage` (sync) and `SendStreamingMessage` (SSE) |

### Example request

```bash
curl -X POST http://localhost:8000 \
  -H "Content-Type: application/json" -H 'A2A-Version: 1.0' \
  -d '{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":{"message":{"messageId":"m1","role":"ROLE_USER","contextId":"user-123","parts":[{"text":"Hello"}]}}}'
```

## Sessions, history, and files

- **Sessions**: `contextId` becomes `AgentInput.metadata["session_id"]` (taking precedence over any `session_id` in request metadata). Without a `session_id`, each turn is stateless.
- **Prior history**: `metadata["genfleet.history"]` is stripped by default; pass `accept_history=True` only when a trusted caller supplies history.
- **Files**: A2A file parts (`raw`/`url`) and data parts (`application/json`) map into `AgentInput.parts`. Undeclared MIME types are refused with JSON-RPC error `-32005` (`ContentTypeNotSupported`). Request bodies exceeding `max_body_bytes` (default 8 MiB) are refused with `-32600`.
- **Tool events**: `SendStreamingMessage` relays tool call and result events (`TOOL_EVENT_KEY`) on non-final `working` status updates.
