---
title: API Reference
description: Core classes, config types, protocols, schemas, and tool decorators in genfleet-sdk.
---

## `Agent`

Main developer-facing class. Implements `AgentProtocol`, wires provider selection, tool dispatch, episodic memory, runtime skills, workflow state, file handling, MCP connections, and audit logging.

```python
Agent(
    role: str,
    model: ModelConfig,
    tools: list[Callable | ToolProtocol] | None = None,
    mcps: list[MCPConfig] | None = None,
    memory: MemoryConfig | Memory | Literal["platform"] | None = None,
    context: str | None = None,
    audit: AuditConfig | None = None,
    model_client: ModelClient | None = None,
    skills: list[Skill | str | Path] | None = None,
    state: StateStore | Literal["platform"] | None = None,
    accepts: list[str] | None = None,
    files: FileResolver | None = None,
    max_images_per_turn: int = 8,
    max_image_bytes_per_turn: int = 20 * 1024 * 1024,
    max_history_turns: int | None = None,
    use_workspace_name: bool = True,
)
```

`use_workspace_name`: a workspace can give the agent a name of its own. The system prompt then ends with a line telling the model that name. Without one nothing is added. Pass `False` when your `role` already names the agent. `agent_label()` returns the name to your code during a turn, or `None`.

## `ModelConfig`

Explicit `provider/model-name` format:

```python
{"model": "openai/gpt-4o-mini", "api_key": "sk-..."}
{"model": "anthropic/claude-sonnet-4-6", "api_key": "sk-ant-..."}
{"model": "gemini/gemini-1.5-pro", "api_key": "..."}
{"model": "openrouter/google/gemini-2.5-flash", "api_key": "sk-or-..."}
{"model": "openai/deepseek-chat", "api_key": "sk-...", "base_url": "https://api.deepseek.com"}
```

Optional keys: `base_url`, `default_headers`, `options` (opaque dict forwarded to a custom `ModelClient`), and `vision: True` (sends supported image parts to the model).

### Model clients (`genfleet.model_clients`)

A package can register a custom model client under the `genfleet.model_clients` entry-point group: a factory `(ModelConfig) -> ModelClient | None` returning `None` when inactive. An explicit `Agent(model_client=...)` takes precedence over both installed factories and direct providers. For tests, use `genfleet.sdk.models.ScriptedModelClient` or `FakeModelClient`.

## `MemoryConfig`

Episodic memory stores one message thread per `session_id`:

```python
# Hosted on Genfleet (automatic when omitted on the platform)
memory="platform"

# Redis ([memory] extra; 24h TTL per session)
memory={"type": "redis", "connection": "redis://localhost:6379/0"}

# Custom backend implementing the Memory protocol (async load / save / clear)
memory=MyMemory()
```

- Set `max_history_turns=N` to cap how many recent turns are sent to the model while keeping full history in storage.
- `metadata["genfleet.memory"] == "off"` skips loading and saving for that turn.
- On the platform store, `agent.memory.search(subject, query)` and `agent.memory.purge(subject)` are available.

## `MCPConfig`

Connect stdio or SSE MCP servers (`pip install "genfleet-sdk[mcp]"`):

```python
# Stdio transport
{"type": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]}

# SSE transport
{"type": "sse", "url": "http://localhost:3001/sse"}
```

Optional keys: `customer_safe_tools: list[str]` and `sensitive_tools: list[str]`.

## `AuditConfig`

Structured audit logging (`console`, `file`, or `callback`):

```python
audit={"backend": "console", "agent_name": "my-agent"}
audit={"backend": "file", "file_path": "audit.jsonl"}
audit={"backend": "callback", "callback": my_handler}
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `backend` | `str` | required | `"console"`, `"file"`, or `"callback"` |
| `file_path` | `str` | `"audit.jsonl"` | Output JSONL path (file backend) |
| `callback` | `Callable` | required for callback | Sync or async `(AuditEvent) -> None` |
| `max_content_length` | `int` | `500` | Truncation limit (`0` = unlimited) |
| `events` | `list[str]` | all | Event types to emit |
| `agent_name` | `str` | `None` | Tag included in every `AuditEvent` |

Events emitted: `invocation.start`, `llm.request`, `llm.response`, `tool.call`, `tool.result`, `invocation.end`, `invocation.error`.

## `@tool`, `ToolWrapper`, and `ToolContext`

Plain functions in `tools=` are auto-wrapped; use `@tool` to set `name`, `description`, `audiences`, `sensitive`, or `holds_own_call`:

```python
from genfleet.sdk import ToolContext, tool

@tool(audiences=["operator", "customer"], sensitive=False)
def create_issue(title: str, ctx: ToolContext) -> str:
    """Create a ticket in the configured project."""
    project = ctx.config["project"]
    token = ctx.secret("api_token")
    ...
```

- Annotate `ctx: ToolContext` (or `ToolContext | None`) to receive `ctx.config`, `ctx.secret(name)` (raises `ToolSecretError`), `ctx.links` (`ToolLinks`, using `normalise_link`), and `ctx.cache` (`ToolCache`: `get`/`put`, JSON up to 256 KB, never raises).
- Return a dict with `"usage": {"credits": <float>, "units": {...}}` to report tool cost on the `tool_result` event (`TOOL_EVENT_KEY`).
- Default audience is `["operator"]` (`OPERATOR_ONLY`). Use `audiences=["operator", "customer"]` (`EVERYONE`) or `["customer"]`.

## Protocols and Schemas

- `AgentProtocol`: `async def run(self, input: AgentInput) -> AsyncIterator[AgentOutput]`
- `ToolProtocol`: `def schema(self) -> ToolSchema` and `async def call(self, tool_call: ToolCall) -> str`
- `AgentFactory`: callable returning an `AgentProtocol`
- `AgentInput`: `message`, `parts`, `history`, `metadata`
- `AgentOutput`: `content`, `parts`, `tool_calls`, `done`, `metadata`
- `Message`, `ToolCall`, `ToolSchema`, `TokenUsage`, `AuditEvent`
