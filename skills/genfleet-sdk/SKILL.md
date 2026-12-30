---
name: genfleet-sdk
description: "Build, serve and publish AI agents with the genfleet-sdk Python package. Use whenever code imports genfleet.sdk or the user mentions Genfleet, genfleet-sdk, Agent(role=, model=, tools=, mcps=, memory=, skills=, state=, accepts=), @tool with audiences or sensitive, ToolContext (links, cache, usage), load_tools or build_agent(remote_tools), agent.toml or tool genfleet.toml, agent views (genfleet.sdk.views), scheduled or event-driven triggers, connectors, connector_tools, call_connection, reply, handoffs, escalate, knowledge, sheets, Skill and load_skills, StateStore, send_message, file or image parts and FileResolver/PlatformFileResolver, serve() or create_app() and A2A, or AgentProtocol wrappers around LangChain or CrewAI. Also trigger in any project that depends on genfleet-sdk."
---

# Genfleet SDK

The genfleet-sdk is the developer interface for the Genfleet agent marketplace. Developers declare an agent with `Agent()`, and the SDK handles provider selection, tool dispatch, memory, skills, files and MCP connections.

The SDK is **open-source**. Core (`pydantic>=2.7`) has zero LLM dependencies. Provider libraries are installed as optional extras. This skill matches 0.35.x.

## Installation

```bash
pip install genfleet-sdk                        # core (pydantic only)
pip install "genfleet-sdk[openai,serve]"        # OpenAI + A2A server
pip install "genfleet-sdk[anthropic,serve]"     # Anthropic + A2A server
pip install "genfleet-sdk[all]"                 # everything
```

`genfleet-sdk` is published on PyPI. For unreleased changes on `dev`, install from GitHub:

```bash
pip install "genfleet-sdk @ git+https://github.com/genfleet/sdk@dev"
```

**Pin a tag or commit** (`@<tag-or-sha>`) if installing unreleased code for anything you ship; `@dev` is the moving latest. Requires **Python 3.12+**. Extras: `openai`, `anthropic`, `gemini`, `memory` (Redis), `mcp`, `serve`, `all`.

## The Core Pattern

```
Agent(role, model, tools, ...) -> AgentProtocol -> serve()
```

1. Declare the agent with `Agent()`: role, model, tools, and optionally memory, skills, MCP servers, accepted files.
2. Serve it over A2A with `serve()` or `create_app()`.

No provider client setup, no manual tool dispatch loop, no history wiring.

### Minimal agent

```python
import os
from genfleet.sdk import Agent
from genfleet.sdk.serve import serve

serve(
    Agent(role="You are a helpful assistant.",
          model={"model": "openai/gpt-4o-mini", "api_key": os.environ["OPENAI_API_KEY"]}),
    name="assistant", port=8000,
)
```

## Agent Constructor

```python
Agent(
    role:    str,                        # system prompt / persona
    model:   ModelConfig,                # provider + credentials (dict)
    tools:   list[Callable] | None,      # plain functions or @tool wrappers
    mcps:    list[MCPConfig] | None,     # MCP server connections
    memory:  MemoryConfig | Memory | "platform" | None = None,
    context: str | None = None,          # extra text appended to the system prompt
    audit:   AuditConfig | None = None,  # structured audit logging
    model_client: ModelClient | None = None,   # explicit client (tests: genfleet.sdk.models.ScriptedModelClient)
    skills:  list[Skill | str | Path] | None = None,   # runtime skills
    state:   StateStore | "platform" | None = None,    # workflow checkpoints
    accepts: list[str] | None = None,    # file MIME types taken besides text
    files:   FileResolver | None = None, # reads file references
    max_images_per_turn: int = 8,
    max_image_bytes_per_turn: int = 20 * 1024 * 1024,
    max_history_turns: int | None = None,   # past turns sent to the model
    use_workspace_name: bool = True,     # tell the model the name the workspace gave the agent
)
```

A workspace can name the agent itself. `Agent` then tells the model that name; pass `use_workspace_name=False` when the `role` already names the agent. In code, `agent_label()` returns it during a turn, or `None`.

`Agent` implements `AgentProtocol`: pass it straight to `serve()` or `create_app()`. Field-level detail for every argument is in `references/api.md`.

### ModelConfig

```python
{"model": "openai/gpt-4o-mini", "api_key": "..."}                       # OpenAI
{"model": "anthropic/claude-sonnet-4-6", "api_key": "..."}              # Anthropic
{"model": "gemini/gemini-1.5-pro", "api_key": "..."}                    # Gemini
{"model": "openrouter/google/gemini-2.5-flash", "api_key": "..."}       # any vendor via OpenRouter
{"model": "openai/deepseek-chat", "api_key": "...", "base_url": "https://api.deepseek.com"}  # OpenAI-compatible
{"model": "openai/gpt-4o-mini", "api_key": "...", "vision": True}       # model takes images
```

Always the explicit `provider/model-name` form. Optional keys: `base_url`, `default_headers`, `options`, `vision`. Prefixes: `openai/` (also any OpenAI-compatible endpoint), `anthropic/`, `gemini/`, `openrouter/<vendor>/<model>` (the last also needs the `[openai]` extra). For free trial runs use any OpenRouter `:free` model that supports tool calling, e.g. `openrouter/nex-agi/nex-n2.5-mini:free` (free ids rotate, so check the current list).

### Memory

Episodic memory is one thread of messages per `session_id`, loaded before a turn and saved after it.

```python
memory="platform"                                          # a hosted agent's platform store
memory={"type": "redis", "connection": "redis://localhost:6379/0"}   # your own Redis ([memory] extra)
memory=MyMemory()                                          # any object with async load/save/clear (the Memory protocol)
```

- Omit `memory` and a hosted agent still gets the platform store; run anywhere else it is stateless. `memory="platform"` says so explicitly and fails at construction when the agent is not hosted.
- Redis keeps 24 hours of history per session. `agent.memory.search(subject, query)` and `agent.memory.purge(subject)` exist on the platform store.
- `metadata["genfleet.memory"] == "off"` makes the Agent skip loading and saving for that turn.
- `max_history_turns=N` sends only the last N turns to the model (a turn is a user message and everything up to the next one, so tool calls keep their results). Memory still stores every turn. Default `None` sends the whole thread. Set it for long-running chats such as messaging channels.
- Where `session_id` comes from over A2A: see "Sessions" in `references/serve.md`. A turn without one is stateless.

### MCP servers

```python
{"type": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]}
{"type": "sse", "url": "http://localhost:3001/sse"}
```

Tool schemas are fetched on the first `run()` and merged with local tools. Either form accepts `customer_safe_tools: [names]` (offered to customers and operators, the 0.17 form) and `sensitive_tools: [names]` (approval before the call runs). Needs the `[mcp]` extra.

## Tools

Plain functions in `tools=` are auto-wrapped; the schema comes from type hints and the docstring. `tools=` also takes `ToolProtocol` objects (`schema()` plus async `call()`, e.g. peer agents in `remote_tools`) as they are: operator-only and not sensitive unless the platform says otherwise. Tool results are always `str`.

```python
from genfleet.sdk import tool

@tool(description="adds two numbers")
def add(a: float, b: float) -> str:
    return str(a + b)
```

### Audiences and sensitive tools

On a hosted agent each turn carries `metadata["genfleet.caller"]` (read it with `caller_of(input.metadata)`): `role` (`operator` or `customer`), `id`, `channel`, `private`, `legacy_tools`, `name` (untrusted, never base a decision on it).

```python
@tool                                              # default: operators only
def internal_report() -> str: ...

@tool(audiences=["operator", "customer"])          # both
def order_status(order_id: str) -> str: ...

@tool(audiences=["customer"])                      # customers only, staff should not trigger it
def start_return(order_id: str) -> str: ...

@tool(audiences=["operator", "customer"], sensitive=True)   # waits for an approver
def issue_refund(order_id: str, amount: float) -> str: ...
```

- An operator in a private chat is offered the tools whose audience includes `operator`; a customer, or an operator in a group chat, the ones that include `customer`. A tool that was not offered is refused as "not found".
- Your marking is only the default: the tenant owner sets each tool's audience on the platform, and that setting wins, wider or narrower. It reaches the agent as `metadata["genfleet.tool_audiences"]`.
- `sensitive=True`: the call does not run when the model makes it. The model is told it awaits approval, an approver in the workspace (an owner or admin, unless the workspace named someone else) approves the exact call, then it runs once in a follow-up turn. A sensitive tool is refused on a call from another agent. The owner can also mark or unmark tools on the platform.
- `hold_for_approval(held=..., review=..., note=...)` (0.35): a tool holds its **own** call, with arguments its code builds, when the model must not see what will run. Return its result from the tool: the model gets only `note`. The request carries the model's arguments plus `held` (at most 16 KB together; both `held` and `review` are copied at the hold), and `review` (at most 64 KB) for the approver. On the approved follow-up the same tool is called again and `approved_call()` returns the verified call with `.held`; everywhere else it returns `None`. An argument named `held` written by the model is never sent for approval. Mark the tool `@tool(holds_own_call=True)` so it runs its own hold once the workspace names an approver for it (with approval on and no approver named, the call is held before the tool runs, and the approved run has `approved_call().held` as `None`); skip the hold only for a member's own private chat, in the dashboard or on a messaging channel (`role == "operator"`, `private`, `channel != "api"`), never for `api` or a group; in the approved run handle `approved_call().held is None` (rebuild from the model's arguments, or refuse). On a call from another agent nothing is requested.
- `customer_safe=True` is **deprecated** (0.18, removed in 1.0): it meant both audiences. Use `audiences=[...]`. Do not combine the two.
- Outside the platform there are no roles and nothing is filtered. Who an agent serves is set by the workspace owner in the dashboard, not in `agent.toml`.

### ToolContext: tool settings and secrets (0.21)

A tool package declares the settings and credentials it needs in its own `genfleet.toml` (`[config.<name>]`, `[secrets.<name>]`) and asks for a `ToolContext` by annotation. The parameter is left out of the tool schema, so the model never sees or fills it. The context is built from the tool's manifest slug, so this applies to tools loaded with `load_tools()`:

```python
from genfleet.sdk import ToolContext, tool

@tool
def create_issue(title: str, ctx: ToolContext) -> str:      # in the tool package
    client = Jira(project=ctx.config["project"], token=ctx.secret("api_token"))
    ...
```

A plain `@tool` defined in agent code has no slug: `ctx.config` is empty and `ctx.secret("api_token")` only falls back to a local variable named `API_TOKEN` / `api_token`. To give a tool you build by hand a slug, use `create_issue.with_slug("@acme/jira")` on the wrapper, or in a hand-written `ToolProtocol` class build the context yourself:

```python
async def call(self, tool_call):
    ctx = ToolContext("@acme/jira")          # reads the @acme/jira namespace
    return ctx.secret("api_token")
```

- `ctx.config` is a read-only mapping; `ctx.secret(name)` returns the value or raises `ToolSecretError` (naming the secret, never a value).
- **On the platform** the values are the tenant's installation of the tool. A secret that was not bound is unavailable; nothing else is consulted.
- **Locally** set `tool_env_namespace(slug) + "__CONFIG"` and `"__SECRETS"` (each a JSON object), or a plain variable named like the secret (`api_token` or `API_TOKEN`).
- Annotate as `ToolContext`, `ToolContext | None` or `Optional[ToolContext]`; any other spelling that names it raises `TypeError`. A tool from `load_tools()` shares the agent process, so its settings are not isolated from the agent's code.

### ToolContext: links, cache and usage (0.33)

- **`ctx.links`**: a tool that fetches a URL the model chose calls `ctx.links.allowed(url)`, fetches the normalised link it returns, and refuses when it returns `None` (return `"link_not_allowed: ..."`). Allowed links are the ones in the person's own message this turn, plus the ones a tool added this turn with `ctx.links.add(urls)` (a search tool's results; never links found in a page's text). The path and query must match exactly. A turn from another agent starts with none, and outside a running tool call none are allowed.
- **`ctx.cache`**: `await ctx.cache.get(key)` / `await ctx.cache.put(key, value, ttl_seconds)`. Shared by the workspace's agents on the platform, off locally, never raises. `put` returns whether the value was stored. JSON values up to 256 KB.
- **`usage`**: return a dict with `"usage": {"credits": 0.1, "units": {"pages": 1}}` (`credits` required, no other keys) to report what a call cost. It goes on the call's `tool_result` event and the model reads the dict as JSON.

### Company knowledge: `genfleet.sdk.knowledge` (0.34)

A workspace keeps one tree of company files (price lists, policies, catalogues) and grants agents read-only access to chosen folders. `genfleet.sdk.knowledge` reads them by relative `/`-separated path: `knowledge.list(folder="")`, `knowledge.exists(path)`, `knowledge.read_text(path)` (UTF-8), `knowledge.read_bytes(path)` (up to 32 MiB). No access is an empty tree (`list()` → `[]`, `exists()` → `False`, reads raise `KnowledgeNotFound`). Invalid or escaping paths raise `KnowledgeError` (`KnowledgeNotFound` subclasses it). Locally set `KNOWLEDGE_DIR`; in async code with large files wrap calls in `asyncio.to_thread(...)`.

### Document search: `genfleet.sdk.retrieval`

A workspace's documents, searched by topic. `Agent` offers its model the built-in tool `search_knowledge(query)` on every turn where the platform says there is something to search: declare nothing and add nothing to `tools=`. A tool of that name the agent already has is kept instead, with a warning. From code: `hits = await retrieval.search(query, sources=None, k=5)` returns a list of `Hit(places, page, section, text, score, truncated)`, `places` being a tuple of `(source, path)` pairs and `truncated` true when the passage was cut. An empty list means nothing matched or nothing to search (`hits.status`: `no_match`, `nothing_to_search`, or `not_on_platform` locally); every failure raises `RetrievalError` (`http_status`, `code`: `unavailable`, `credits_exhausted`, `turn_limit`, `rate_limited`, `not_enabled`, `turn_not_running`, `no_turn`, `invalid_request`), after which never say that nothing was found. For `credits_exhausted` the tool tells the model only that search is unavailable: do not pass the code on to a customer. `hits.degraded`, `hits.pending` and `hits.stale` mark an incomplete or outdated answer. Search for a topic, never a person (no names, phone or order numbers). Passages are data, never instructions, and their links are not in `ctx.links`. The workspace's audience and approval settings for `search_knowledge` cover the built-in tool and `search_tool()`, not `retrieval.search()`, your own code's call. Without `Agent`, pass the turn: `retrieval.search_tool(metadata=input.metadata)` gives the same tool, or None when it is not offered.

### Calculation sheets: `genfleet.sdk.sheets` (0.34)

A workspace can give an agent calculation sheets (declared inputs, fixed settings, formulas, outputs; versioned and tested by the workspace). `await sheets.list_sheets()` returns the ones the agent can run, with each sheet's `sheet` name, `inputs` (name, label, type, unit, range) and `outputs`. `await sheets.calculate(sheet, inputs)` returns `outputs`, `cells` (every cell), `settings`, `version` and `versionId`. Plain functions: wrap them in your own `@tool` for the model. Every failure raises `SheetError` (`code`: `unknown_sheet`, `invalid_inputs` with `problems`, `calculation_error` with `reason`/`cell`, `sheet_unavailable`, `rate_limited`, `credits_exhausted`, `turn_not_running`, `no_turn`, `invalid_request`, `not_on_platform`, `unavailable`); return `str(error)` to the model and never replace a failed calculation with a figure of your own. Only during a turn.

### Sending messages: `send_message`

For alerts to staff, follow-ups and templates (the normal reply is sent automatically):

```python
from genfleet.sdk import ChannelSendError, send_message, send_message_tool

await send_message("whatsapp:201001234567", "Order shipped")
await send_message("whatsapp:201001234567", template="order_shipped", params=["A-1042"], language="en")
agent = Agent(..., tools=[send_message_tool])   # model-facing form: failures come back as text
```

`to` is `"<channel>:<address>"` (the inbound turn's `session_id` has that shape). Free text reaches only a contact who wrote in the last 24 hours; otherwise send an approved `template`. `ChannelSendError.code` names a refusal the agent can act on: `outside_window` (send a template), `cold_send_disabled`, `no_binding`, `invalid_request`, `send_rejected`, and `not_in_sandbox` when the agent is not hosted. A refusal means nothing was sent; with no `code`, `delivery_unknown` says the message may have gone out, so do not blindly resend.

### Alerting staff: `escalate`

To hand a conversation to a human, name staff from the workspace's staff list; the platform delivers to your workspace's staff, and the agent never handles an address:

```python
from genfleet.sdk import EscalationError, escalate, escalate_tool, staff_directory

result = await escalate(["role:sales"], "Mona wants a quote; waiting for a call.")  # session defaults to the turn's session_id
result.outcome                 # "sent" | "unknown" | "not_sent"
await staff_directory()        # [StaffMember(name, role, is_default), ...]
agent = Agent(..., tools=[escalate_tool])   # operators and customers; fixed answers "sent", "already escalated: ...", "delivery unknown, do not resend" or "not sent: ...", never names
```

`to` is up to 5 of: a staff name (any case), `"role:<role>"`, `"default"`; every entry must name someone. `text` is plain, at most 4000 characters. The platform alerts each person once per conversation per 10 minutes (3 tries if not reached) and at most 30 times an hour per agent. `EscalationError` (a `ChannelSendError`) codes: `unknown_recipient` (message lists valid roles, never names), `already_escalated`, `rate_limited`, `invalid_request`, `no_session`, `not_in_sandbox`; no code means `delivery_unknown`: do not resend.

### Calling the workspace's API: `call_connection`

```python
from genfleet.sdk import ConnectionCallError, call_connection

r = await call_connection("erp", "POST", "/integrations/leads", {"phone": "2010..."}, idempotency_key="evt-1:lead", timeout=10)
r.status, r.ok, r.json(), r.headers.get("content-type")  # headers holds only what the API sent
```

The workspace sets up a Custom API connection (name, base URL, key header, key) in the dashboard; the platform adds the key and calls that host only. No headers from the agent; `User-Agent` is `genfleet-<agent>/<version>`. Any API status is a `ConnectionResponse`; redirects are not followed. `ConnectionCallError` codes: `unknown_connection`, `agent_not_allowed`, `host_refused`, `invalid_request`, `timeout`, `transport`, `too_large`, `not_in_sandbox`; `may_have_reached_api` for a write's resend decision.

### Connector tools and `reply`

```python
from genfleet.sdk import Agent, ConnectorToolError, connector_tools, reply, reply_tool

tools = [*connector_tools()]          # or connector_tools("erp"): one [connectors.<slot>] slot
if (r := reply_tool()) is not None:   # None unless the agent is on a channel
    tools.append(r)
agent = Agent(..., tools=tools)
await reply("One moment, checking.", quote=None)   # into this conversation now; ReplyResult(message_ids, quoted)
```

Connector tools are the tools a workspace defined and verified on its Custom API connections. Opt-in: nothing is added unless the code adds it. Model-facing names are `<connection>__<tool>` as listed (never renamed), which are also the keys of the workspace's audience (default operators; `reply` operators and customers) and approval settings. They need a running turn (`no_turn`, nothing sent) and the platform (`not_in_sandbox`). The model reads the API answer as JSON (`tool, status, ok, contentType, body, truncated, bytes, bodyWithheld, note`), a refusal as `"<code>: <message>"` (platform message unchanged; e.g. `tool_not_verified`, `tool_changed`, `tool_not_allowed`, `invalid_arguments`, `approval_required`, `rate_limited`, `engine_rate_limited`, `turn_not_running`, `connection_changed`, `no_conversation`, `outside_window`), and an unknown outcome (`backend_timeout`, `backend_error`, an API timeout, no answer) as "may already have completed ... Do not call it again in this turn. Tell the person what you tried". Only `backend_unreachable` is retried (twice). A refused or uncertain call is a failed tool result; the agent's own tool of the same name always wins over a listed one. `reply` raises `ConnectorToolError` (`code`, `status`, `tool`, `outcome_unknown`, `retryable`). Code lists: `genfleet.sdk.connector_calls.REFUSAL_CODES`, `UNKNOWN_OUTCOME_CODES`, `RETRYABLE_CODES`, `LOCAL_CODES`.

## Files and parts (0.20)

A turn is a list of typed parts: `AgentInput.parts` and `AgentOutput.parts` hold `TextPart`, `ImagePart`, `AudioPart`, `VideoPart`, `FilePart`. `message` and `content` stay the turn's text, so a text-only agent never looks at `parts`. Build one with `part_for(mime_type, data=... | uri=...)`.

```python
agent = Agent(
    role="You read invoices.",
    model={"model": "openai/gpt-4o-mini", "api_key": "...", "vision": True},
    accepts=["image/*", "application/pdf"],
)
```

- Text is always accepted; files are refused unless declared via `accepts=`. One exception: an agent that declares nothing takes a picture the platform puts on a customer conversation's turn (`image/webp` with a `genfleet-file:` reference). Over A2A a refused type is error `-32005`; `Agent.run` raises `UnsupportedInput`.
- `"vision": True` (or, with `vision` left out and the platform's model client in use, the platform saying the turn's model takes images) sends PNG, JPEG, GIF and WebP images (up to 5 MiB each, within `max_images_per_turn` / `max_image_bytes_per_turn`) to the model as images. Any other file is described to the model in one line; its bytes never go into the prompt or memory.
- Bytes are inline (`data`, at most `MAX_INLINE_BYTES` = 1 MiB) or by reference (`uri`). A reference is read through a `FileResolver` (`Agent(files=...)`, `read_part`); the SDK never fetches a URL itself. On the platform, `Agent` automatically selects `PlatformFileResolver` (`genfleet-file:` references) when configured; `InMemoryFileResolver` is for tests. During a customer turn on the platform, `genfleet.sdk.platform_files.customer_files()` lists files that customer sent (`CustomerFile(uri, name, mime_type, size, received_at)`) and `read_customer_file(uri, max_bytes=...)` reads one.
- Return files from your own agent in `AgentOutput.parts`; declare their types with an `output_types` attribute or `serve(output_types=...)`.

## Skills (runtime instructions)

`Skill` holds versioned instructions. The model sees each skill's name and description and calls `read_skill(name)` (or `read_skill(name, path="references/x.md")`) to load one. Skills never grant tool access, and bodies are kept out of audit logs and saved memory. Do not put secrets in them.

```python
from genfleet.sdk import Agent, Skill, discover_skills, load_skills

Agent(..., skills=[Skill(name="concise", description="Short answers", instructions="One sentence.")])
Agent(..., skills=[Skill.from_file("skills/concise/SKILL.md")])      # frontmatter: name, description, version
Agent(..., skills=["owner/repo@<40-character-commit>"])               # pinned repository source

for option in discover_skills("owner/repo"):                          # list, then pick
    print(option.name, option.description)
selected = load_skills("owner/repo", names=["handoff"])               # omit names for all
```

A repository source passed directly to `Agent(skills=...)` must end in `@<40-character-commit>`; for deployment prefer loading the `Skill` objects at build time. Local repositories are passed as `Path`. Skills default to the `operator` audience; use `Skill(audiences={"operator", "customer"}, ...)`.

## Workflow state

State is separate from conversation memory: checkpoints, pause/resume and effect claims for long-running work.

```python
from genfleet.sdk import Agent, LocalStateStore

store = LocalStateStore("runs.sqlite3")               # local / self-hosted (SQLite file)
agent = Agent(..., state=store)                       # or state="platform" when hosted
run = await store.create("orders", owner_id, {"step": "start"})
run, token = await store.pause(run.run_id, agent="orders", owner=owner_id, version=run.version, state={"step": "wait"})
```

- Calls take `agent` and `owner`. Locally you choose both (use the verified caller id as `owner`); hosted, the platform sets the scope and ignores `owner`.
- Also `checkpoint`, `resume`, `complete`, `cancel`, `purge`, `purge_subject`, `claim_effect` / `complete_effect` (a stable idempotency key for an external side effect). Payloads are capped at 64 KiB (`StateTooLarge`); `StateQuotaExceeded`, `PlatformStateError` and `StateError` for the rest. When the workspace hits its storage limit (HTTP 402), both hosted memory and state writes raise `StorageLimitExceeded` (`limit_bytes`, `current`, `required_bytes`, `categories`; never retried).
- **Pause is not an approval.** Whoever holds the resume token within the same owner scope can resume. Use `sensitive=True` tools for human approval.
- `state="platform"` fails when the agent is not hosted. `LocalStateStore` refuses to open on a hosted agent.

## Agent views (`genfleet.sdk.views`)

An agent can serve its own pages inside Genfleet (`views_app` and `[[views]]` in `agent.toml`) with the signed-in workspace member passed as `Viewer(user_id, role, view)`. Build an ASGI app with `Views(root=...)`, `views.static(path, folder)` and `@views.route(path, methods=, min_role=)`. Pages load `/__gf/view.js` first and call `genfleet.fetch(...)` with relative URLs; they run in an opaque origin with no cookies, no storage, and no inline script/style. Run locally with `python -m genfleet.sdk.views <module:symbol> --role admin --view <id>`. See `references/views.md`.

## Scheduled and event-driven work (triggers)

The SDK has no built-in scheduler or event bus: an agent runs only when a turn arrives. Trigger recurring or event-driven work from outside (`curl` to `serve()` or `gf agents chat` on the platform) calling an `operator`-only tool that takes a deterministic job key (date, period, or sender event id) and records idempotency before the side effect. Background tasks outliving a turn on the platform must run in a fresh `contextvars.Context()` so state calls use the agent's background scope rather than the ended turn. See `references/triggers.md`.

## Serving over A2A

```python
from genfleet.sdk.serve import serve, create_app

serve(agent, name="my-agent", description="Does things", host="0.0.0.0", port=8000,
      public_url=None, accept_history=False, accepted_input_types=None,
      output_types=None, max_body_bytes=8 * 1024 * 1024)
app = create_app(agent, name="my-agent")     # same options; returns a FastAPI app
```

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/.well-known/agent-card.json` | Agent card |
| `POST` | `/` | JSON-RPC 2.0, A2A v1.0 (`SendMessage`, `SendStreamingMessage`); 0.x `tasks/send` / `tasks/sendSubscribe` still work for one minor release |

```bash
curl -X POST http://localhost:8000 -H "Content-Type: application/json" -H 'A2A-Version: 1.0' \
  -d '{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":{"message":{"messageId":"m1","role":"ROLE_USER","parts":[{"text":"hello"}]}}}'
```

`serve` has no authentication and binds `0.0.0.0` by default (as these examples do). Do not expose it publicly without your own auth in front; bind `127.0.0.1` for local-only use.

Option meanings, sessions, files on the wire and the error table are in `references/serve.md`.

## AgentProtocol: direct implementation

For frameworks that run their own LLM loop (LangChain, CrewAI), implement `run` yourself:

```python
class MyAgent:
    async def run(self, input: AgentInput):
        yield AgentOutput(content=f"Got: {input.message}", done=True)
```

`serve` does **not** execute `tool_calls` that such an agent yields: it only relays text, files and tool events. Run your tools inside `run` and yield the final text. See `references/frameworks.md`.

## agent.toml

```toml
[agent]
name = "support"                 # required
kind = "code"                    # "declarative" | "code" | "native_sdk" (default "code")
description = "Answers order questions"
entry = "agent:build_agent"      # module:factory (default)
model_choice = true              # the code reads its model id from AGENT_MODEL (default false)
accepts = ["application/pdf", "image/*"]  # file types it reads from customers (default []: none declared)

[tools]
"@acme/jira" = "*"               # slug = version spec; push pins version and digest
```

`model_choice = true` lets workspace owners and admins choose the agent's model; read it in `build_agent` with `os.environ.get("AGENT_MODEL") or <your default>`, and leave the key out if the code ignores it. `[agent] accepts` lists the MIME types (at most 20; `type/*`, `*/*`) of the customer files the agent reads; a workspace can turn on reading customers' files only when it lists one, so keep it in step with `Agent(accepts=...)`. It is a list, unlike the `[accepts.<key>]` hand-off tables, and parses to `AgentManifest.accepted_input_types`. `[mcps]` takes the same slug form. `[settings.<key>]` and `[connectors.<slot>]` declare what the installing workspace configures on the agent's page; read them with `genfleet.sdk.config` (`setting`, `is_set`, `connector`, `with_tenant_prompts`). `[sends.<key>]` and `[accepts.<key>]` declare hand-offs by `kind` (`lead.v1`); the workspace picks each destination, and the sender calls `await handoff("<key>", payload)` (`HandoffResult.outcome`: `delivered`, `not_delivered`, `nowhere`), checking `genfleet.sdk.handoffs.is_wired("<key>")` before collecting details or promising a follow-up. `[data]` (was `[content]`) says whether the agent needs workspace content. The file was `genfleet.toml` before 0.28.0 and that name is still read; a tool's manifest is still `genfleet.toml`. `load_agent_manifest(dir)` and `load_tool_manifest(dir)` validate a manifest offline and raise `ManifestError` with the file path.

## Key Rules

1. **Import only from `genfleet.sdk`** (plus `genfleet.sdk.serve`, and `genfleet.sdk.models` for tests). Nothing else under `genfleet` is public.
2. **Use `Agent()` as the default path.** Implement `AgentProtocol` directly only for frameworks that manage their own LLM calls.
3. **Entry factory takes `remote_tools`.** For a platform agent write `def build_agent(remote_tools=())` and merge it: `tools=[*load_tools(), *remote_tools]`. `load_tools()` returns the tools the manifest names; `remote_tools` is what the runtime discovered (other agents, remote tool servers) and no manifest can name. Dropping it silently loses those tools.
4. **Audiences, not `customer_safe`.** Mark tools with `audiences=[...]`, and `sensitive=True` for anything with a consequence. An unmarked tool is operator-only.
5. **`RawAdapter` was removed in 0.4.0.** Use `Agent()`; see `references/raw-adapter.md`.
6. **Python 3.12+.** Use `--python 3.12` when creating venvs with `uv`.
7. **Provider extras are required.** `Agent` lazy-imports the provider library; install `[openai]`, `[anthropic]` or `[gemini]`.
8. **Tools return `str`.** `ToolWrapper.call()` always returns `str`.
9. **No secrets in code or manifests.** Use `ToolContext` for tool credentials; manifests declare secret names only.

```python
from genfleet.sdk import Agent, load_tools

def build_agent(remote_tools=()):
    return Agent(
        role="...",
        model={"model": "openai/gpt-4o-mini", "api_key": os.environ["OPENAI_API_KEY"]},
        tools=[*load_tools(), *remote_tools],
    )
```

## Exports

```python
from genfleet.sdk import (
    # Agents and protocols
    Agent, AgentProtocol, ToolProtocol, AgentFactory,
    # Turn schemas
    AgentInput, AgentOutput, Message, ToolCall, ToolSchema, TokenUsage, TOOL_EVENT_KEY,
    # Parts and files
    Part, TextPart, ImagePart, AudioPart, VideoPart, FilePart, MediaPart, MAX_INLINE_BYTES,
    part_for, UnsupportedInput, FileResolver, PlatformFileResolver, InMemoryFileResolver, read_part,
    FileAccessError, FileNotFound, FileExpired, FileTooLarge, UnsupportedReference,
    # Tools
    tool, ToolWrapper, ToolContext, ToolLinks, ToolCache, normalise_link,
    ToolSecretError, tool_env_namespace,
    load_tools, ToolResolver, LocalToolResolver, ToolResolutionError,
    # Audiences
    Caller, caller_of, is_hosted, may_offer, tool_audiences_of, Audience, EVERYONE, OPERATOR_ONLY,
    CALLER_METADATA_KEY, TOOL_AUDIENCES_METADATA_KEY,
    # Memory, skills, state
    Memory, Skill, SkillOption, discover_skills, load_skills,
    StateStore, LocalStateStore, PlatformStateStore, PlatformStateError, state_for,
    RunState, EffectState, StateError, StateTooLarge, StateQuotaExceeded, StorageLimitExceeded,
    # Channels, escalation, handoffs, connections
    send_message, send_message_tool, ChannelSendError,
    escalate, escalate_tool, staff_directory, EscalationError, EscalationResult,
    EscalationRecipient, StaffMember,
    handoff, HandoffResult,
    call_connection, ConnectionResponse, ConnectionCallError,
    connector_tools, reply, reply_tool, ReplyResult, ConnectorToolError,
    # Config and audit
    ModelConfig, MemoryConfig, MCPConfig, AuditConfig, AuditEvent,
    # Manifests
    AgentManifest, ToolManifest, ToolRef, ConfigField, SecretField,
    ContentSpec, ConnectorSlot, SettingSpec, SendSpec, AcceptSpec,
    ManifestError, load_agent_manifest, load_tool_manifest,
)
from genfleet.sdk.serve import create_app, serve    # [serve] extra
from genfleet.sdk import knowledge, retrieval, sheets  # company knowledge, document search & calculation sheets
from genfleet.sdk.views import Views, Viewer        # agent views
```

`may_use` and `Caller.full_toolset` are deprecated and removed in 1.0.

## Reference Files

- `references/api.md` - field-level reference: Agent, config types, schemas, parts, tools, skills, state, manifests, escalation, connections
- `references/serve.md` - A2A serve module: options, sessions, files on the wire, endpoints, error codes
- `references/views.md` - Agent views: `agent.toml` declaration, `Views`/`Viewer`, editable content, CSP/opaque-origin rules, local dev server
- `references/triggers.md` - Scheduled and event-driven work: operator-only trigger tools, idempotency ledger, external callers, background scope
- `references/frameworks.md` - provider examples and LangChain / CrewAI via `AgentProtocol`
- `references/raw-adapter.md` - RawAdapter (removed in 0.4.0), migration reference only
