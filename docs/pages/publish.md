---
title: Publish on Genfleet (private beta)
description: From an empty directory to chatting with your own agent on the Genfleet platform.
---

From an empty directory to chatting with your own agent on the platform: install, write an agent with a tool, test it locally, push it, run it in your workspace, and chat.

:::caution[Before you start]
Get these from whoever invited you: the platform URL (`$GENFLEET_API`), read access to the `genfleet/cli` repository, and your account from the invitation. Signing up makes you the owner of your own workspace, which is all `gf agents push` needs.
:::

## 1. Install

Requires **Python 3.12+** and [uv](https://docs.astral.sh/uv/). The SDK is on PyPI; the `gf` CLI is installed from GitHub:

```bash
# the gf CLI (log in, push agents)
uv tool install git+https://github.com/genfleet/cli
gf --help

export GENFLEET_API=https://…   # the platform URL from your invitation
```

## 2. Write an agent with a tool

An agent is a directory with a Python package inside it. The manifest, `agent.toml`, sits inside the package, next to `agent.py`:

```text
hello-agent/
  pyproject.toml
  hello_agent/
    __init__.py
    agent.toml        # manifest: name, kind, entry
    agent.py          # build_agent() factory + the tool
    __main__.py       # serve it locally
  tests/
    test_agent.py
```

`hello-agent/pyproject.toml`:

```toml
[project]
name = "hello-agent"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["genfleet-sdk[openai,serve]"]

[dependency-groups]
dev = ["pytest"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["hello_agent"]
```

`hello-agent/hello_agent/agent.toml`:

```toml
[agent]
name = "hello-agent"
kind = "code"
description = "Says hello and counts words."
entry = "hello_agent.agent:build_agent"
```

`hello-agent/hello_agent/agent.py`:

```python
import os

from genfleet.sdk import Agent, tool

# `openrouter/` is the SDK's OpenRouter prefix: one key, any vendor's model.
# A `:free` model costs nothing; free ids rotate, so swap in another `:free`
# model that supports tool calling if this one stops resolving.
MODEL = "openrouter/nvidia/nemotron-3.5-lightning:free"


@tool(description="Counts the words in a piece of text.")
def count_words(text: str) -> str:
    return str(len(text.split()))


def build_agent(remote_tools=(), api_key: str | None = None) -> Agent:
    # A factory, not a module-level Agent(): the package stays importable
    # without a key, so tests can build it with a dummy one.
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("Set OPENROUTER_API_KEY (on the platform: a secret, see step 5).")
    return Agent(
        role="You are a friendly assistant. Use count_words when asked to count words.",
        model={"model": MODEL, "api_key": key},
        tools=[count_words, *remote_tools],
    )
```

`hello-agent/hello_agent/__init__.py` and `__main__.py`:

```python
# __init__.py
from .agent import build_agent

__all__ = ["build_agent"]

# __main__.py
from genfleet.sdk.serve import serve

from .agent import build_agent

if __name__ == "__main__":
    serve(build_agent(), name="hello-agent", port=8000)
```

:::note[Platform runtime packages]
On the platform your agent has the SDK (with the `openai`, `anthropic`, `gemini`, and `serve` extras) and the standard library — nothing else. The dependencies in your `pyproject.toml` are for running locally; they are not installed on the platform. Keep tools as plain Python in your package, as above.
:::

## 3. Test it locally

`hello-agent/tests/test_agent.py`:

```python
import asyncio

from genfleet.sdk import ToolCall
from hello_agent.agent import build_agent, count_words


def test_builds_without_a_real_key():
    assert build_agent(api_key="test") is not None


def test_count_words():
    call = ToolCall(id="1", name="count_words", arguments={"text": "one two three"})
    assert asyncio.run(count_words.call(call)) == "3"
```

```bash
cd hello-agent
uv sync
uv run pytest -q                       # 2 passed

export OPENROUTER_API_KEY=sk-or-v1-…   # a free OpenRouter key works
uv run python -m hello_agent           # A2A server on :8000
```

In another shell:

```bash
curl -s localhost:8000/.well-known/agent-card.json
curl -s -X POST localhost:8000 -H 'Content-Type: application/json' -H 'A2A-Version: 1.0' \
  -d '{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":{"message":{"messageId":"m1","role":"ROLE_USER","parts":[{"text":"How many words are in: the quick brown fox?"}]}}}'
```

## 4. Log in and push

`gf agents push` takes the agent directory (the one with `pyproject.toml`), finds the manifest one level in, archives the directory deterministically, and uploads it:

```bash
gf login --api "$GENFLEET_API"    # prompts for email and password
gf whoami                         # the account and workspace you are acting as

gf agents digest hello-agent      # optional: the digest, computed offline
gf agents push hello-agent        # ... stored sha256:<64 hex>
```

## 5. Run it in your workspace

In the web app, open **Secrets** and create a secret named `OPENROUTER_API_KEY`. Then create the agent referencing that secret:

```bash
gf agents create sha256:<the digest from gf agents push> \
  --name hello-agent --secret OPENROUTER_API_KEY

# or push, create, and start it in one go:
gf agents push hello-agent --create --secret OPENROUTER_API_KEY --activate
```

`--secret OPENROUTER_API_KEY` passes a reference, not your key. The platform injects the secret value when the agent starts.

:::note[Marketplace tools]
The `count_words` tool above is plain Python inside your package, so it runs immediately. A tool listed under `[tools]` in `agent.toml` (such as `"@acme/jira" = "1.x"`) is pinned when the agent is submitted to the marketplace and approved.
:::

### Ship a new version of an existing agent

Push the updated code onto the existing agent without deleting it:

```bash
gf agents push hello-agent --update   # uses the name in agent.toml; pass --name to pick another
```

The agent keeps its id, usage, channels, content, and secrets, and restarts on the new code.

## 6. Chat with it

Activate the agent (skip if you passed `--activate`), then send it a message:

```bash
gf agents activate hello-agent
gf agents chat hello-agent "How many words are in: the quick brown fox?"
```

Or open **Agents** in the web app, activate `hello-agent`, and open **Chat**.

## Troubleshooting

- **`gf agents push` or `create` returns 403**: your workspace role is *member*. Pushing and creating agents require *owner*, *admin*, or *developer*.
- **`gf agents create` prints "saved but not loaded"**: the platform could not load the package. Fix the reported error, delete the agent in the web app, and create it again.
- **Agent will not activate**: verify the secret named in `spec.env` exists and your code imports only the SDK and standard library.
- **Need help?** Report SDK bugs at [github.com/genfleet/sdk/issues](https://github.com/genfleet/sdk/issues) (public — never paste keys or private code).
