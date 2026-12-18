---
title: Examples & Frameworks
description: Complete examples for OpenAI, Anthropic, Gemini, OpenRouter, Redis memory, MCP, LangChain, and CrewAI.
---

## OpenAI Agent

```bash
pip install "genfleet-sdk[openai,serve]"
```

```python
import os
from genfleet.sdk import Agent
from genfleet.sdk.serve import serve

agent = Agent(
    role="You are a helpful assistant.",
    model={"model": "openai/gpt-4o-mini", "api_key": os.environ["OPENAI_API_KEY"]},
)
serve(agent, name="openai-agent", port=8000)
```

## Anthropic Agent

```bash
pip install "genfleet-sdk[anthropic,serve]"
```

```python
import os
from genfleet.sdk import Agent
from genfleet.sdk.serve import serve

agent = Agent(
    role="You are a concise technical reviewer.",
    model={"model": "anthropic/claude-sonnet-4-6", "api_key": os.environ["ANTHROPIC_API_KEY"]},
)
serve(agent, name="anthropic-agent", port=8001)
```

## OpenRouter & OpenAI-Compatible Endpoints

```python
# Any vendor via OpenRouter ([openai] extra)
model={"model": "openrouter/google/gemini-2.5-flash", "api_key": os.environ["OPENROUTER_API_KEY"]}

# OpenAI-compatible endpoint (DeepSeek, Groq, Ollama, etc.)
model={"model": "openai/deepseek-chat", "api_key": os.environ["DEEPSEEK_API_KEY"], "base_url": "https://api.deepseek.com"}
```

## Session Memory (Redis)

```bash
pip install "genfleet-sdk[openai,memory,serve]"
```

```python
import os
from genfleet.sdk import Agent
from genfleet.sdk.serve import serve

agent = Agent(
    role="You remember earlier turns in this session.",
    model={"model": "openai/gpt-4o-mini", "api_key": os.environ["OPENAI_API_KEY"]},
    memory={"type": "redis", "connection": "redis://localhost:6379/0"},
    max_history_turns=20,
)
serve(agent, name="memory-agent", port=8002)
```

## MCP Server

```bash
pip install "genfleet-sdk[openai,mcp,serve]"
```

```python
import os
from genfleet.sdk import Agent
from genfleet.sdk.serve import serve

agent = Agent(
    role="You are a file assistant.",
    model={"model": "openai/gpt-4o-mini", "api_key": os.environ["OPENAI_API_KEY"]},
    mcps=[{
        "type": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    }],
)
serve(agent, name="mcp-agent", port=8003)
```

## Custom Frameworks via `AgentProtocol` (LangChain / CrewAI)

When a framework manages its own LLM and tool loop, implement `AgentProtocol` directly and pass it to `serve()`:

```python
import asyncio
from genfleet.sdk import AgentInput, AgentOutput
from genfleet.sdk.serve import serve

class CustomFrameworkAgent:
    async def run(self, input: AgentInput):
        # Run synchronous framework calls off the event loop:
        result = await asyncio.to_thread(self._invoke, input.message)
        yield AgentOutput(content=str(result), done=True)

    def _invoke(self, message: str) -> str:
        return f"Handled: {message}"

serve(CustomFrameworkAgent(), name="custom-agent", port=8004)
```

Note that `serve()` does not execute `tool_calls` yielded by a custom `AgentProtocol` — execute tools inside `run()` and yield the final output.
