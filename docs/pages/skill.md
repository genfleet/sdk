---
title: Agent Skill
description: Install the genfleet-sdk skill so your coding agent understands current SDK patterns.
---

Install the `genfleet-sdk` skill so your coding agent understands `Agent()`, `AgentProtocol`, `@tool`, `ToolContext`, `agent.toml`, views, triggers, connectors, hand-offs, knowledge, document search, sheets, and A2A serving:

```bash
npx skills add genfleet/sdk
```

Once installed, your coding agent will automatically load the skill whenever you work in a project that imports `genfleet.sdk` or depends on `genfleet-sdk`:

- **Build agents**: creates `Agent()` instances with tools, MCP servers, memory, skills, and workflow state using current SDK patterns.
- **Add tools & connectors**: uses `@tool` with `audiences`, `sensitive=True`, and `ToolContext` (`config`, `secret`, `links`, `cache`, `usage`).
- **Configure manifests & views**: writes valid `agent.toml` and tool `genfleet.toml` manifests, plus `genfleet.sdk.views` apps.
- **Serve & test**: wires `serve()` / `create_app()`, tests with `ScriptedModelClient`, and checks A2A requests.
