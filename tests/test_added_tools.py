"""Tools a workspace added to an installed agent. Tier 1, no network."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator

import pytest

from genfleet.sdk import (
    Agent,
    AgentInput,
    AgentOutput,
    ToolCall,
    added_tools,
    load_tools,
    tool,
)
from genfleet.sdk import agent as agent_module
from genfleet.sdk.caller import (
    CALLER_METADATA_KEY,
    OPERATOR_ONLY,
    TOOL_AUDIENCES_METADATA_KEY,
)
from genfleet.sdk.confirmations import CONFIRMATION_REQUESTS_KEY, SENSITIVE_TOOLS_KEY
from genfleet.sdk.manifest import ToolRef
from genfleet.sdk.tool_context import TOOLS_ROOT_ENV, tool_env_namespace
from genfleet.sdk.tools_loader import (
    ADDED_TOOLS_ENV,
    MountedToolResolver,
    ToolResolutionError,
)

OPERATOR = {"role": "operator", "private": True}
CUSTOMER = {"role": "customer", "private": True}
SLUG = "@acme/lookup"


@pytest.fixture(autouse=True)
def _no_leaked_modules():
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        del sys.modules[name]


@pytest.fixture
def mount(tmp_path, monkeypatch):
    """Mount tools by slug and list them as added."""

    def _mount(tools: dict[str, str], *, added: list[str] | None = None):
        for slug, body in tools.items():
            scope, _, name = slug.removeprefix("@").partition("/")
            directory = tmp_path / "tools" / scope / name
            directory.mkdir(parents=True)
            entry = name.replace("-", "_")
            (directory / "genfleet.toml").write_text(
                f'[tool]\nslug = "{slug}"\nversion = "1.0.0"\nentry = "{entry}:run"\n'
            )
            (directory / f"{entry}.py").write_text(body)
        monkeypatch.setenv(TOOLS_ROOT_ENV, str(tmp_path / "tools"))
        monkeypatch.setenv(ADDED_TOOLS_ENV, json.dumps(list(tools) if added is None else added))

    return _mount


def body(name: str, *, marks: str = "", result: str = "added") -> str:
    return (
        "from genfleet.sdk import tool, ToolContext\n"
        f"@tool(name={name!r}, description='d'{marks})\n"
        f"def run(q: str = '') -> str:\n    return {result!r}\n"
    )


class _Provider:
    """Calls ``call`` once, then answers; remembers what each request offered."""

    def __init__(self, call: str | None = None) -> None:
        self.call = call
        self.offered: list[set[str]] = []
        self.messages: list[list[dict]] = []

    async def complete(self, messages, tools) -> AsyncIterator[AgentOutput]:
        self.offered.append({t.name for t in tools})
        self.messages.append(list(messages))
        if self.call and len(self.offered) == 1:
            yield AgentOutput(tool_calls=[ToolCall(id="c1", name=self.call, arguments={"q": "x"})])
            return
        yield AgentOutput(content="ok", done=True)


def build(monkeypatch, provider: _Provider, tools=()) -> Agent:
    monkeypatch.setattr(agent_module, "provider_for", lambda *_a, **_k: provider)
    monkeypatch.setattr(agent_module, "_model_client_for", lambda *_a, **_k: provider)
    return Agent(role="r", model={"model": "fake"}, tools=list(tools))


async def run(agent: Agent, caller: dict, **metadata) -> list[AgentOutput]:
    turn = AgentInput(message="hi", metadata={CALLER_METADATA_KEY: caller, **metadata})
    return [out async for out in agent.run(turn)]


def results(provider: _Provider) -> list[str]:
    return [m["content"] for m in provider.messages[-1] if m["role"] == "tool"]


async def test_an_added_tool_reaches_the_model_and_runs(mount, monkeypatch):
    mount({SLUG: body("lookup")})
    provider = _Provider(call="lookup")

    await run(build(monkeypatch, provider), OPERATOR)

    assert provider.offered[0] == {"lookup"}
    assert results(provider) == ["added"]


async def test_customers_get_it_only_once_the_workspace_opens_it(mount, monkeypatch):
    # The author's own marking does not open it.
    mount({SLUG: body("lookup", marks=", audiences=['operator', 'customer']")})
    provider = _Provider()
    agent = build(monkeypatch, provider)

    await run(agent, CUSTOMER)
    await run(agent, CUSTOMER, **{TOOL_AUDIENCES_METADATA_KEY: {SLUG: ["operator", "customer"]}})

    assert provider.offered == [set(), {"lookup"}]


async def test_the_grace_flag_does_not_open_it_to_customers(mount, monkeypatch):
    @tool
    def own(q: str) -> str:
        """d"""
        return q

    mount({SLUG: body("lookup")})
    provider = _Provider()

    await run(build(monkeypatch, provider, [own]), {**CUSTOMER, "legacy_tools": True})

    assert provider.offered == [{"own"}]


@pytest.mark.parametrize("reslug", [False, True])
async def test_nor_when_the_agent_passes_it_in_itself(mount, monkeypatch, reslug):
    mount({SLUG: body("lookup")})
    provider = _Provider()
    passed = [t.with_slug(SLUG) if reslug else t for t in added_tools()]

    await run(build(monkeypatch, provider, passed), {**CUSTOMER, "legacy_tools": True})

    assert provider.offered == [set()]


async def test_a_customer_turn_cannot_call_it_by_name(mount, monkeypatch):
    mount({SLUG: body("lookup")})
    provider = _Provider(call="lookup")

    await run(build(monkeypatch, provider), CUSTOMER)

    assert "added" not in results(provider)


async def test_the_workspaces_approval_setting_holds_its_call(mount, monkeypatch):
    mount({SLUG: body("lookup")})
    provider = _Provider(call="lookup")

    outputs = await run(build(monkeypatch, provider), OPERATOR, **{SENSITIVE_TOOLS_KEY: {SLUG: True}})

    requests = [r for out in outputs for r in out.metadata.get(CONFIRMATION_REQUESTS_KEY, [])]
    assert [r["tool"] for r in requests] == [SLUG]
    assert results(provider) != ["added"]


async def test_the_agents_own_tool_keeps_its_name(mount, monkeypatch, caplog):
    @tool(name="lookup")
    def own(q: str) -> str:
        """d"""
        return "own"

    mount({SLUG: body("lookup")})
    provider = _Provider(call="lookup")

    await run(build(monkeypatch, provider, [own]), OPERATOR)

    assert results(provider) == ["own"]
    assert "added tool 'lookup' (@acme/lookup) skipped" in caplog.text


@pytest.mark.parametrize("name", ["search_knowledge", "skill:x"])
def test_a_reserved_name_is_left_out(mount, monkeypatch, caplog, name):
    mount({SLUG: body(name)})

    agent = build(monkeypatch, _Provider())

    assert agent._local_tools == {}
    assert "skipped" in caplog.text


async def test_an_mcp_tool_keeps_its_name(mount, monkeypatch):
    mount({SLUG: body("lookup")})
    agent = build(monkeypatch, _Provider())
    agent._mcp_configs = [{"url": "x"}]

    async def fetch(config):
        return {"lookup": {"config": config, "description": "", "parameters": {}}}

    monkeypatch.setattr(agent_module, "_fetch_mcp_tools", fetch)
    await agent._init_mcp()

    assert "lookup" in agent._mcp_tools
    assert "lookup" not in agent._local_tools


def test_a_tool_the_code_already_passed_is_not_placed_twice(mount, monkeypatch, caplog):
    mount({SLUG: body("lookup")})

    agent = build(monkeypatch, _Provider(), added_tools())

    assert set(agent._local_tools) == {"lookup"}
    assert "skipped" not in caplog.text


def test_one_broken_tool_leaves_the_others(mount, caplog):
    mount(
        {"@acme/broken": "raise RuntimeError('boom')\n", SLUG: body("lookup")},
        added=["@acme/broken", "@acme/absent", "../etc", 3, SLUG],
    )

    assert [t.slug for t in added_tools()] == [SLUG]
    for skipped in ("'@acme/broken'", "'@acme/absent'", "'../etc'", "added tool 3"):
        assert skipped in caplog.text


@pytest.mark.parametrize("listed", ["", "not json", '{"a": 1}', "null"])
def test_an_unusable_list_is_no_tools(mount, monkeypatch, listed):
    mount({SLUG: body("lookup")})
    monkeypatch.setenv(ADDED_TOOLS_ENV, listed)

    assert added_tools() == []


def test_off_the_platform_there_are_none(monkeypatch):
    monkeypatch.delenv(TOOLS_ROOT_ENV, raising=False)
    monkeypatch.setenv(ADDED_TOOLS_ENV, json.dumps([SLUG]))

    assert added_tools() == []


def test_a_plain_function_is_wrapped_with_its_slug_for_operators_only(mount):
    mount({SLUG: "def run(q: str) -> str:\n    'Looks up.'\n    return q\n"})

    [added] = added_tools()

    assert (added.slug, added.audiences) == (SLUG, OPERATOR_ONLY)


async def test_it_reads_its_own_settings(mount, monkeypatch):
    mount({SLUG: (
        "from genfleet.sdk import ToolContext, tool\n"
        "@tool(name='lookup', description='d')\n"
        "def run(ctx: ToolContext) -> str:\n    return ctx.config['site']\n"
    )})
    monkeypatch.setenv(tool_env_namespace(SLUG) + "__CONFIG", json.dumps({"site": "acme"}))

    [added] = added_tools()

    assert await added() == "acme"


def test_a_manifest_tool_is_not_marked_as_added(mount, tmp_path, monkeypatch):
    mount({SLUG: body("lookup", marks=", audiences=['operator', 'customer']")})
    (tmp_path / "agent.toml").write_text(f'[agent]\nname = "a"\n\n[tools]\n"{SLUG}" = "*"\n')

    agent = build(monkeypatch, _Provider(), load_tools(tmp_path))

    assert agent._added_tools == set()
    assert agent._local_tools["lookup"].audiences != OPERATOR_ONLY


def test_two_slugs_with_one_module_name_never_share_code(mount):
    mount({"@a/b_c": body("one"), "@a-b/c": body("two")})
    resolver = MountedToolResolver(os.environ[TOOLS_ROOT_ENV])

    resolver.resolve(ToolRef(slug="@a/b_c"))
    with pytest.raises(ToolResolutionError, match="already uses the module name"):
        resolver.resolve(ToolRef(slug="@a-b/c"))
