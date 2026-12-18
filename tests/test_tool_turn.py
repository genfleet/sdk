"""A turn's allowed links and a tool call's reported usage (`tool_turn`)."""

from __future__ import annotations

import json

import pytest

from genfleet.sdk import Agent, AgentInput, ToolContext, tool
from genfleet.sdk.models import ScriptedModelClient, Step
from genfleet.sdk.schemas import TOOL_EVENT_KEY
from genfleet.sdk.tool_turn import MAX_TURN_LINKS, ToolLinks, ToolTurn, links_in, normalise_link, usage_of


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://Example.COM", "https://example.com/"),
        ("HTTPS://example.com:443/a", "https://example.com/a"),
        ("http://example.com:80/a#part", "http://example.com/a"),
        ("https://example.com:8443/a", "https://example.com:8443/a"),
        ("https://example.com./a", "https://example.com/a"),
        # The path and query are the link: never folded, sorted or trimmed.
        ("https://example.com/A/b/?x=1&a=2", "https://example.com/A/b/?x=1&a=2"),
        ("https://example.com/a%2fb", "https://example.com/a%2Fb"),
        ("https://example.com/مقال?س=١", "https://example.com/%D9%85%D9%82%D8%A7%D9%84?%D8%B3=%D9%A1"),
        ("https://مثال.مصر/", "https://xn--mgbh0fb.xn--wgbh1c/"),
        ("https://[2001:DB8::1]/a", "https://[2001:db8::1]/a"),
    ],
)
def test_a_link_has_one_form(url, expected):
    assert normalise_link(url) == expected
    assert normalise_link(expected) == expected


@pytest.mark.parametrize(
    "url",
    [
        "", "example.com", "ftp://example.com/", "file:///etc/passwd", "javascript:alert(1)",
        "https://", "https://user@example.com/", "https://user:pw@example.com/",
        "https://example.com:port/", "https://example.com/" + "a" * 2048, None, 7,
        # Read differently by different parsers.
        "https://a.exa\tmple/pa\tth", "https://example.com/a\nb", "https://example.com/a b",
        "https://example.com\\@evil.example/", "https://example.com/\x00", "https://example.com/\u200e",
        # Names the IDNA codec folds into another site's name.
        "https://faß.de/preise", "https://στος.gr/",
    ],
)
def test_what_is_not_a_web_link(url):
    assert normalise_link(url) is None


def test_links_are_found_in_a_message():
    text = (
        "اقرأ https://example.com/مقال، ثم (https://example.com/b). "
        "See <https://example.com/c?x=1>, https://en.wikipedia.org/wiki/Cairo_(disambiguation) "
        "and ftp://example.com/no or example.com/no."
    )
    assert links_in(text) == {
        "https://example.com/%D9%85%D9%82%D8%A7%D9%84",
        "https://example.com/b",
        "https://example.com/c?x=1",
        "https://en.wikipedia.org/wiki/Cairo_(disambiguation)",
    }
    assert links_in(None) == set()


def test_an_allowed_link_does_not_allow_another_path_or_query():
    turn = ToolTurn()
    turn.add_links(["https://example.com/"])
    links = ToolLinks(turn)
    assert links.allows("https://EXAMPLE.com") and links.allows("https://example.com/#top")
    assert not links.allows("https://example.com/?q=secret")
    assert not links.allows("https://example.com/other")
    assert not links.allows("http://example.com/")
    assert not links.allows("https://example.com.evil.example/")


def test_allowed_returns_the_link_to_fetch():
    turn = ToolTurn()
    turn.add_links(["https://example.com/a?b=1"])
    links = ToolLinks(turn)
    assert links.allowed("HTTPS://Example.com:443/a?b=1#x") == "https://example.com/a?b=1"
    assert links.allowed("https://example.com/a?b=2") is None
    assert links.allowed("https://fass.de/") is None


def test_a_folded_name_is_not_the_site_the_person_named():
    turn = ToolTurn()
    turn.add_links(["https://fass.de/preise", "https://στοσ.gr/"])
    links = ToolLinks(turn)
    assert not links.allows("https://faß.de/preise")
    assert not links.allows("https://στος.gr/")
    assert links.allows("https://στοσ.gr/")


def test_outside_a_turn_nothing_is_allowed():
    links = ToolLinks(None)
    links.add(["https://example.com/"])
    assert not links.allows("https://example.com/")
    assert not ToolContext("@acme/reader").links.allows("https://example.com/")


def test_a_turn_keeps_a_bounded_number_of_links():
    turn = ToolTurn()
    turn.add_links(f"https://example.com/{n}" for n in range(MAX_TURN_LINKS + 50))
    assert len(turn.links) == MAX_TURN_LINKS


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ({"credits": 0.1, "units": {"pages": 1}}, {"credits": 0.1, "units": {"pages": 1}}),
        ({"credits": 0}, {"credits": 0, "units": {}}),
        ({"units": {"pages": 2}}, None),                       # credits is required
        ({"prompt_tokens": 12}, None),                         # another meaning of "usage"
        ({"credits": 1, "prompt_tokens": 12}, None),
        ({"credits": -1}, None),
        ({"credits": float("nan")}, None),
        ({"credits": float("inf")}, None),
        ({"credits": "1"}, None),
        ({"credits": True}, None),
        ({"credits": 1, "units": {"pages": -1}}, None),
        ({"credits": 1, "units": {"": 1}}, None),
        ({"credits": 1, "units": {str(n): 1 for n in range(9)}}, None),
        ({"credits": 1, "units": ["pages"]}, None),
        ("0.1", None),
        (None, None),
    ],
)
def test_usage_is_checked(reported, expected):
    assert usage_of(reported) == expected


# --- through Agent.run --------------------------------------------------


@tool(audiences=["operator", "customer"])
def read(url: str, ctx: ToolContext) -> dict | str:
    """Read a page."""
    if not ctx.links.allows(url):
        return "link_not_allowed: ask the person for the link"
    return {"text": "صفحة", "usage": {"credits": 0.1, "units": {"pages": 1}}}


@tool(audiences=["operator", "customer"])
def search(query: str, ctx: ToolContext) -> str:
    """Search the web."""
    ctx.links.add(["https://found.example/result"])
    return "1. https://found.example/result"


async def _run(steps, message, metadata=None):
    client = ScriptedModelClient([*steps, "done"])
    agent = Agent(role="r", model={"model": "test"}, model_client=client, tools=[read, search])
    events = []
    async for chunk in agent.run(AgentInput(message=message, metadata=metadata or {})):
        event = (chunk.metadata or {}).get(TOOL_EVENT_KEY)
        if event and event["type"] == "tool_result":
            events.append(event)
    return events


def _call(name, **arguments):
    return Step(tool_calls=[{"name": name, "arguments": arguments}])


async def test_a_link_from_the_persons_message_is_read_and_its_usage_reported():
    events = await _run([_call("read", url="https://example.com/a")], "Summarise https://example.com/a.")
    assert json.loads(events[0]["output"])["text"] == "صفحة"
    assert events[0]["usage"] == {"credits": 0.1, "units": {"pages": 1}}


async def test_a_link_the_model_made_up_is_refused_and_reports_no_usage():
    events = await _run(
        [_call("read", url="https://example.com/a?leak=secret")], "Summarise https://example.com/a"
    )
    assert events[0]["output"].startswith("link_not_allowed")
    assert "usage" not in events[0]


async def test_a_link_a_tool_returned_this_turn_is_allowed_and_usage_belongs_to_its_call():
    events = await _run(
        [_call("search", query="x"), _call("read", url="https://found.example/result")], "find it"
    )
    assert "usage" not in events[0]
    assert events[1]["usage"]["units"] == {"pages": 1}


async def _results(agent, message, metadata=None):
    return [
        event
        async for chunk in agent.run(AgentInput(message=message, metadata=metadata or {}))
        if (event := (chunk.metadata or {}).get(TOOL_EVENT_KEY)) and event["type"] == "tool_result"
    ]


async def test_links_do_not_carry_to_the_next_turn_of_the_same_agent():
    client = ScriptedModelClient([
        _call("search", query="x"), "done",
        _call("read", url="https://found.example/result"), _call("read", url="https://example.com/a"), "done",
    ])
    agent = Agent(role="r", model={"model": "test"}, model_client=client, tools=[read, search])
    await _results(agent, "find it, then https://example.com/a")
    events = await _results(agent, "read it")
    assert [e["output"].split(":")[0] for e in events] == ["link_not_allowed", "link_not_allowed"]


async def test_usage_does_not_carry_to_the_next_call():
    events = await _run(
        [_call("read", url="https://example.com/a"), _call("read", url="https://example.com/nope"),
         _call("search", query="x")],
        "Read https://example.com/a",
    )
    assert "usage" in events[0] and "usage" not in events[1] and "usage" not in events[2]


async def test_two_turns_running_at_once_keep_their_own_links():
    import asyncio

    gate = asyncio.Event()

    @tool
    async def slow_read(url: str, ctx: ToolContext) -> str:
        """Read, slowly."""
        await gate.wait()
        return "read" if ctx.links.allows(url) else "link_not_allowed: no"

    # One agent for both turns: its turns must not share their links.
    read_one = _call("slow_read", url="https://one.example/")
    client = ScriptedModelClient([read_one, read_one, "done", "done"])
    agent = Agent(role="r", model={"model": "test"}, model_client=client, tools=[slow_read])

    first = asyncio.create_task(_results(agent, "see https://one.example/"))
    second = asyncio.create_task(_results(agent, "see https://two.example/"))
    await asyncio.sleep(0.05)
    gate.set()
    assert (await first)[0]["output"] == "read"
    assert (await second)[0]["output"].startswith("link_not_allowed")


async def test_a_dict_whose_usage_means_something_else_is_unchanged():
    @tool
    def tokens() -> dict:
        """Tokens."""
        return {"answer": "hi", "usage": {"prompt_tokens": 12}}

    assert await tokens() == "{'answer': 'hi', 'usage': {'prompt_tokens': 12}}"


async def test_another_agents_message_allows_no_links():
    events = await _run(
        [_call("read", url="https://example.com/a")],
        "Read https://example.com/a",
        {"genfleet.peer_turn": True},
    )
    assert events[0]["output"].startswith("link_not_allowed")


async def test_a_result_with_unusable_usage_is_still_returned():
    @tool
    def odd() -> dict:
        """Odd."""
        return {"ok": 1, "usage": {"credits": -5}}

    client = ScriptedModelClient([_call("odd"), "done"])
    agent = Agent(role="r", model={"model": "test"}, model_client=client, tools=[odd])
    events = [
        e for c in [c async for c in agent.run(AgentInput(message="go"))]
        if (e := (c.metadata or {}).get(TOOL_EVENT_KEY)) and e["type"] == "tool_result"
    ]
    assert "'ok': 1" in events[0]["output"] and "usage" not in events[0]


async def test_a_result_without_usage_is_unchanged():
    @tool
    def plain() -> dict:
        """Plain."""
        return {"a": 1}

    assert await plain() == "{'a': 1}"


def test_a_direction_mark_after_a_link_is_not_part_of_it():
    assert links_in("شوف https://example.com/a\u200f من فضلك") == {"https://example.com/a"}
    assert links_in("\u202bhttps://example.com/b\u202c") == {"https://example.com/b"}
