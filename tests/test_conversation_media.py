"""A picture a customer sent, on the turn of an agent whose code says nothing about files or images."""

from __future__ import annotations

import base64
import importlib
import json
from importlib.metadata import EntryPoint
from types import SimpleNamespace

import pytest

from genfleet.sdk import MODEL_VISION_METADATA_KEY, Agent, AgentInput, UnsupportedInput, part_for, tool
from genfleet.sdk import models as models_mod
from genfleet.sdk.files import FileNotFound
from genfleet.sdk.models import FakeModelClient, ScriptedModelClient, Step, is_unsupported_capability
from genfleet.sdk.parts import refused_types

WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "
B64 = base64.b64encode(WEBP).decode()
REF = "genfleet-file:0b1e6a52-6f1c-4b8e-9d0e-6f5f1a2b3c4d"
STAMP = {MODEL_VISION_METADATA_KEY: True}
LINE = "[Attached image: type=image/webp]"
PHOTO = {"url": REF, "mediaType": "image/webp"}


class Files:
    """Stands in for the platform's resolver: holds the one picture."""

    def __init__(self) -> None:
        self.reads: list[str] = []

    def handles(self, uri: str) -> bool:
        return uri.startswith("genfleet-file:")

    async def read(self, uri, *, max_bytes, metadata):
        self.reads.append(uri)
        if uri != REF:
            raise FileNotFound()
        return WEBP


class CodedError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__("the model said no")
        self.code = code


class NestedError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__("the model said no")
        self.error = CodedError(code)


def _has_image(messages: list[dict]) -> bool:
    return any(
        isinstance(m["content"], list) and any(b["type"] == "image_url" for b in m["content"]) for m in messages
    )


class Blind(ScriptedModelClient):
    """A model that refuses a call with images, or every call when ``always``; else answers by script."""

    def __init__(self, steps, *, error: Exception | None = None, after: str = "", always: bool = False) -> None:
        super().__init__(steps)
        self.error = error or CodedError("unsupported_capability")
        self.after = after
        self.always = always
        self.asked: list[list[dict]] = []

    async def complete(self, messages, tools, stream=True):
        from genfleet.sdk import AgentOutput

        self.asked.append(list(messages))
        if self.always or _has_image(messages):
            if self.after:
                yield AgentOutput(content=self.after)
            raise self.error
        async for out in super().complete(messages, tools, stream):
            yield out


_installed = SimpleNamespace(client=None)


def _factory(config):
    """The entry point of the installed client: active for a plain model id."""
    return None if "/" in config["model"] else _installed.client


def _agent(client, *, model: dict | None = None, **kwargs) -> Agent:
    """An agent built where ``client`` is the installed model client."""
    kwargs.setdefault("files", Files())
    entry = EntryPoint(name="installed", value=f"{__name__}:_factory", group=models_mod.ENTRY_POINT_GROUP)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_installed, "client", client)
        patch.setattr(models_mod, "_entry_points", lambda: [entry])
        return Agent(role="r", model=model or {"model": "catalog-model"}, **kwargs)


def _photo_turn(message: str = "what is it?", **metadata) -> AgentInput:
    return AgentInput(message=message, parts=[part_for("image/webp", uri=REF)], metadata={**STAMP, **metadata})


async def _outputs(agent: Agent, turn: AgentInput) -> list:
    return [o async for o in agent.run(turn)]


def _text(outputs: list) -> str:
    return "".join(o.content or "" for o in outputs)


# -- what an agent with no declared types takes ---------------------------


REFUSED = {
    "inline": part_for("image/webp", data=WEBP),
    "inline-and-reference": part_for("image/webp", data=WEBP, uri=REF),
    "https": part_for("image/webp", uri="https://example.com/a.webp"),
    "data-url": part_for("image/webp", uri="data:image/webp;base64," + B64),
    "other-scheme": part_for("image/webp", uri="mem://a"),
    "look-alike-scheme": part_for("image/webp", uri="genfleet-files:a"),
    "png": part_for("image/png", uri=REF),
    "svg": part_for("image/svg+xml", uri=REF),
    "pdf": part_for("application/pdf", uri=REF),
    "audio": part_for("audio/ogg", uri=REF),
}


def test_a_platform_picture_is_taken_when_nothing_is_declared() -> None:
    assert refused_types([part_for("image/webp", uri=REF)], ()) == []


@pytest.mark.parametrize("part", REFUSED.values(), ids=REFUSED.keys())
async def test_everything_else_is_still_refused(part) -> None:
    client = FakeModelClient(["ok"])
    with pytest.raises(UnsupportedInput, match=part.mime_type.replace("+", r"\+")):
        await _outputs(_agent(client), AgentInput(parts=[part], metadata=STAMP))
    assert client.calls == []


async def test_one_refused_part_refuses_the_turn() -> None:
    with pytest.raises(UnsupportedInput):
        await _outputs(_agent(FakeModelClient(["ok"])), AgentInput(
            parts=[part_for("image/webp", uri=REF), REFUSED["inline"]], metadata=STAMP,
        ))


@pytest.mark.parametrize("declared", [["application/pdf"], ["image/png", "image/jpeg"]])
async def test_declared_types_still_narrow(declared: list[str]) -> None:
    client = FakeModelClient(["ok"])
    with pytest.raises(UnsupportedInput):
        await _outputs(_agent(client, accepts=declared), _photo_turn())
    assert client.calls == []


# -- the same over ``serve`` ----------------------------------------------


def _post(agent: Agent, method: str, parts: list[dict], *, types: list[str] | None = None, **params) -> dict:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from genfleet.sdk.serve import create_app

    app = create_app(agent, accepted_input_types=types)
    return TestClient(app).post("/", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": {
        "message": {"messageId": "m", "role": "ROLE_USER", "parts": parts}, "metadata": STAMP, **params,
    }}).json()


def test_a_plain_agent_answers_about_a_photo_on_a_vision_model() -> None:
    """No ``accepts`` and no ``vision`` in the agent's code: the platform's turn alone is enough."""

    class Sees(FakeModelClient):
        async def complete(self, messages, tools, stream=True):
            self._replies = ["A red door."] if _has_image(messages) else ["What photo?"]
            async for out in super().complete(messages, tools, stream):
                yield out

    client, files = Sees([]), Files()
    body = _post(_agent(client, files=files), "SendMessage", [{"text": "[customer sent an image]"}, PHOTO])
    assert body["result"]["task"]["artifacts"][0]["parts"] == [{"text": "A red door."}]
    assert files.reads == [REF]
    assert client.calls[0][-1]["content"] == [
        {"type": "text", "text": f"[customer sent an image]\n{LINE}"},
        {"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{B64}"}},
    ]


def test_the_older_methods_take_it_too() -> None:
    client = FakeModelClient(["ok"])
    body = _post(_agent(client), "tasks/send", [
        {"type": "text", "text": "see"}, {"type": "file", "file": {"uri": REF, "mimeType": "image/webp"}},
    ])
    assert body["result"]["artifacts"] == [{"parts": [{"type": "text", "text": "ok"}]}]
    assert _has_image(client.calls[0])


@pytest.mark.parametrize("part", [
    {"raw": B64, "mediaType": "image/webp"},
    {"raw": B64, "url": REF, "mediaType": "image/webp"},
    {"url": "https://example.com/a.webp", "mediaType": "image/webp"},
    {"url": REF, "mediaType": "application/pdf"},
    {"type": "file", "file": {"bytes": B64, "mimeType": "image/webp"}},
], ids=["inline", "inline-and-reference", "https", "pdf", "older-inline"])
@pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage", "tasks/send"])
def test_serve_still_refuses_everything_else(method: str, part: dict) -> None:
    client = FakeModelClient(["ok"])
    assert _post(_agent(client), method, [part])["error"]["code"] == -32005
    assert client.calls == []


def test_serve_keeps_a_declared_agents_narrowing() -> None:
    client = FakeModelClient(["ok"])
    error = _post(_agent(client, accepts=["application/pdf"]), "SendMessage", [PHOTO])["error"]
    assert error["code"] == -32005
    assert error["data"] == {"unsupported": ["image/webp"], "accepted": ["text/plain", "application/pdf"]}
    assert client.calls == []


@pytest.mark.parametrize("part", [PHOTO, {"type": "file", "file": {"uri": REF, "mimeType": "image/webp"}}], ids=["v1", "older"])
@pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage", "tasks/send"])
def test_an_app_that_asks_for_no_types_is_text_only(method: str, part: dict) -> None:
    client = FakeModelClient(["ok"])
    assert _post(_agent(client), method, [part], types=[])["error"]["code"] == -32005
    assert client.calls == []


def test_an_empty_list_on_the_agent_is_nothing_declared() -> None:
    assert "result" in _post(_agent(FakeModelClient(["ok"]), accepts=[]), "SendMessage", [PHOTO])


# -- when the image goes to the model -------------------------------------


@pytest.mark.parametrize(("config", "stamp", "sent"), [
    (None, True, True),
    (True, None, True),
    (True, False, True),
    (None, None, False),
    (None, False, False),
    # The agent's own ``False`` wins over the turn.
    (False, True, False),
    # Only the platform's ``True`` counts.
    (None, "true", False),
    (None, 1, False),
])
async def test_the_model_config_or_the_turn_says_the_model_takes_images(config, stamp, sent) -> None:
    client, files = FakeModelClient(["ok"]), Files()
    model = {"model": "catalog-model", **({} if config is None else {"vision": config})}
    agent = _agent(client, model=model, files=files)
    metadata = {} if stamp is None else {MODEL_VISION_METADATA_KEY: stamp}
    await _outputs(agent, AgentInput(message="see", parts=[part_for("image/webp", uri=REF)], metadata=metadata))
    assert _has_image(client.calls[0]) is sent
    assert files.reads == ([REF] if sent else [])
    if not sent:
        assert client.calls[0][-1]["content"] == f"see\n{LINE}"


@pytest.mark.parametrize("vision", [None, True])
async def test_a_client_the_code_passed_is_not_the_platforms(vision) -> None:
    client = FakeModelClient(["ok"])
    model = {"model": "catalog-model", **({} if vision is None else {"vision": vision})}
    await _outputs(Agent(role="r", model=model, model_client=client, files=Files()), _photo_turn())
    assert _has_image(client.calls[0]) is bool(vision)


def _sse(*events: dict, named: bool = False) -> str:
    return "".join((f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events)


OPENAI_REPLY = _sse(
    {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]},
    {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
) + "data: [DONE]\n\n"
ANTHROPIC_REPLY = _sse(
    {"type": "message_start", "message": {"id": "1", "type": "message", "role": "assistant", "model": "m", "content": [],
                                          "stop_reason": None, "stop_sequence": None,
                                          "usage": {"input_tokens": 1, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
    named=True,
)
GEMINI_REPLY = _sse({"candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}]})


def _http_of(provider: str):
    """The HTTP library the provider's package uses: a newer `anthropic` is on `httpx2`, and refuses an `httpx` client."""
    if provider != "anthropic":
        return pytest.importorskip("httpx")
    base = pytest.importorskip("anthropic").DefaultAsyncHttpxClient.__mro__[1]
    return importlib.import_module(base.__module__.partition(".")[0])


def _direct_agent(provider: str, answer, patch: pytest.MonkeyPatch, vision: bool | None) -> Agent:
    """An agent on a real direct adapter whose HTTP requests ``answer`` takes."""
    http = _http_of(provider)
    client = http.AsyncClient(transport=http.MockTransport(answer))

    names = {"openai": "gpt-4o-mini", "anthropic": "claude-sonnet-4-6", "gemini": "gemini-2.5-flash",
             "openrouter": "google/gemini-2.5-flash"}
    if provider == "anthropic":
        anthropic = pytest.importorskip("anthropic")
        real = anthropic.AsyncAnthropic
        patch.setattr(anthropic, "AsyncAnthropic", lambda **k: real(**k, max_retries=0, http_client=client))
    elif provider == "gemini":
        genai = pytest.importorskip("google.genai")
        real = genai.Client
        options = genai.types.HttpOptions(httpx_async_client=client)
        patch.setattr(genai, "Client", lambda **k: real(**k, http_options=options))
    else:
        openai = pytest.importorskip("openai")
        from genfleet.sdk.providers import openai as adapter

        patch.setattr(adapter, "AsyncOpenAI", lambda **k: openai.AsyncOpenAI(
            **k, max_retries=0, http_client=client))
    model = {"model": f"{provider}/{names[provider]}", "api_key": "k", **({} if vision is None else {"vision": vision})}
    # The platform's client is installed too, and leaves a provider's model alone.
    return _agent(FakeModelClient([]), model=model)


@pytest.mark.parametrize("vision", [None, False, True])
@pytest.mark.parametrize(("provider", "reply", "host"), [
    ("openai", OPENAI_REPLY, "api.openai.com"),
    ("openrouter", OPENAI_REPLY, "openrouter.ai"),
    ("anthropic", ANTHROPIC_REPLY, "api.anthropic.com"),
    ("gemini", GEMINI_REPLY, "generativelanguage.googleapis.com"),
], ids=["openai", "openrouter", "anthropic", "gemini"])
async def test_a_direct_provider_ignores_what_the_turn_says(monkeypatch, provider, reply, host, vision) -> None:
    http = _http_of(provider)
    for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(name, raising=False)
    sent: list = []

    def answer(request):
        sent.append(request)
        return http.Response(200, headers={"content-type": "text/event-stream"}, text=reply)

    outputs = await _outputs(_direct_agent(provider, answer, monkeypatch, vision), _photo_turn())
    assert _text(outputs) == "ok"
    assert [r.url.host for r in sent] == [host]
    body = sent[0].content.decode()
    # The bytes, in either base64 alphabet, not only the shape of the block.
    assert (B64 in body or base64.urlsafe_b64encode(WEBP).decode() in body) is bool(vision)
    assert LINE in body


async def test_a_direct_providers_own_image_error_is_not_repeated(monkeypatch) -> None:
    import httpx

    sent: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(400, json={"error": {"message": "no images", "code": "invalid_image"}})

    with pytest.raises(Exception, match="no images"):
        await _outputs(_direct_agent("openai", refuse, monkeypatch, True), _photo_turn())
    assert len(sent) == 1


# -- a model that turns out not to take images ----------------------------


@pytest.mark.parametrize("error", [CodedError, NestedError])
async def test_the_call_is_repeated_once_without_the_images(error) -> None:
    client = Blind(["Tell me what is on it."], error=error("unsupported_capability"))
    outputs = await _outputs(_agent(client), _photo_turn())
    assert [o.content for o in outputs if o.content] == ["Tell me what is on it."]
    assert outputs[-1].done and sum(o.done for o in outputs) == 1
    assert [_has_image(m) for m in client.asked] == [True, False]
    assert client.asked[1][-1] == {"role": "user", "content": f"what is it?\n{LINE}"}


async def test_the_repeat_never_says_an_image_was_shown() -> None:
    client = Blind(["ok"])
    photo = part_for("image/webp", uri=REF)
    await _outputs(_agent(client), AgentInput(message="see", parts=[photo, photo], metadata=STAMP))
    assert "shown once" in str(client.asked[0])
    assert client.asked[1][-1]["content"] == f"see\n{LINE}\n{LINE}"


async def test_memory_keeps_one_answer_and_no_image() -> None:
    saved: dict[str, list] = {}

    class Memory:
        async def load(self, session_id):
            return []

        async def save(self, session_id, history):
            saved[session_id] = history

        async def clear(self, session_id):
            pass

    await _outputs(_agent(Blind(["A door."]), memory=Memory()), _photo_turn(session_id="s"))
    assert [(m.role, m.content) for m in saved["s"]] == [("user", f"what is it?\n{LINE}"), ("assistant", "A door.")]


@pytest.mark.parametrize("always", [False, True])
async def test_the_audit_log_closes_the_refused_call(always: bool) -> None:
    events: list = []
    audit = {"backend": "callback", "callback": events.append}
    agent = _agent(Blind(["A door."], always=always), audit=audit)
    if always:
        with pytest.raises(CodedError):
            await _outputs(agent, _photo_turn())
    else:
        await _outputs(agent, _photo_turn())
    # A call that ends the turn is closed by `invocation.error`, as before.
    last = [("invocation.error", "error")] if always else [("llm.response", "ok"), ("invocation.end", "ok")]
    assert [(e.event_type, e.status) for e in events] == [
        ("invocation.start", "ok"), ("llm.request", "ok"), ("llm.response", "error"), ("llm.request", "ok"), *last,
    ]
    refused = events[2]
    assert (refused.data["error_type"], refused.data["message"]) == ("CodedError", "the model said no")
    assert refused.invocation_id == events[1].invocation_id and refused.latency_ms is not None


async def test_a_second_refusal_ends_the_turn() -> None:
    client = Blind([], always=True)
    with pytest.raises(CodedError):
        await _outputs(_agent(client), _photo_turn())
    assert len(client.asked) == 2


async def test_only_that_error_is_repeated() -> None:
    client = Blind([], error=CodedError("upstream_error"))
    with pytest.raises(CodedError):
        await _outputs(_agent(client), _photo_turn())
    assert len(client.asked) == 1


async def test_a_call_without_images_is_not_repeated() -> None:
    client = Blind([], always=True)
    with pytest.raises(CodedError):
        await _outputs(_agent(client), AgentInput(message="hi", metadata=STAMP))
    assert len(client.asked) == 1


async def test_nothing_is_repeated_once_text_has_arrived() -> None:
    client = Blind([], after="It is ")
    agent, seen = _agent(client), []
    with pytest.raises(CodedError):
        async for out in agent.run(_photo_turn()):
            seen.append(out.content)
    assert seen == ["It is "]
    assert len(client.asked) == 1


async def test_tools_run_once_and_later_calls_carry_no_images() -> None:
    ran: list[str] = []

    @tool
    async def look_up(name: str) -> str:
        """Look a thing up."""
        ran.append(name)
        return "found"

    client = Blind([Step(tool_calls=[{"name": "look_up", "arguments": {"name": "door"}}]), "It is a door."])
    outputs = await _outputs(_agent(client, tools=[look_up]), _photo_turn())
    assert ran == ["door"]
    assert _text(outputs) == "It is a door."
    assert [o.metadata["tool_event"]["type"] for o in outputs if "tool_event" in o.metadata] == ["tool_call", "tool_result"]
    assert [_has_image(m) for m in client.asked] == [True, False, False]


async def test_a_refusal_after_a_tool_round_repeats_only_that_call() -> None:
    ran: list[str] = []

    @tool
    async def look_up(name: str) -> str:
        """Look a thing up."""
        ran.append(name)
        return "found"

    class Changes(ScriptedModelClient):
        asked: list[bool] = []

        async def complete(self, messages, tools, stream=True):
            self.asked = [*self.asked, _has_image(messages)]
            if len(self.asked) > 1 and self.asked[-1]:
                raise CodedError("unsupported_capability")
            async for out in super().complete(messages, tools, stream):
                yield out

    client = Changes([Step(tool_calls=[{"name": "look_up", "arguments": {"name": "door"}}]), "It is a door."])
    outputs = await _outputs(_agent(client, tools=[look_up]), _photo_turn())
    assert (ran, _text(outputs), client.asked) == (["door"], "It is a door.", [True, True, False])


def test_the_repeat_streams_the_answer_once() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from genfleet.sdk.serve import create_app

    client = Blind(["Which door?"])
    text = TestClient(create_app(_agent(client))).post("/", json={
        "jsonrpc": "2.0", "id": 1, "method": "SendStreamingMessage",
        "params": {"message": {"messageId": "m", "role": "ROLE_USER", "parts": [PHOTO]}, "metadata": STAMP},
    }).text
    events = [json.loads(line[6:])["result"] for line in text.splitlines() if line.startswith("data: ")]
    assert [e["artifactUpdate"]["artifact"]["parts"] for e in events if "artifactUpdate" in e] == [[{"text": "Which door?"}]]
    assert events[-1]["statusUpdate"]["status"]["state"] == "TASK_STATE_COMPLETED"


def test_the_error_is_read_from_its_code_not_its_text() -> None:
    assert not is_unsupported_capability(RuntimeError("unsupported_capability: this model does not take images"))
    assert not is_unsupported_capability(CodedError("context_length_exceeded"))


def test_the_openai_client_error_carries_the_code() -> None:
    openai = pytest.importorskip("openai")
    import httpx

    response = httpx.Response(400, request=httpx.Request("POST", "https://example.com/v1/chat/completions"))
    body = {"message": "this model does not take images", "code": "unsupported_capability"}
    assert is_unsupported_capability(openai.BadRequestError("400", response=response, body=body))
