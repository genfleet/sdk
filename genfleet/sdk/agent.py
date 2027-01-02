from __future__ import annotations

import base64
import hashlib
import inspect
import json
import logging
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator, Literal, NamedTuple

from .audit import Auditor, audit_for
from .audit.schemas import AuditConfig
from .memory import memory_for
from .state_store import StateStore, state_for

#: ``AgentInput.metadata`` key the platform sets per turn: ``"off"`` means the
#: Agent neither loads nor writes its session memory for that turn.
MEMORY_METADATA_KEY = "genfleet.memory"

#: ``AgentInput.metadata`` key the platform sets per turn: ``True`` when the
#: platform's model for this agent takes images. ``Agent`` reads it only when
#: its code leaves ``vision`` unset and its model calls go through the model
#: client installed on the platform. The platform removes a caller's own
#: value. Under a ``serve`` you host yourself request metadata passes through,
#: so there a caller can set it: it only decides whether an image the turn was
#: already allowed to carry is sent as an image or described, never what is
#: admitted.
MODEL_VISION_METADATA_KEY = "genfleet.model_vision"
from .memory.base import AppendableMemory, Memory, WindowedMemory
from .memory.window import load_recent, recent_turns
from . import turn as _turn
from .models import ModelClient, discover_model_client, is_unsupported_capability
from .providers import provider_for
from .providers.base import DirectProvider
from .schemas import (
    TOOL_EVENT_KEY,
    AgentInput,
    AgentOutput,
    MCPConfig,
    MemoryConfig,
    Message,
    ModelConfig,
    TokenUsage,
    ToolCall,
    ToolSchema,
)
from .caller import (
    Audience,
    Caller,
    EVERYONE,
    OPERATOR_ONLY,
    caller_of,
    effective_audiences,
    marked,
    slug_key,
    may_offer,
    tool_audiences_of,
)
from .confirmations import (
    _APPROVAL_UNAVAILABLE_NOTE,
    _APPROVAL_UNVERIFIED_NOTE,
    _PEER_REFUSAL,
    _PENDING_RESULT,
    _RESERVED_ARGUMENT,
    HELD_ARGUMENT,
    _call_scope,
    _CallScope,
    APPROVED_CALL_RESULT_KEY,
    CONFIRMATION_REQUESTS_KEY,
    ApprovedCallResult,
    _approved_call_note,
    _claim_approved_call,
    _is_peer_turn,
    _is_sensitive,
    _designated_tools_of,
    _sensitive_flags_of,
)
from .files import FileAccessError, FileResolver, read_part
from .platform_files import PlatformFileResolver
from .parts import ImagePart, UnsupportedInput, looks_like, media_of, mime_patterns, refused_types
from .connector_calls import ConnectorTool
from .retrieval import SEARCH_TOOL_NAME, SearchTool, _tool_answer, search_offered
from .tool_turn import ToolTurn, links_in
from .tool_turn import _current as _tool_turn_var
from ._text_calls import could_be_tool_call_text, tool_calls_in_text
from .protocol import ToolProtocol
from .tool import ToolWrapper, wrap_tool
from .tools_loader import added_tools
from .skills import Skill, load_skills, pinned_revision
from .storage_limit import StorageLimitExceeded

log = logging.getLogger("genfleet.sdk.agent")
SKILL_TOOL_NAME = "read_skill"
SKILL_MEMORY_MARKER = "[skill body omitted; call read_skill again to use it]"
#: What the audit log has instead of a document search's query and passages.
NOT_RECORDED = "[not recorded]"

#: What one turn may take in memory, in the bytes its text takes in the request:
#: its tool results together, and its other messages together. A turn is saved
#: in one request and the platform refuses one over 32 KB; what is left over is
#: for tool-call arguments and the request's own fields, which are not cut.
MEMORY_TOOL_RESULT_BUDGET = 20 * 1024
MEMORY_TEXT_BUDGET = 8 * 1024
#: Ends a text that was cut to fit, so a later turn's model knows it is partial.
MEMORY_CUT_MARKER = "\n[cut for memory: first {kept} of {total} characters kept]"
#: The marker when there is no room for the full one.
MEMORY_SHORT_CUT_MARKER = "[cut]"


def _encoded_size(text: str) -> int:
    """The bytes ``text`` takes inside a JSON request (quotes not counted)."""
    return len(json.dumps(text)) - 2


def _cut_to(text: str, allowance: int) -> str:
    """``text`` cut to at most ``allowance`` encoded bytes, marker included."""
    for marker in (MEMORY_CUT_MARKER, MEMORY_SHORT_CUT_MARKER):
        room = allowance - _encoded_size(marker.format(kept=len(text), total=len(text)))
        if room < 0:
            continue
        kept = text
        while kept and _encoded_size(kept) > room:
            kept = kept[: min(len(kept) - 1, len(kept) * room // _encoded_size(kept))]
        return kept + marker.format(kept=len(kept), total=len(text))
    return ""


def fit_texts(texts: list[str], budget: int) -> list[str]:
    """``texts`` as they are saved to memory: unchanged when together they fit
    ``budget`` encoded bytes, else the largest are cut (ending with
    `MEMORY_CUT_MARKER`) so that together they do. A small text is never cut
    to make room for a large one, and a cut text is never longer than it was."""
    sizes = [_encoded_size(text) for text in texts]
    if sum(sizes) <= budget:
        return list(texts)
    fitted = list(texts)
    remaining, left = budget, len(texts)
    for index in sorted(range(len(texts)), key=sizes.__getitem__):
        share = remaining // left
        if sizes[index] > share:
            fitted[index] = _cut_to(texts[index], share)
        remaining -= min(sizes[index], share)
        left -= 1
    return fitted

#: Image types sent to a vision model as images; every provider takes these.
MODEL_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
#: The largest image sent to a model (Anthropic's per-image limit). A larger
#: one is described to the model instead.
MAX_MODEL_IMAGE_BYTES = 5 * 1024 * 1024
#: Default limits on the images one turn sends to a model (``Agent`` args).
DEFAULT_MAX_IMAGES_PER_TURN = 8
DEFAULT_MAX_IMAGE_BYTES_PER_TURN = 20 * 1024 * 1024


def _is_tool_object(obj: object) -> bool:
    """Whether ``obj`` is an instance that already implements ToolProtocol:
    a callable ``schema()`` and a coroutine ``call()``. A class is not one."""
    if isinstance(obj, type):
        return False
    return callable(getattr(obj, "schema", None)) and inspect.iscoroutinefunction(getattr(obj, "call", None))


def _as_tool(entry: Callable | ToolProtocol) -> tuple[ToolProtocol, str]:
    """A ``tools=`` entry as the tool the agent holds, and its name.

    A function (plain or ``@tool``) becomes a `ToolWrapper`; an object that
    already implements `ToolProtocol` (``schema()`` and an async ``call()``,
    such as a peer agent in ``remote_tools``) is held as it is.
    """
    if isinstance(entry, ToolWrapper):
        return entry, entry.schema().name
    if _is_tool_object(entry):
        schema = entry.schema()
        if not isinstance(schema, ToolSchema):
            raise TypeError(f"{entry!r}.schema() must return a ToolSchema, got {schema!r}")
        return entry, schema.name
    if isinstance(entry, type) and issubclass(entry, ToolProtocol):
        raise TypeError(f"tools entries take a ToolProtocol instance, not the class {entry.__name__}")
    if callable(entry):
        wrapper = wrap_tool(entry)
        return wrapper, wrapper.schema().name
    raise TypeError(
        "tools entries must be functions, @tool functions or ToolProtocol objects "
        f"(schema() and async call()), got {entry!r}"
    )


def _reserved_name(name: str, skills_configured: bool) -> str | None:
    """Why ``name`` is reserved, or ``None`` when a tool may take it."""
    if name.startswith("skill:"):
        return "tool names starting with 'skill:' are reserved"
    if skills_configured and name == SKILL_TOOL_NAME:
        return f"tool name {SKILL_TOOL_NAME!r} is reserved when skills are configured"
    return None


def _local_tools_of(
    entries: Iterable[Callable | ToolProtocol], *, skills_configured: bool
) -> dict[str, ToolProtocol]:
    """The agent's tools by name.

    Among functions a later one replaces an earlier one with the same name,
    and a reserved name is a `ValueError`. A connector tool (one the platform
    listed) never takes a name another tool has, in either order: it is
    skipped with a warning naming both, and so is one with a reserved name. Unwrapped ToolProtocol objects are
    placed after every function: one never takes a name a function has (in
    either order) or an earlier object took, since dispatch goes by name and
    it would otherwise drop that tool's sensitive marking and audience. Like
    an MCP tool, it can't take a reserved name or one starting with ``@``
    (a slug key's form). Each one skipped is logged.
    """
    tools: dict[str, ToolProtocol] = {}
    unwrapped: list[tuple[str, ToolProtocol]] = []
    for entry in entries:
        tool, name = _as_tool(entry)
        if isinstance(tool, SearchTool):
            continue  # `Agent` offers the built-in search itself, turn by turn
        if not isinstance(tool, ToolWrapper):
            unwrapped.append((name, tool))
            continue
        reason = _reserved_name(name, skills_configured)
        if isinstance(tool, ConnectorTool):
            if reason:
                log.warning("connector tool %r (%s) skipped: %s", name, tool.source, reason)
            elif name in tools:
                log.warning(
                    "connector tool %r (%s) skipped: the agent already has a tool of that name (%s)",
                    name, tool.source, _source_of(tools[name]),
                )
            else:
                tools[name] = tool
            continue
        if reason:
            raise ValueError(reason)
        if isinstance(tools.get(name), ConnectorTool):
            _warn_connector_shadowed(name, tools[name], "the agent's own tool")
        tools[name] = tool
    for name, tool in unwrapped:
        if isinstance(tools.get(name), ConnectorTool):
            _warn_connector_shadowed(name, tools[name], "a tool object")
            tools[name] = tool
        elif name in tools:
            log.warning("tool %r skipped: the name is already taken by another tool", name)
        elif name.startswith("@"):
            log.warning("tool %r skipped: a tool name can't start with '@'", name)
        elif reason := _reserved_name(name, skills_configured):
            log.warning("tool %r skipped: %s", name, reason)
        else:
            tools[name] = tool
    return tools


def _place_added_tools(
    tools: dict[str, ToolProtocol], added: Iterable[ToolWrapper], *, skills_configured: bool
) -> set[str]:
    """Put the tools the workspace added into ``tools``; their names.

    The agent was written without them, so one never takes a name the agent
    already uses, nor a reserved one: it is skipped with a warning. One the
    agent already holds (the same slug, from `load_tools` or `added_tools`) is
    left as the agent placed it.
    """
    held = {marking.slug for tool in tools.values() if (marking := _marking_of(tool)).slug}
    placed: set[str] = set()
    for tool in added:
        name = tool.schema().name
        if tool.slug in held:
            continue
        reason = _reserved_name(name, skills_configured)
        if name == SEARCH_TOOL_NAME:
            reason = f"tool name {SEARCH_TOOL_NAME!r} is the built-in document search's"
        if name in tools:
            reason = f"the agent already has a tool of that name ({_source_of(tools[name])})"
        if reason:
            log.warning("added tool %r (%s) skipped: %s", name, tool.slug, reason)
            continue
        tools[name] = tool
        placed.add(name)
    return placed


def _source_of(tool: ToolProtocol) -> str:
    return tool.source if isinstance(tool, ConnectorTool) else "the agent's own tool"


def _warn_connector_shadowed(name: str, listed: ConnectorTool, own: str) -> None:
    log.warning("connector tool %r (%s) skipped: %s has that name", name, listed.source, own)


class _Marking(NamedTuple):
    """What the author marked on a tool; the platform's settings still win."""

    slug: str | None
    audiences: frozenset[Audience]
    sensitive: bool
    holds_own_call: bool = False


#: A ToolProtocol object that isn't a `ToolWrapper` carries no marking: like
#: an unmarked function, it is operator-only, not sensitive, keyed by name.
_UNMARKED = _Marking(slug=None, audiences=OPERATOR_ONLY, sensitive=False)


def _marking_of(tool: ToolProtocol) -> _Marking:
    if isinstance(tool, ToolWrapper):
        return _Marking(
            slug=tool.slug, audiences=tool.audiences, sensitive=tool.sensitive, holds_own_call=tool.holds_own_call
        )
    return _UNMARKED


def _tool_call_to_dict(tc: ToolCall) -> dict:
    """Serialize a ToolCall into the OpenAI-style message-history shape.

    ``thought_signature`` is only emitted when set (Gemini 3.x), so OpenAI and
    Anthropic payloads are byte-for-byte unchanged. It rides alongside the
    ``function`` block rather than inside it so providers that pass the block
    straight through never see an unexpected key.
    """
    d: dict = {
        "id": tc.id,
        "type": "function",
        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
    }
    if tc.thought_signature:
        d["thought_signature"] = tc.thought_signature
    return d


def _usage_field(tool_turn: ToolTurn) -> dict[str, Any]:
    """``{"usage": ...}`` for a ``tool_result`` event when the call reported any."""
    usage = tool_turn.take_usage()
    return {"usage": usage} if usage is not None else {}


def _tool_event(payload: dict[str, Any]) -> AgentOutput:
    """An output reporting one tool event (see ``schemas.TOOL_EVENT_KEY``)."""
    return AgentOutput(content="", done=False, metadata={TOOL_EVENT_KEY: payload})


def _model_client_for(config: ModelConfig, explicit: ModelClient | None) -> ModelClient:
    """An explicit client, else an installed one that is active, else the direct provider."""
    if explicit is not None:
        return explicit
    found = discover_model_client(config)
    if found is not None:
        name, client = found
        log.info("model client %s active for %s", name, config["model"])
        return client
    return provider_for(config)


def _resolve_skills(sources: list[Skill | str | Path]) -> list[Skill]:
    resolved: list[Skill] = []
    for source in sources:
        if isinstance(source, Skill):
            resolved.append(source)
        elif isinstance(source, (str, Path)):
            if isinstance(source, str) and not pinned_revision(source):
                raise ValueError("Agent requires a pinned skill repository (@40-character commit); use load_skills for interactive discovery")
            resolved.extend(load_skills(source))
        else:
            raise TypeError("skills entries must be Skill or repository source")
    return resolved


class Agent:
    """
    High-level agent that wires together a provider, tools, MCP servers,
    episodic memory, and optional context into a single AgentProtocol-compatible object.

    Usage::

        agent = Agent(
            role="You are a helpful assistant.",
            model={"model": "gpt-4o-mini", "api_key": "sk-…"},
            tools=[my_function],
            memory="platform",   # the platform's store when hosted; or {"type": "redis", ...}
        )
        serve(agent, name="my-agent", port=8000)

    ``tools`` takes plain functions, ``@tool`` functions and objects that
    implement `ToolProtocol` (``schema()`` and an async ``call()``), such as
    the peer agents a factory receives in ``remote_tools``. Functions are
    wrapped; a ToolProtocol object is used as it is, operator-only and not
    sensitive unless the platform's per-tool settings say otherwise. Tools
    are keyed by schema name, and ToolProtocol objects are placed after
    every function. A function always keeps its name: an object whose name
    a function has (in either order), an earlier object took, an MCP tool
    has, or that is reserved or starts with ``@``, is skipped with a logged
    warning. Among functions a later one replaces an earlier one, and a
    function with a reserved name is a `ValueError`.

    ``memory`` may be left out: hosted on the platform the agent then gets
    the platform store anyway; on a laptop it runs without memory.

    ``skills`` takes `Skill` objects and pinned repository sources
    (``"owner/repo@<40-character commit>"`` or a local ``Path``). Each
    repository source runs ``git`` synchronously here, in ``__init__`` (up to
    a few minutes for a slow fetch), so construct the agent before an event
    loop starts or through ``asyncio.to_thread``; or load the `Skill` objects
    at build time with `load_skills` and pass those.

    ``max_history_turns`` caps how many past turns go to the model. A turn is
    a user message and everything up to the next one, so a tool call is never
    sent without its result. Memory still stores every turn; ``None`` (the
    default) sends the whole thread.

    On the platform, when the workspace gave the agent documents to search,
    the model is also offered the built-in tool ``search_knowledge``
    (`genfleet.sdk.retrieval`). A tool of yours with that name, an MCP
    server's or a connection's is kept and the built-in one is left out,
    with a logged warning.

    On the platform the model is also offered the tools the workspace added
    to the agent (`added_tools`), to operators only until the workspace opens
    one to customers. A tool of the agent's own keeps its name.
    """

    def __init__(
        self,
        role: str,
        model: ModelConfig,
        tools: list[Callable | ToolProtocol] | None = None,
        mcps: list[MCPConfig] | None = None,
        memory: MemoryConfig | Literal["platform"] | Memory | None = None,
        context: str | None = None,
        audit: AuditConfig | None = None,
        model_client: ModelClient | None = None,
        skills: list[Skill | str | Path] | None = None,
        state: StateStore | Literal["platform"] | None = None,
        accepts: list[str] | None = None,
        files: FileResolver | None = None,
        max_images_per_turn: int = DEFAULT_MAX_IMAGES_PER_TURN,
        max_image_bytes_per_turn: int = DEFAULT_MAX_IMAGE_BYTES_PER_TURN,
        max_history_turns: int | None = None,
    ) -> None:
        self._role = role
        # How many past turns go to the model; ``None`` sends them all. Only
        # what the model sees is cut: memory still keeps every turn.
        if max_history_turns is not None and (
            not isinstance(max_history_turns, int)
            or isinstance(max_history_turns, bool)
            or max_history_turns < 1
        ):
            raise ValueError("max_history_turns must be an int of at least 1, or None for no limit")
        self._max_history_turns = max_history_turns
        # The file types this agent takes besides text (`serve` advertises
        # and enforces them). Images go to the model as images when the model
        # takes them (`_takes_images`); every other file is described.
        # A `serve(accepted_input_types=…)` override doesn't change this: it
        # rides on each turn it admits (`AgentInput._served_input_types`).
        self.accepted_input_types: tuple[str, ...] = mime_patterns(accepts)
        # A reference to a file a customer sent is read through the platform's
        # resolver when the platform configured one and none was given.
        self._files = files if files is not None else PlatformFileResolver.from_env()
        if max_images_per_turn < 0 or max_image_bytes_per_turn < 0:
            raise ValueError("image limits must not be negative")
        self._max_images_per_turn = max_images_per_turn
        self._max_image_bytes_per_turn = max_image_bytes_per_turn
        self._context = context
        self._model_config = model

        self._provider: ModelClient = _model_client_for(model, model_client)
        # Whether what the platform says about the turn's model describes the
        # one called here: only for an installed client. Not for a direct
        # provider, nor for a client the code passed, whose model is unknown.
        self._on_platform_model = model_client is None and not isinstance(self._provider, DirectProvider)
        self._memory: Memory | None = memory_for(memory)
        self._state: StateStore | None = state_for(state)
        self._auditor: Auditor | None = audit_for(audit)
        self._mcp_configs: list[MCPConfig] = mcps or []

        resolved_skills = _resolve_skills(skills or [])
        self._skills = {skill.name: skill for skill in resolved_skills}
        if len(self._skills) != len(resolved_skills):
            raise ValueError("skill names must be unique")
        # Functions become ToolWrappers, ToolProtocol objects are held as is,
        # and on a name collision a function wins (`_local_tools_of`).
        self._local_tools = _local_tools_of(tools or [], skills_configured=bool(self._skills))
        # The tools the workspace added to this agent on the platform.
        self._added_tools = _place_added_tools(
            self._local_tools, added_tools(), skills_configured=bool(self._skills)
        )

        # The platform's document search, offered on the turns the platform
        # says so (`_offers_search`).
        self._search_tool = SearchTool()
        self._search_shadow_warned = False

        # MCP tool registry — populated on first run()
        self._mcp_tools: dict[str, Any] = {}
        self._mcp_ready = False

    @property
    def memory(self) -> Memory | None:
        """The episodic backend, for calls beyond the turn loop — a
        :class:`~genfleet.sdk.memory.PlatformMemory` exposes ``search`` and
        ``purge``. ``None`` when the agent runs without memory."""
        return self._memory

    @property
    def state(self) -> StateStore | None:
        """Workflow checkpoints; platform-backed when hosted, if configured."""
        return self._state

    @property
    def skills(self) -> tuple[Skill, ...]:
        return tuple(self._skills.values())

    # ------------------------------------------------------------------
    # AgentProtocol
    # ------------------------------------------------------------------

    async def run(self, input: AgentInput) -> AsyncIterator[AgentOutput]:
        invocation_id = str(uuid.uuid4())
        invocation_start = time.monotonic()
        auditor = self._auditor
        total_usage = TokenUsage()

        # `serve` stamps the types its app admitted; a direct call uses ours.
        accepted = input._served_input_types
        if accepted is None:
            accepted = self.accepted_input_types
        refused = refused_types(input.parts, accepted)
        if refused:
            raise UnsupportedInput(refused, accepted)

        if self._mcp_configs and not self._mcp_ready:
            await self._init_mcp()

        session_id = input.metadata.get("session_id") or str(uuid.uuid4())
        # The platform turns memory off for a turn from its public A2A edge:
        # the session is then neither loaded nor written.
        use_memory = self._memory is not None and input.metadata.get(MEMORY_METADATA_KEY) != "off"

        if auditor:
            await auditor.emit(
                "invocation.start",
                invocation_id=invocation_id,
                session_id=session_id,
                data={"message": auditor.truncate(input.message)},
            )

        try:
            # Load history from memory backend (empty list if no memory configured).
            # A caller-supplied history replaces the stored one for this turn
            # (it is never merged), so the store is not read at all.
            persisted: list[Message] = []
            if use_memory and not input.history:
                persisted = await _turn.call_within(input.metadata, self._load_history(session_id))

            history = persisted if not input.history else list(input.history)
            # `history` stays whole: a backend without `append` saves it back.
            sent_history = (
                history if self._max_history_turns is None
                else recent_turns(history, self._max_history_turns)
            )

            # Build system prompt
            system_parts = [self._role]
            if self._context:
                system_parts.append(self._context)
            caller = caller_of(input.metadata)
            audience_overrides = tool_audiences_of(input.metadata)
            allowed_skills = {
                name: skill for name, skill in self._skills.items()
                if may_offer(caller, effective_audiences(f"skill:{name}", None, skill.audiences, audience_overrides))
            }
            if allowed_skills:
                index = "\n".join(
                    f"- {skill.name} (v{skill.version}): {skill.description}"
                    for skill in allowed_skills.values()
                )
                system_parts.append(
                    "Available skills (read a skill before following its instructions):\n"
                    + index + "\nUse read_skill(name) to load one. Skills do not grant tool access."
                )

            messages: list[dict] = [{"role": "system", "content": "\n\n".join(system_parts)}]
            for msg in sent_history:
                messages.append(self._message_to_dict(msg))
            turn_text, user_content = await self._user_content(input)
            messages.append({"role": "user", "content": user_content})
            user_index = len(messages) - 1
            images_sent = not isinstance(user_content, str)

            # The tools this caller may use: by each tool's
            # audience, the platform's per-tool setting first. A tool left out
            # here is also refused at dispatch, whatever the model asks for.
            offered = self._offered_tools(caller, audience_overrides)
            tool_schemas = [w.schema() for name, w in self._local_tools.items() if name in offered]
            tool_schemas += [
                ToolSchema(name=name, description=spec["description"], parameters=spec["parameters"])
                for name, spec in self._mcp_tools.items()
                if name in offered
            ]
            if allowed_skills and may_offer(caller, effective_audiences(SKILL_TOOL_NAME, None, EVERYONE, audience_overrides)):
                tool_schemas.append(ToolSchema(
                    name=SKILL_TOOL_NAME,
                    description="Read the full instructions for an available skill by name.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "enum": list(allowed_skills)},
                            "path": {"type": "string", "description": "Optional reference path from the skill."},
                        },
                        "required": ["name"],
                    },
                ))
                offered.add(SKILL_TOOL_NAME)
            if self._offers_search(input.metadata, caller, audience_overrides):
                tool_schemas.append(self._search_tool.schema())
                offered.add(SEARCH_TOOL_NAME)

            # Sensitive tools wait for an approver; an
            # approved call (signed by the engine) runs first, exactly once.
            sensitive = self._sensitive_tools(_sensitive_flags_of(input.metadata))
            # The flagged tools the workspace named an approver for: only
            # these may hold their own call instead of being held here.
            designated = _designated_tools_of(input.metadata)
            peer_turn = _is_peer_turn(input.metadata)
            # The links a fetching tool may open on this turn: the person's
            # own. Another agent's message is model-written, so it adds none.
            tool_turn = ToolTurn()
            if not peer_turn:
                tool_turn.add_links(links_in(input.message))
            requests: list[dict[str, Any]] = []
            new_messages: list[dict] = []
            approved_result: ApprovedCallResult | None = None
            # Verified and claimed in one step: it can't run twice, nor later.
            approved, refused = _claim_approved_call(input.metadata)
            if refused:
                approved_result = "refused"
                log.warning("approved call not run: %s", refused)
                messages[0]["content"] += "\n\n" + _APPROVAL_UNVERIFIED_NOTE
            elif approved:
                name = self._tool_by_key(approved.tool)
                # The built-in search, approved while the platform's word that
                # there is something to search is missing: it runs, and says
                # itself when it can't. The audience still holds.
                runnable = offered | {name} if name == SEARCH_TOOL_NAME and self._search_allowed(caller, audience_overrides) else offered
                if name is None or name not in runnable:
                    approved_result = "refused"
                    messages[0]["content"] += "\n\n" + _APPROVAL_UNAVAILABLE_NOTE
                else:
                    # The tool gets the model's arguments. What its code held
                    # stays out of the call, so out of the events, the audit
                    # and the thread: it reads it from `approved_call().held`.
                    arguments = {k: v for k, v in approved.arguments.items() if k != HELD_ARGUMENT}
                    tc = ToolCall(id=f"approved-{approved.confirmation_id}", name=name, arguments=arguments)
                    yield _tool_event({"type": "tool_call", "id": tc.id, "name": tc.name, "arguments": tc.arguments})
                    # Only the tool's own exception is contained: one from the
                    # audit sink after the tool ran must not report "failed".
                    result, ok = await self._audited_dispatch(
                        tc, runnable, input, invocation_id, session_id, contain_tool_errors=True, tool_turn=tool_turn,
                        call_scope=_CallScope(arguments=arguments, peer_turn=peer_turn, approved=approved),
                    )
                    approved_result = "ran" if ok else "failed"
                    new_messages.append({"role": "assistant", "content": "", "tool_calls": [_tool_call_to_dict(tc)]})
                    new_messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    yield _tool_event({"type": "tool_result", "id": tc.id, "name": tc.name, "ok": ok, "output": self._public_tool_result(tc.name, result, ok), **_usage_field(tool_turn)})
                    messages[0]["content"] += "\n\n" + _approved_call_note(name, ok)

            # Agentic loop
            while True:
                tool_calls_batch: list[ToolCall] = []

                if auditor:
                    await auditor.emit(
                        "llm.request",
                        invocation_id=invocation_id,
                        session_id=session_id,
                        data={
                            "model": self._model_config["model"],
                            "message_count": len(messages) + len(new_messages),
                            "tool_count": len(tool_schemas),
                        },
                    )

                llm_start = time.monotonic()
                last_token_usage: TokenUsage | None = None
                response_content_parts: list[str] = []
                # A reply that opens like JSON or a code fence may be a tool
                # call written as text: its chunks are held until the reply is
                # complete, so the call never reaches the person as a reply.
                # Any other reply streams as it comes.
                holding: bool | None = None
                held: list[AgentOutput] = []
                answered = False

                # The model client reads this turn's metadata through
                # `current_turn()`, set only while it runs (never across a yield).
                try:
                    async for chunk in _turn.within(
                        input.metadata, self._provider.complete(messages + new_messages, tool_schemas)
                    ):
                        answered = True
                        if chunk.token_usage:
                            last_token_usage = chunk.token_usage
                        if chunk.tool_calls:
                            tool_calls_batch.extend(chunk.tool_calls)
                        elif chunk.content:
                            response_content_parts.append(chunk.content)
                            # ``done`` describes the turn, not a provider chunk: the
                            # loop may still have a tool round to run, and a consumer
                            # stops reading at the first ``done`` it sees. Only the
                            # yield at the bottom of the loop ends the turn.
                            held.append(chunk.model_copy(update={"done": False}) if chunk.done else chunk)
                            if holding is None and "".join(response_content_parts).strip():
                                holding = could_be_tool_call_text("".join(response_content_parts))
                            if holding is False:
                                for out in held:
                                    yield out
                                held.clear()
                        if chunk.done:
                            break
                except Exception as exc:
                    # The model does not take images after all: ask again with
                    # them described. Only before any of the answer arrived, so
                    # nothing is streamed or run twice. The images stay out for
                    # the rest of the turn, so this happens at most once.
                    if not images_sent or answered or not is_unsupported_capability(exc):
                        raise
                    log.warning("the model does not take this turn's images; asking again without them")
                    if auditor:
                        # Closes this call's `llm.request`; the repeat opens its own.
                        await auditor.emit(
                            "llm.response",
                            invocation_id=invocation_id,
                            session_id=session_id,
                            data={
                                "content": None,
                                "tool_calls": None,
                                "token_usage": None,
                                "error_type": type(exc).__name__,
                                "message": auditor.truncate(str(exc)),
                            },
                            latency_ms=(time.monotonic() - llm_start) * 1000,
                            status="error",
                        )
                    images_sent = False
                    turn_text = _described(input)
                    messages[user_index] = {"role": "user", "content": turn_text}
                    continue

                if not tool_calls_batch and holding:
                    written = tool_calls_in_text("".join(response_content_parts), offered)
                    if written:
                        # Run exactly as structured calls: same audiences,
                        # approvals and dispatch. The text was the call, not a reply.
                        log.info("model wrote %d tool call(s) as text; running them as tool calls", len(written))
                        tool_calls_batch, response_content_parts, held = written, [], []
                for out in held:
                    yield out

                llm_latency = (time.monotonic() - llm_start) * 1000

                if last_token_usage:
                    total_usage.input_tokens += last_token_usage.input_tokens
                    total_usage.output_tokens += last_token_usage.output_tokens
                    total_usage.total_tokens += last_token_usage.total_tokens

                if auditor:
                    response_text = "".join(response_content_parts)
                    await auditor.emit(
                        "llm.response",
                        invocation_id=invocation_id,
                        session_id=session_id,
                        data={
                            "content": auditor.truncate(response_text) if response_text else None,
                            "tool_calls": [
                                {"name": tc.name, "arguments": self._audited_arguments(tc)}
                                for tc in tool_calls_batch
                            ] if tool_calls_batch else None,
                            "token_usage": last_token_usage.model_dump() if last_token_usage else None,
                        },
                        latency_ms=llm_latency,
                    )

                if not tool_calls_batch:
                    final_text = "".join(response_content_parts)
                    if final_text:
                        new_messages.append({"role": "assistant", "content": final_text})
                    # Persist *before* announcing the turn is done. A consumer
                    # stops reading at ``done`` — ``serve`` breaks out of the
                    # ``async for`` — which closes this generator at the yield
                    # below, so anything after it never runs.
                    await _turn.call_within(input.metadata, self._persist_turn_or_log(
                        session_id, input, turn_text, history, new_messages, invocation_id
                    ))
                    # Same reason as the persist: after the ``done`` yield this
                    # generator may already be closed, and the audit trail
                    # would have a start with no end for every served turn.
                    if auditor:
                        await auditor.emit(
                            "invocation.end",
                            invocation_id=invocation_id,
                            session_id=session_id,
                            data={"total_token_usage": total_usage.model_dump()},
                            latency_ms=(time.monotonic() - invocation_start) * 1000,
                        )
                    # The requests and the approved call's result ride on the
                    # final chunk: a non-streaming invoke (every channel turn)
                    # returns only its metadata.
                    final: dict[str, Any] = {}
                    if requests:
                        final[CONFIRMATION_REQUESTS_KEY] = requests
                    if approved_result:
                        final[APPROVED_CALL_RESULT_KEY] = approved_result
                    yield AgentOutput(content="", done=True, metadata=final)
                    break

                # Append assistant tool-call turn (keep any text streamed
                # alongside the tool calls — the user already saw it)
                new_messages.append({
                    "role": "assistant",
                    "content": "".join(response_content_parts),
                    "tool_calls": [_tool_call_to_dict(tc) for tc in tool_calls_batch],
                })

                # Report each call once its input is complete, then run them.
                # Same order as the platform runner: every call of the round
                # first, then each result as its tool returns.
                for tc in tool_calls_batch:
                    yield _tool_event({
                        "type": "tool_call",
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    })

                # Dispatch all tool calls and append results
                for tc in tool_calls_batch:
                    status: str | None = None
                    flagged = tc.name in offered and tc.name in sensitive
                    # The author's mark: the tool's code asks to hold its own call.
                    marked = tc.name in offered and self._holds_own_call(tc.name)
                    # The workspace's flag wins over the mark, unless the
                    # workspace named an approver for this tool.
                    holds_itself = marked and (not flagged or self._key_of(tc.name) in designated)
                    if flagged and peer_turn:
                        # Not run: a peer can't be approved for.
                        result, ok = _PEER_REFUSAL, False
                    elif (flagged or marked) and HELD_ARGUMENT in tc.arguments:
                        # Not run: `held` is for a tool's own code, so a call
                        # the model wrote with it is never sent for approval.
                        result, ok = _RESERVED_ARGUMENT, False
                    elif flagged and not holds_itself:
                        # Not run: it waits for an approver.
                        requests.append({"tool": self._key_of(tc.name), "arguments": tc.arguments})
                        result, ok, status = _PENDING_RESULT, False, "pending"
                    else:
                        scope = _CallScope(arguments=tc.arguments, peer_turn=peer_turn, designated=flagged and holds_itself)
                        result, ok = await self._audited_dispatch(
                            tc, offered, input, invocation_id, session_id,
                            allowed_skills=set(allowed_skills), tool_turn=tool_turn, call_scope=scope,
                        )
                        if scope.hold is not None:
                            # The tool held its own call, with arguments its code built.
                            request: dict[str, Any] = {
                                "tool": self._key_of(tc.name),
                                "arguments": {**tc.arguments, HELD_ARGUMENT: scope.hold.held},
                            }
                            if scope.hold.review is not None:
                                request["review"] = scope.hold.review
                            requests.append(request)
                            status = "pending"

                    new_messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                    yield _tool_event({
                        "type": "tool_result",
                        "id": tc.id,
                        "name": tc.name,
                        "ok": ok,
                        "output": self._public_tool_result(tc.name, result, ok),
                        **({"status": status} if status else {}),
                        **_usage_field(tool_turn),
                    })

        except Exception as exc:
            if auditor:
                await auditor.emit(
                    "invocation.error",
                    invocation_id=invocation_id,
                    session_id=session_id,
                    data={"error_type": type(exc).__name__, "message": str(exc)},
                    latency_ms=(time.monotonic() - invocation_start) * 1000,
                    status="error",
                )
            raise

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _load_history(self, session_id: str) -> list[Message]:
        """The session's thread, or its recent end when the store can serve one.

        The store is asked for less only when it appends: a backend that saves
        rewrites the thread from what was loaded, so it must load all of it.
        """
        turns = self._max_history_turns
        if (
            turns is not None
            and isinstance(self._memory, AppendableMemory)
            and isinstance(self._memory, WindowedMemory)
        ):
            return await load_recent(self._memory, session_id, turns)
        return await self._memory.load(session_id)

    async def _persist_turn_or_log(self, *turn: Any) -> None:
        """`_persist_turn`, but a memory that fails does not fail the turn: the
        reply is already written, so the person gets it and the turn is missing
        from the thread's history. Logged by error type only (a memory's
        message may quote the turn). A workspace at its storage limit still
        fails the turn: nothing can be saved until space is freed, and that
        must not go unnoticed."""
        try:
            await self._persist_turn(*turn)
        except StorageLimitExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - any memory backend, any failure
            log.error("this turn was not saved to memory (%s); its reply is still sent", type(exc).__name__)

    async def _persist_turn(
        self,
        session_id: str,
        input: AgentInput,
        turn_text: str,
        history: list[Message],
        new_messages: list[dict],
        invocation_id: str,
    ) -> None:
        """Write this turn to memory — keep the full assistant/tool structure so
        replayed histories remain valid provider payloads (tool messages must
        follow an assistant turn carrying the matching tool_calls ids).
        """
        if not self._memory or input.metadata.get(MEMORY_METADATA_KEY) == "off":
            return
        # The turn's text with its files described: memory never holds file bytes.
        turn = [Message(role="user", content=turn_text)]
        skill_call_ids = {
            tool_call["id"]
            for message in new_messages if message["role"] == "assistant"
            for tool_call in message.get("tool_calls", [])
            if tool_call["function"]["name"] == SKILL_TOOL_NAME
        }
        tool_results = iter(fit_texts([
            SKILL_MEMORY_MARKER if m.get("tool_call_id") in skill_call_ids else m.get("content", "") or ""
            for m in new_messages if m["role"] == "tool"
        ], MEMORY_TOOL_RESULT_BUDGET))
        for m in new_messages:
            if m["role"] == "assistant":
                turn.append(Message(
                    role="assistant",
                    content=m.get("content", "") or "",
                    tool_calls=[
                        ToolCall(
                            id=t["id"],
                            name=t["function"]["name"],
                            arguments=json.loads(t["function"]["arguments"] or "{}"),
                            thought_signature=t.get("thought_signature"),
                        )
                        for t in m.get("tool_calls", [])
                    ],
                ))
            elif m["role"] == "tool":
                turn.append(Message(
                    role="tool",
                    content=next(tool_results),
                    tool_call_id=m.get("tool_call_id"),
                ))
        spoken = [m for m in turn if m.role != "tool"]
        for message, content in zip(spoken, fit_texts([m.content or "" for m in spoken], MEMORY_TEXT_BUDGET)):
            message.content = content
        if isinstance(self._memory, AppendableMemory):
            # One turn, not the whole thread: the store already holds
            # what ``load`` returned. ``subject`` and the session's
            # metadata ride on the input — a channel ingress sets them;
            # a plain caller may leave them out.
            await self._memory.append(
                session_id,
                turn,
                subject=_optional_str(input.metadata.get("subject")),
                metadata=_session_metadata(input.metadata),
                turn_id=_turn_id(input.metadata, invocation_id),
            )
        else:
            await self._memory.save(session_id, list(history) + turn)

    def _takes_images(self, metadata: dict[str, Any]) -> bool:
        """Whether this turn's images go to the model as images.

        ``vision`` in the model config decides when it is set, either way.
        Left unset, the platform's ``MODEL_VISION_METADATA_KEY`` on the turn
        does (exactly ``True``), when it describes the model this agent calls.
        """
        configured = self._model_config.get("vision")
        if configured is not None:
            return bool(configured)
        return self._on_platform_model and metadata.get(MODEL_VISION_METADATA_KEY) is True

    async def _user_content(self, input: AgentInput) -> tuple[str, str | list[dict]]:
        """The turn as text (files described), and the user message for the model.

        Without files both are ``input.message``. Each file adds a line that
        names it (``describe``): kind, name, type and size, never its bytes.
        When the model takes images (`_takes_images`), an image of a common
        type is also sent as image content (OpenAI ``image_url`` form, a data
        URL; each provider converts it), within the turn's limits: at most
        ``max_images_per_turn`` read attempts (sent or failed, so also at most
        that many resolver calls) and ``max_image_bytes_per_turn`` bytes in
        all, each at most ``MAX_MODEL_IMAGE_BYTES``. A repeated image (the
        same reference, or the same inline bytes) is read once, and its
        outcome, sent or failed, is reused. An
        image past the limits, one that can't be read, or one whose bytes are
        not its declared type is described, with the reason, instead.
        """
        media = media_of(input.parts)
        if not media:
            return input.message, input.message
        lines = [input.message] if input.message else []
        images: list[dict] = []
        # One outcome per distinct image (reference or bytes): None when it
        # was sent, else the reason it wasn't. A repeat is never read again.
        outcomes: dict[str, str | None] = {}
        attempts = 0
        budget = self._max_image_bytes_per_turn
        vision = self._takes_images(input.metadata)
        for part in media:
            # Only images a vision model takes are read; every other file
            # is described without touching the resolver.
            if not (vision and isinstance(part, ImagePart) and part.mime_type in MODEL_IMAGE_TYPES):
                lines.append(part.describe())
                continue
            key = part.uri or "sha256:" + hashlib.sha256(part.data or b"").hexdigest()
            if key in outcomes:
                reason = outcomes[key]
                lines.append(f"{part.describe()} " + ("(repeated; shown once)" if reason is None else f"(unavailable: {reason})"))
                continue
            # Every attempt counts, failed or not: at most this many reads
            # (resolver calls) per turn, whatever the request carries.
            if attempts >= self._max_images_per_turn or budget <= 0:
                lines.append(f"{part.describe()} (not shown: image limit for this turn reached)")
                continue
            attempts += 1
            reason = None
            try:
                data = await read_part(
                    part,
                    max_bytes=min(MAX_MODEL_IMAGE_BYTES, budget),
                    metadata=input.metadata,
                    resolver=self._files,
                )
            except FileAccessError as exc:
                reason = exc.reason
            else:
                if not looks_like(part.mime_type, data):
                    reason = "content does not match its type"
            outcomes[key] = reason
            if reason is not None:
                log.info("image not sent to the model: %s", reason)
                lines.append(f"{part.describe()} (unavailable: {reason})")
                continue
            budget -= len(data)
            lines.append(part.describe())
            url = f"data:{part.mime_type};base64,{base64.b64encode(data).decode()}"
            images.append({"type": "image_url", "image_url": {"url": url}})
        text = "\n".join(lines)
        if not images:
            return text, text
        return text, [{"type": "text", "text": text}, *images]

    def _offered_tools(self, caller: Caller | None, overrides: dict[str, frozenset[Audience]]) -> set[str]:
        """Names of the tools offered on this caller's turn, by ``effective_audiences``."""
        names = set()
        for n, w in self._local_tools.items():
            marking = _marking_of(w)
            # The grace flag covers the tools an agent had before roles
            # existed, never one the workspace added to it.
            asking = replace(caller, legacy_tools=False) if caller and getattr(w, "added", False) else caller
            if may_offer(asking, effective_audiences(n, marking.slug, marking.audiences, overrides)):
                names.add(n)
        names |= {
            n for n, spec in self._mcp_tools.items()
            # MCP: `customer_safe_tools` is the config's (legacy) marking; the
            # platform's setting names an MCP tool by name only.
            if may_offer(
                caller, effective_audiences(n, None, marked(n in spec["config"].get("customer_safe_tools", [])), overrides)
            )
        }
        return names

    def _offers_search(
        self, metadata: dict[str, Any], caller: Caller | None, overrides: dict[str, frozenset[Audience]]
    ) -> bool:
        """Whether this turn's model gets the built-in ``search_knowledge``.

        Only when the platform says the agent has documents to search, and
        never when the agent has a tool of that name, whoever this turn's
        caller is: a customer must not get another tool under the name of an
        operator-only one. Offered to operators and customers unless the
        workspace's setting for the name says otherwise. A workspace's
        approval flag for the name holds its calls (`_sensitive_tools`).
        """
        if not search_offered(metadata):
            return False
        if self._has_own_search():
            if not self._search_shadow_warned:
                self._search_shadow_warned = True
                log.warning("the built-in tool %r is not offered: the agent has a tool of that name", SEARCH_TOOL_NAME)
            return False
        return self._search_allowed(caller, overrides)

    def _search_allowed(self, caller: Caller | None, overrides: dict[str, frozenset[Audience]]) -> bool:
        """Whether the built-in search is there for this caller: no tool of the agent's own has its name, and the audience fits."""
        return not self._has_own_search() and may_offer(caller, effective_audiences(SEARCH_TOOL_NAME, None, EVERYONE, overrides))

    def _key_of(self, name: str) -> str:
        """The platform's key for a tool: a manifest tool's slug key, else its name."""
        tool = self._local_tools.get(name)
        slug = _marking_of(tool).slug if tool is not None else None
        return slug_key(slug) if slug else name

    def _tool_by_key(self, key: str) -> str | None:
        """The tool a platform key names, by the same rule as audiences (§5)."""
        for name in [*self._local_tools, *self._mcp_tools]:
            if self._key_of(name) == key:
                return name
        return SEARCH_TOOL_NAME if key == SEARCH_TOOL_NAME and not self._has_own_search() else None

    def _has_own_search(self) -> bool:
        """Whether a tool of the agent's own has the built-in search's name."""
        return SEARCH_TOOL_NAME in self._local_tools or SEARCH_TOOL_NAME in self._mcp_tools

    def _sensitive_tools(self, flags: dict[str, bool]) -> set[str]:
        """Names of the sensitive tools: the author's marking, plus the platform's ``true`` (add-only)."""
        names = {
            n for n, w in self._local_tools.items()
            if _is_sensitive(self._key_of(n), _marking_of(w).sensitive, flags)
        }
        names |= {
            n for n, spec in self._mcp_tools.items()
            if _is_sensitive(n, n in spec["config"].get("sensitive_tools", []), flags)
        }
        # The built-in search carries no marking of its own: the platform's flag only.
        if not self._has_own_search() and _is_sensitive(SEARCH_TOOL_NAME, False, flags):
            names.add(SEARCH_TOOL_NAME)
        return names

    def _holds_own_call(self, name: str) -> bool:
        """Whether the tool's author marked it ``@tool(holds_own_call=True)``.

        Only the mark: whether it is honoured on a turn is the dispatch
        loop's decision (a flagged tool must also be designated).
        """
        tool = self._local_tools.get(name)
        return tool is not None and _marking_of(tool).holds_own_call

    async def _audited_dispatch(
        self,
        tc: ToolCall,
        offered: set[str],
        input: AgentInput,
        invocation_id: str,
        session_id: str,
        *,
        contain_tool_errors: bool = False,
        allowed_skills: set[str] | None = None,
        tool_turn: ToolTurn | None = None,
        call_scope: _CallScope | None = None,
    ) -> tuple[str, bool]:
        """One tool call, inside the turn, with its ``tool.call`` / ``tool.result`` audit events.

        With ``contain_tool_errors`` (an approved call), a tool that raises
        becomes a failed result the model reports, instead of ending the turn.

        ``call_scope`` is what ``hold_for_approval`` and ``approved_call`` see
        while the tool runs. When the tool held its call, the result is what
        the model is told (the hold's note, or why nothing was requested) and
        ``ok`` is false, whatever the tool returned.
        """
        auditor = self._auditor
        if auditor:
            await auditor.emit(
                "tool.call",
                invocation_id=invocation_id,
                session_id=session_id,
                data={"tool_name": tc.name, "arguments": auditor.truncate(str(self._audited_arguments(tc)))},
            )
        tool_start = time.monotonic()
        # The call's links and usage (`tool_turn`), visible only while it runs.
        scope = _tool_turn_var.set(tool_turn)
        held_scope = _call_scope.set(call_scope)
        try:
            result, ok = await _turn.call_within(input.metadata, self._dispatch_tool(tc, offered, allowed_skills))
        except Exception as exc:
            if not contain_tool_errors:
                raise
            log.exception("tool %s failed", tc.name)
            result, ok = f"Error: the approved action failed ({type(exc).__name__}).", False
        finally:
            _call_scope.reset(held_scope)
            _tool_turn_var.reset(scope)
            # Closed as well as reset: a task the tool started copied the
            # context, so it would otherwise keep the approved call.
            approved_run = call_scope is not None and call_scope.approved is not None
            if call_scope is not None:
                call_scope.close()
        if call_scope is not None:
            if call_scope.refusal is not None:
                result, ok = call_scope.refusal, False
            elif call_scope.hold is not None:
                result, ok = call_scope.hold.note or _PENDING_RESULT, False
        # A designated tool decides its own holds, so the audit says which
        # way each call went: held, or answered without a hold. Not on the
        # approved run, and not when the call asked to hold and was refused.
        self_held: bool | None = None
        if call_scope is not None and call_scope.designated and not approved_run and call_scope.refusal is None:
            self_held = call_scope.hold is not None
        if auditor:
            await auditor.emit(
                "tool.result",
                invocation_id=invocation_id,
                session_id=session_id,
                data={
                    "tool_name": tc.name,
                    "result": auditor.truncate(self._audited_result(tc.name, result, ok)),
                    **({} if self_held is None else {"self_held": self_held}),
                },
                latency_ms=(time.monotonic() - tool_start) * 1000,
            )
        return result, ok

    @staticmethod
    def _public_tool_result(name: str, result: str, ok: bool) -> str:
        return SKILL_MEMORY_MARKER if name == SKILL_TOOL_NAME and ok else result

    def _audited_arguments(self, tc: ToolCall) -> dict[str, Any]:
        """A call's arguments for the audit log: the built-in search's query is left out."""
        if tc.name == SEARCH_TOOL_NAME and not self._has_own_search():
            return {"query": NOT_RECORDED}
        return tc.arguments

    def _audited_result(self, name: str, result: str, ok: bool) -> str:
        """A result for the audit log: the built-in search's passages are left out, a failure is kept."""
        if name == SEARCH_TOOL_NAME and ok and not self._has_own_search():
            return NOT_RECORDED
        return self._public_tool_result(name, result, ok)

    def _read_skill(self, tc: ToolCall, allowed_skills: set[str] | None) -> tuple[str, bool]:
        name = tc.arguments.get("name")
        skill = self._skills.get(name) if isinstance(name, str) else None
        if skill is None or (allowed_skills is not None and name not in allowed_skills):
            return "Error: skill not found", False
        path = tc.arguments.get("path")
        if path is not None:
            content = skill.references.get(path) if isinstance(path, str) else None
            return (content, True) if content is not None else ("Error: skill reference not found", False)
        references = "\nReferences: " + ", ".join(skill.references) if skill.references else ""
        return f"Skill: {skill.name}\nVersion: {skill.version}{references}\n\n{skill.instructions}", True

    async def _dispatch_tool(self, tc: ToolCall, offered: set[str] | None = None, allowed_skills: set[str] | None = None) -> tuple[str, bool]:
        """The tool's result for the model, and whether the tool ran.

        ``ok`` is false when the tool is unknown, not offered on this turn, or
        an MCP call failed; the result is then the error text the model sees.
        A local tool that raises still ends the run, as it always has.
        """
        if offered is not None and tc.name not in offered:
            # Same answer as an unknown tool: a customer's turn learns nothing
            # about the operator-only tools it cannot see.
            return f"Error: tool '{tc.name}' not found", False
        if tc.name == SKILL_TOOL_NAME and self._skills:
            return self._read_skill(tc, allowed_skills)
        if tc.name in self._local_tools:
            local = self._local_tools[tc.name]
            if isinstance(local, ConnectorTool):
                return await local.call_reporting(tc)
            return await local.call(tc), True
        if tc.name in self._mcp_tools:
            return await self._call_mcp_tool(tc)
        if tc.name == SEARCH_TOOL_NAME:
            # Offered, held and approved here: the tool's own check of the
            # settings is for code that has no `Agent` to do it.
            return await _tool_answer(tc.arguments)
        return f"Error: tool '{tc.name}' not found", False

    async def _init_mcp(self) -> None:
        for config in self._mcp_configs:
            try:
                tools = await _fetch_mcp_tools(config)
                # An unwrapped ToolProtocol object (a peer) carries no marking,
                # so it gives way to an MCP tool of the same name, which keeps
                # its config's `sensitive_tools` and `customer_safe_tools`.
                for name in [n for n in tools if n in self._local_tools]:
                    local = self._local_tools[name]
                    if isinstance(local, ConnectorTool):
                        _warn_connector_shadowed(name, local, "an MCP tool")
                        del self._local_tools[name]
                    elif name in self._added_tools:
                        log.warning("added tool %r skipped: an MCP tool has that name", name)
                        del self._local_tools[name]
                        self._added_tools.discard(name)
                    elif not isinstance(local, ToolWrapper):
                        log.warning("tool %r skipped: the name is taken by an MCP tool", name)
                        del self._local_tools[name]
                # An MCP server names its own tools. One that reuses a local
                # tool's name is dropped: dispatch goes by name, so it could
                # otherwise lend its customer-safe mark to an operator-only tool.
                for name in [n for n in tools if n in self._local_tools or n in self._mcp_tools or (self._skills and n == SKILL_TOOL_NAME)]:
                    log.warning("MCP tool %r skipped: the name is already taken by another tool", name)
                    del tools[name]
                # A name starting with `@` is a slug key's form: an MCP tool
                # can't take one and borrow a manifest tool's settings. A
                # `skill:` name is reserved for skill audiences.
                for name in [n for n in tools if n.startswith(("@", "skill:"))]:
                    reason = _reserved_name(name, False) or "a tool name can't start with '@'"
                    log.warning("MCP tool %r skipped: %s", name, reason)
                    del tools[name]
                self._mcp_tools.update(tools)
            except Exception:
                log.exception("Failed to initialise MCP server: %s", config)
        self._mcp_ready = True

    async def _call_mcp_tool(self, tc: ToolCall) -> tuple[str, bool]:
        spec = self._mcp_tools[tc.name]
        try:
            return await _invoke_mcp_tool(spec["config"], tc.name, tc.arguments)
        except Exception as exc:
            return f"Error calling MCP tool '{tc.name}': {exc}", False

    @staticmethod
    def _message_to_dict(msg: Message) -> dict:
        d: dict = {"role": msg.role, "content": msg.content or ""}
        if msg.tool_calls:
            d["tool_calls"] = [_tool_call_to_dict(tc) for tc in msg.tool_calls]
        if msg.tool_call_id:
            d["tool_call_id"] = msg.tool_call_id
        return d


# ------------------------------------------------------------------
# MCP helpers (lazy-import mcp package)
# ------------------------------------------------------------------

async def _fetch_mcp_tools(config: MCPConfig) -> dict[str, dict]:
    """Connect to an MCP server and return its tool schemas."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.sse import sse_client
        from mcp.client.stdio import stdio_client
    except ImportError:
        raise ImportError(
            "MCP support requires the mcp extra: pip install 'genfleet-sdk[mcp]'"
        )

    tools: dict[str, dict] = {}

    if config["type"] == "stdio":
        server_params = StdioServerParameters(
            command=config["command"],
            args=config.get("args", []),
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                for tool in result.tools:
                    tools[tool.name] = {
                        "description": tool.description or "",
                        "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                        "config": config,
                    }

    elif config["type"] == "sse":
        async with sse_client(config["url"]) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                for tool in result.tools:
                    tools[tool.name] = {
                        "description": tool.description or "",
                        "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                        "config": config,
                    }

    return tools


async def _invoke_mcp_tool(config: MCPConfig, name: str, arguments: dict) -> tuple[str, bool]:
    """The MCP tool's result text, and whether the call succeeded.

    A tool that fails on the server's side does not raise: per the MCP spec
    ``call_tool`` returns a result with ``isError`` set, and that is a failure.
    """
    if config["type"] not in ("stdio", "sse"):
        return "Error: unsupported MCP transport", False

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.sse import sse_client
    from mcp.client.stdio import stdio_client

    if config["type"] == "stdio":
        transport = stdio_client(StdioServerParameters(
            command=config["command"],
            args=config.get("args", []),
        ))
    else:
        transport = sse_client(config["url"])
    async with transport as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool(name, arguments)
        return str(result.content), not result.isError


def _described(input: AgentInput) -> str:
    """The turn as text with every file described: what a model that takes no images gets."""
    lines = [input.message] if input.message else []
    return "\n".join([*lines, *(part.describe() for part in media_of(input.parts))])


def _optional_str(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


#: Input-metadata keys that describe the *session* rather than the turn, and
#: are worth keeping with it. Everything else in ``metadata`` is per request.
#: Deliberately one key: ``channel`` says which ingress a thread arrived on
#: and identifies nobody. The party is already named by
#: ``subject``, an opaque id; ``contact`` — a phone number or an address — is
#: customer PII and is not copied into the store until a spec asks for it.
_SESSION_METADATA_KEYS = ("channel",)


def _session_metadata(metadata: dict[str, Any]) -> dict[str, Any] | None:
    kept = {k: metadata[k] for k in _SESSION_METADATA_KEYS if metadata.get(k) is not None}
    return kept or None


def _turn_id(metadata: dict[str, Any], invocation_id: str) -> str:
    """The idempotency key for this turn.

    A caller's own id is what makes a retry recognisable — the invocation id
    is fresh on every attempt, so the fallback only dedupes a redelivery of
    the same in-flight call.
    """
    return _turn.turn_id_of(metadata) or invocation_id
