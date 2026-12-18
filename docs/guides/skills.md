# Runtime skills

`Skill` holds versioned procedural instructions that the model loads on demand.
The system prompt lists each visible skill's `name` and `description`; when a
task matches, the model calls the built-in `read_skill(name)` tool (or
`read_skill(name, path="references/guide.md")`) to load the full instructions
for that turn.

- Skill bodies are **not** copied into audit results, tool events, or saved
  conversation memory.
- Skills **never grant tool access** — existing tool audience rules still apply.
- Do not put secrets in skill instructions.

## Inline and file-based skills

```python
from genfleet.sdk import Agent, Skill

agent = Agent(
    role="You are a helpful assistant.",
    model={"model": "openai/gpt-4o-mini", "api_key": "..."},
    skills=[
        Skill(
            name="concise",
            version="1",
            description="Give short answers",
            instructions="Answer in one sentence unless the user asks for detail.",
        ),
        Skill.from_file("skills/triage/SKILL.md"),
    ],
)
```

`Skill.from_file("SKILL.md")` parses simple YAML frontmatter (`name`,
`description`, optional `version`) followed by Markdown instructions. File
contents are snapshotted when the agent is constructed.

## Loading skills from a repository

Pass a GitHub handle (`owner/repo@<40-char-commit>`), HTTPS Git URL, or local
`Path`. The SDK discovers `SKILL.md` files in root folders and under `skills/`,
`.agents/skills/`, `.claude/skills/`, `.cursor/skills/`, and `agent/skills/`
(up to 3 levels deep), along with text files under each skill's `references/`.

```python
from genfleet.sdk import Agent, discover_skills, load_skills

repo = "your-org/skills"

# Inspect available skills (returns list[SkillOption])
for option in discover_skills(repo):
    print(option.name, "—", option.description)

# Snapshot selected skills (omit names= to load all)
selected = load_skills(repo, names=["handoff", "triage"])

agent = Agent(
    role="You are a helpful assistant.",
    model={"model": "openai/gpt-4o-mini", "api_key": "..."},
    skills=selected,
)
```

You can also pass a pinned repository directly to `Agent(skills=...)`:

```python
agent = Agent(
    role="You are a helpful assistant.",
    model={"model": "openai/gpt-4o-mini", "api_key": "..."},
    skills=["your-org/skills@<40-character-commit>"],
)
```

### Pinning, deployment, and event-loop notes

- **Pin commits**: direct remote sources in `Agent(skills=...)` must end in
  `@<40-character-commit>`. Note that GitHub can serve a commit from any fork
  in a repository's network under `owner/repo@<commit>` — pin a commit you have
  reviewed, or snapshot the `Skill` objects at build time and package them with
  your agent.
- **Loading blocks**: `Agent(...)`, `discover_skills`, and `load_skills` run
  `git` synchronously (up to 120 seconds, with `GIT_LFS_SKIP_SMUDGE=1`). Construct
  the agent before starting an async event loop, or wrap discovery/loading in
  `await asyncio.to_thread(...)`.
- Repository scripts and code are never executed by the loader.

## Audiences

Skills default to the `operator` audience. To offer a skill to customers as
well:

```python
Skill(
    name="returns",
    description="Explain the return policy",
    instructions="...",
    audiences={"operator", "customer"},
)
```

On the platform, workspace owners can override per-skill audiences using the
`skill:<name>` key or disable `read_skill`.
