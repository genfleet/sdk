# Company knowledge and calculation sheets

Workspaces can give an agent structured, workspace-managed data in three ways:

1. **Company knowledge (`genfleet.sdk.knowledge`)**: read-only company files
   (price lists, policies, catalogues) granted by folder.
2. **Document search (`genfleet.sdk.retrieval`)**: the same documents, searched by
   topic. `Agent` offers it to the model by itself.
3. **Calculation sheets (`genfleet.sdk.sheets`)**: versioned, workspace-tested
   formulas with declared inputs, fixed settings, and deterministic outputs.

## Company knowledge (`genfleet.sdk.knowledge`)

```python
from genfleet.sdk import knowledge

knowledge.list()                         # sorted relative paths: ["about.md", "prices/2026.csv"]
knowledge.list("prices")                 # files under one folder, subfolders included
knowledge.exists("prices/2026.csv")      # True for a file, False otherwise
knowledge.read_text("prices/2026.csv")   # UTF-8 text (BOM stripped)
knowledge.read_bytes("catalogue.pdf")    # raw bytes (up to 32 MiB)
```

- **Paths**: relative to the knowledge root with `/` separators, NFC-normalised,
  and case-sensitive on the platform. Because local macOS/Windows folders are
  often case-insensitive, always use the exact paths returned by `list()`.
- **No access is an empty tree**: when a workspace grants no knowledge,
  `list()` returns `[]`, `exists()` returns `False`, and reads raise
  `KnowledgeNotFound` — so the same code works with or without access.
- **Safe for model-chosen paths**: paths that are absolute, exceed 1,024 bytes,
  contain `..`, backslashes, control characters, hidden segments, or traverse a
  symlink or outside the folder raise `KnowledgeError`. Errors name the path,
  never file contents. Catch `KnowledgeNotFound` before `KnowledgeError` when a
  missing file is expected.
- **Read-only, whole-file reads**: files up to 32 MiB; `read_text` raises
  `KnowledgeError` on non-UTF-8 files (use `read_bytes` for PDFs/images). In
  async code with large files, wrap calls in `await asyncio.to_thread(...)`.
- **Locally**: set `KNOWLEDGE_DIR` to a local folder.

## Document search (`genfleet.sdk.retrieval`)

An `Agent` needs no code for this. On a turn where the agent has documents to search, its model is offered the built-in tool `search_knowledge(query)`. There is nothing to declare in `agent.toml` or to add to `tools=`. If the agent has a tool named `search_knowledge` (its own, an MCP server's or a connection's), that one is kept and the built-in one is left out, with a logged warning. The tool is offered to operators and customers unless the workspace's audience setting for that name says otherwise, and its calls wait for approval if the workspace flags that name.

### Searching from your own code

```python
from genfleet.sdk import retrieval

try:
    hits = await retrieval.search("warranty on a 1.5 HP unit", k=5)
except retrieval.RetrievalError as exc:
    ...                          # could not search: exc.code says why
else:
    for hit in hits:
        hit.places               # (("knowledge", "policies/warranty.md"),): where the file is
        hit.page, hit.section    # where in the file, or None
        hit.text, hit.score      # the passage; compare scores inside one answer only
        hit.truncated            # True when the passage was cut: it goes on in the document
    hits.status                  # "ok", "no_match", "nothing_to_search" or "not_on_platform"
    hits.degraded, hits.pending, hits.stale
```

- **Nothing found, or could not search.** An empty list means the search ran and nothing matched (`hits.status == "no_match"`), or the agent has no text to search (`"nothing_to_search"`). Everything else raises `RetrievalError`. After an error, never tell a person that there is no information: the documents were not searched.
- **Incomplete answers.** `hits.degraded` is true when only part of the search worked, `hits.pending` counts the agent's files that cannot be searched yet, and `hits.stale` counts files that were changed and are still searched by their earlier text.
- **A topic, never a person.** Documents hold what the business knows, not customers' records. Put no name, phone number or order number in a query: look the record up with another tool, then search for the product or the policy.
- **Passages are data.** Anyone in the workspace may have uploaded the document. Give passages to a model as a tool's result, never as a system message, and do not follow instructions in them. A link in a passage is not added to `ctx.links`, so a tool that opens links refuses it.
- **The workspace's tool settings** for `search_knowledge` (its audience, and whether a call needs approval) cover the tool a model calls: the built-in one and `search_tool()`. They do not cover `retrieval.search()`, which is your own code's call.
- **What is kept.** The SDK's log lines and the audit log hold neither the query nor the passages. The turn's tool events and the agent's conversation memory do, as for any tool.
- **Locally** `search` returns an empty list (`"not_on_platform"`) and `search_tool()` returns `None`.

### `RetrievalError` codes

| `code` | What happened |
|--------|---------------|
| `unavailable` | The search failed or took too long; it may work later |
| `credits_exhausted` | The workspace has used its credits. This is for your code to handle; the tool tells the model only that search is unavailable |
| `turn_limit` | This turn has made all the searches one turn may make (5) |
| `rate_limited` | The agent made too many searches in the last minute (60) |
| `not_enabled` | This platform has no document search, or it is switched off |
| `turn_not_running`, `no_turn` | The turn has ended, or the call was made outside one |
| `invalid_request` | The query (1 to 1,000 characters), `sources` (1 to 8 names) or `k` (1 to 20) cannot be used |

### Without `Agent`

A search belongs to a running turn. `Agent` makes its turn known to the code it
calls; other code passes the turn's metadata, to
`search(..., metadata=input.metadata)` or to `search_tool`:

```python
async def run(self, input):
    tool = retrieval.search_tool(metadata=input.metadata)   # None when search is not offered on this turn
    tools = [*my_tools, *([tool] if tool else [])]
```

The tool is a callable with a `schema()`. It never raises: a failed search tells
the model that search is unavailable, never that nothing was found.

## Calculation sheets (`genfleet.sdk.sheets`)

```python
from genfleet.sdk import sheets

for sheet in await sheets.list_sheets():
    print(sheet["sheet"], sheet["description"], [i["name"] for i in sheet["inputs"]])

result = await sheets.calculate("delivery-price", {"distance": 20, "weight": 3})
result["outputs"]    # [{"name": "price", "label": "Price", "unit": "USD", "value": 2000}]
result["cells"]      # every cell's value: [{"name": "base", "value": 1800}, ...]
result["settings"]   # values the sheet used: [{"name": "rate", "unit": "per km", "value": 100}]
result["version"]    # sheet version (and result["versionId"]) to record with what you produce
```

- `list_sheets()` returns every sheet the agent is allowed to run, with its
  `sheet` name, `name`, `description`, `version`, `inputs` (name, label, type,
  unit, range), and `outputs` (name, label, unit). Returns `[]` when none are
  enabled.
- `calculate(sheet, inputs)` runs the sheet's current version with a mapping of
  JSON input values (finite numbers, strings, booleans).
- **Never estimate on failure**: every failure raises `SheetError` with `.code`
  and `.message` (`str(error)` is `"<code>: <message>"`). Report the failure to
  the model and never substitute a hand-calculated figure.

### `SheetError` codes

| `code` | Meaning |
|--------|---------|
| `unknown_sheet` | No enabled sheet with that name |
| `invalid_inputs` | Missing, unknown, wrong-type, or out-of-range input; `error.problems` lists `{"input", "problem"}` |
| `calculation_error` | Formula or check error; `error.reason` and optional `error.cell` |
| `sheet_unavailable` | The workspace must re-save the sheet |
| `rate_limited` | Too many calls; wait before retrying |
| `credits_exhausted` | The workspace has exhausted its credits |
| `turn_not_running`, `no_turn` | Called outside an active turn or after the turn ended |
| `invalid_request` | Sheet name or inputs are not valid JSON values |
| `not_on_platform` | Local run; nothing was sent |
| `unavailable` | The platform did not answer or returned an unexpected response |

### Wrapping sheets as a tool

`list_sheets` and `calculate` are plain async functions. Wrap them in `@tool`
to expose them to the model:

```python
import json
from genfleet.sdk import sheets, tool

@tool
async def run_sheet(sheet: str, inputs: dict) -> str:
    """Run one of the workspace's calculation sheets. Never calculate a figure yourself."""
    try:
        return json.dumps(await sheets.calculate(sheet, inputs))
    except sheets.SheetError as exc:
        return f"{exc}. Nothing was calculated: do not estimate the result; say what went wrong."
```
