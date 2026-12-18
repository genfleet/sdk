# Company knowledge and calculation sheets

Workspaces can give an agent structured, workspace-managed data in two ways:

1. **Company knowledge (`genfleet.sdk.knowledge`)**: read-only company files
   (price lists, policies, catalogues) granted by folder.
2. **Calculation sheets (`genfleet.sdk.sheets`)**: versioned, workspace-tested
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
