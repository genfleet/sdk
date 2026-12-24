# Files and media parts

A turn is a list of typed parts: `AgentInput.parts` and `AgentOutput.parts`
hold `TextPart`, `ImagePart`, `AudioPart`, `VideoPart`, and `FilePart`
(unioned as `Part`, with media types unioned as `MediaPart`).

`AgentInput.message` and `AgentOutput.content` stay the turn's text, so a
text-only agent needs no changes.

## Declaring accepted file types

Text is always accepted; files are refused unless declared via `accepts=`:

```python
from genfleet.sdk import Agent
from genfleet.sdk.serve import serve

agent = Agent(
    role="You read invoices and receipts.",
    model={"model": "openai/gpt-4o-mini", "api_key": "...", "vision": True},
    accepts=["image/*", "application/pdf"],
)

serve(agent, name="invoices")
```

- **In code**: pass `accepts=[...]` to `Agent` (or set `accepted_input_types`
  on a custom `AgentProtocol`, or override per app with
  `serve(accepted_input_types=...)`).
- **On the platform**: declare the same types in `agent.toml` under
  `[agent] accepts = ["image/*", "application/pdf"]` (at most 20 MIME patterns).
  A workspace can allow customers to send files to the agent only when at least
  one type is declared there. See the [`agent.toml` reference](manifest.md).
- **Refusals**: over A2A, a file of an undeclared type is refused with
  `ContentTypeNotSupported` (`-32005`). Direct `Agent.run` raises
  `UnsupportedInput`.
- **Pictures from a conversation**: an agent that declares nothing still takes
  a picture the platform puts on a customer conversation's turn: `image/webp`
  with a `genfleet-file:` reference. An inline image, or one at any other
  `uri`, is refused. An agent that declares types takes only those, so list
  `image/webp` or `image/*` to get these pictures too. `Agent(accepts=[])` is
  the same as leaving it out; `serve(accepted_input_types=[])` makes the app
  text-only.
- **Returning files**: return media parts in `AgentOutput.parts` and declare
  their types with an `output_types` attribute or `serve(output_types=...)`.

## Building parts

Every media part carries `mime_type`, `name` (display name — directories and
control characters are stripped), `size`, and either inline bytes (`data`, at
most `MAX_INLINE_BYTES` = 1 MiB) or a reference (`uri`).

Use `part_for(mime_type, data=... | uri=...)` to construct the matching part
class automatically:

```python
from genfleet.sdk import part_for

img = part_for("image/png", data=png_bytes, name="receipt.png")
pdf = part_for("application/pdf", uri="genfleet-file:abc123", name="invoice.pdf")
```

## Vision and non-image files

`ModelConfig["vision"]` says whether the model takes images: `True` sends them,
`False` never does. Left out, the platform's word on the turn decides
(`metadata["genfleet.model_vision"]`), but only when the agent's model calls go
through the model client installed on the platform. For a direct provider
(`openai/…`, `anthropic/…`, `gemini/…`, `openrouter/…`) or a client you pass as
`model_client=`, set `vision` yourself. When images are sent:

- `Agent` sends PNG, JPEG, GIF, and WebP images (up to 5 MiB each) to the model
  as images, within `max_images_per_turn` (default `8`) and
  `max_image_bytes_per_turn` (default `20 MiB`).
- Repeated references or identical inline bytes are read once and reused.
- Magic bytes must match the declared MIME type.
- Every other file (and any image over the limits or unreadable) is described
  to the model in one line (kind, name, type, size); its bytes never enter the
  prompt or conversation memory.

If a call with images fails with the error code `unsupported_capability` before
any of the answer arrived, `Agent` repeats it once with the images described
instead, and leaves them out for the rest of the turn. Any other error ends the
turn, including a direct provider's own error about images. A `ModelClient` of
your own signals this with `code`, or `error.code`, on the exception it raises.

## Reading file references (`FileResolver` & `PlatformFileResolver`)

The SDK never fetches a URL itself. A part with a `uri` is read through a
`FileResolver` using `read_part(part, resolver=..., max_bytes=...)`:

- **`PlatformFileResolver`**: automatically selected by `Agent` on the platform
  when no `files=` resolver is passed. Handles `genfleet-file:` references by
  asking the platform for bytes scoped to the running turn. Anything
  disallowed, missing, or unknown raises `FileNotFound`.
- **`InMemoryFileResolver`**: local in-memory resolver for tests
  (`put(data, mime_type=..., ttl=..., session_id=...)`).

### File access errors

| Exception | Meaning |
|-----------|---------|
| `FileAccessError` | Base class for all file reference errors |
| `FileNotFound` | File does not exist or the current turn is not allowed to read it |
| `FileExpired` | File reference has expired (HTTP 410) |
| `FileTooLarge` | File exceeds `max_bytes` (HTTP 413) |
| `UnsupportedReference` | No resolver handles the reference's URI scheme |

## Listing a customer's files (`genfleet.sdk.platform_files`)

During a customer conversation turn on the platform, an agent can list files
that the customer has sent (including files from earlier turns, newest first,
up to 50) and read any of them:

```python
from genfleet.sdk.platform_files import customer_files, read_customer_file

for f in await customer_files():
    # CustomerFile(uri, name, mime_type, size, received_at)
    if f.mime_type == "application/pdf":
        data = await read_customer_file(f.uri, max_bytes=5_000_000)
```

Outside a customer turn, without permission to read customers' files, or when
running locally, `customer_files()` returns `[]`.
