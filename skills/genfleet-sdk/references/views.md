# Agent Views — Reference

An agent can serve its own web pages (dashboards, editors, pipelines) inside Genfleet. Workspace members open them from the agent's page with no second login: the platform passes the signed-in `Viewer` on every request.

## Declare in `agent.toml`

```toml
[agent]
name = "sales-assistant"
views_app = "sales_views:views"   # module:symbol next to agent.toml

[[views]]
id = "team"                        # lowercase letters, digits, '-'
title = "Sales team"               # tab label (defaults to id)
path = "/team"                     # base path; everything the view loads lives under it
min_role = "admin"                 # owner | admin | member (default admin)
editable = ["assignment_rules.toml"]  # optional: workspace content paths (at most 16)
```

At most 8 views per agent. Requests outside declared `path` prefixes are refused.

## Serve with `genfleet.sdk.views`

```python
from pathlib import Path
from genfleet.sdk.views import Viewer, Views

views = Views(root=Path(__file__).parent)
views.static("/team", "static/team")      # static assets, served without a viewer

@views.route("/team/api/roster")
async def roster(request, viewer: Viewer):
    return {"people": load_roster(), "you": viewer.user_id}

@views.route("/team/api/roster", methods=["POST"], min_role="owner")
async def save(request, viewer: Viewer):
    body = await request.json()
    return {"saved": True}
```

- `static()` serves HTML, JS, CSS and images without requiring a viewer; keep private data in routes.
- The page is served at `path + "/"` (`/team/`); bare `/team` redirects there with 307.
- Always use **relative URLs** (`app.js`, `api/roster`, `../other/`) for your own files and routes. The only absolute URL is the platform client script `/__gf/view.js`.
- `@views.route` injects `Viewer(user_id, role, view)`, returning 401 when no viewer is present and 403 when the viewer's role is below `min_role`.
- If you bring your own FastAPI/Starlette app, read the viewer with `viewer_from_headers(request.headers)` (reads `x-genfleet-viewer-id`, `x-genfleet-viewer-role`, `x-genfleet-view`).

## Client page rules

```html
<!doctype html>
<link rel="stylesheet" href="app.css">
<script src="/__gf/view.js"></script>
<script src="app.js"></script>
```

- Fetch routes via `genfleet.fetch("api/roster", init)` — it attaches the viewer's short-lived credential and refuses URLs outside the view.
- `genfleet.ready()` resolves once signed in; `genfleet.navigate(path)` asks Genfleet to navigate to a platform page.
- **Opaque origin**: no cookies, `localStorage`, `sessionStorage`, or IndexedDB. Keep state in memory or save via routes.
- **Strict CSP**: no inline `<script>` or `<style>`, and no external CDN scripts/fonts/images. Ship JS and CSS as separate static files.

## Editing workspace content

Files listed in `[[views]].editable` (max 16 paths, max 256 KiB UTF-8 each) are served by the platform at relative URL `__gf/content`:

```js
const res = await genfleet.fetch("__gf/content?path=assignment_rules.toml");
const { basedOn, text } = await res.json();

await genfleet.fetch(`__gf/content?path=assignment_rules.toml&basedOn=${basedOn}`, {
  method: "PUT",
  body: newText,
});
```

Only workspace owners and admins can save; a stale `basedOn` returns `409 {error: "content_stale"}`.

## Local dev server

```bash
pip install "genfleet-sdk[serve]"
python -m genfleet.sdk.views sales_views:views --role admin --view team
```

Serves on `http://127.0.0.1:8765/team/` with the same opaque-origin CSP and header filtering as Genfleet. In tests, use `dev_app(views, viewer=Viewer(...))` or `dev_server(...)`.
