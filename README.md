# Outward Tree Explorer

Base-URL-only outward tree search that builds a replay-oriented graph of clickable and fillable elements on HTML pages. It is designed to run with BrowserGym's free exploration task (or any Playwright-backed driver) and keeps the environment isolated via `uv`.

## Why
- Start from a single base URL and fan out with a bounded tree search.
- Deduplicate pages by URL normalization and DOM fingerprints instead of attempting to exhaust the whole site.
- Extract actionable UI elements (clicks, type targets) with heuristics plus optional LLM ranking.
- Produce a replay graph that records how to reach each page and the actions taken.

## Quickstart
```bash
cd /Users/hzy/Documents/codes/agent/outward_tree_explorer

# 1) create an isolated env
uv venv .venv
source .venv/bin/activate

# 2) install base deps
uv sync

# 3) optionally enable BrowserGym (uses local clone to avoid network fetches)
uv pip install browsergym-core "gymnasium>=0.29" "playwright>=1.44"
playwright install chromium  # if not already installed

# 4) (optional) generate storage_state with WebArena auto-login
uv run python -m outward_tree_explorer.scripts.prepare_storage_state \
  --site shopping_admin \
  --output auth/shopping_admin_state.json \
  --export /Users/hzy/Documents/codes/export.sh

# 5) run a bounded outward search
uv run outward-search --base-url "http://52.15.66.76:4399" --max-depth 2 --per-page 4
```

The script emits a JSON graph at `outputs/outward_graph.json` by default and prints a short summary.

## Design Notes
- **Dedup**: URLs normalized (strip query fragments) + DOM hash after removing scripts/styles. This avoids re-exploring templated pages or loops.
- **Clickable detection**: anchors, buttons, role=button, inputs of button-like types, elements with handlers, and elements with `tabindex>=0`. Fill targets include text-like inputs, textareas, and contenteditable nodes.
- **Tree policy**: frontier-based BFS with caps on depth, total nodes, and per-page actions. Optional LLM hook can rank actions using the surrounding text and visible labels.
- **Model API hook**: `LLMPolicy` accepts a callable so you can plug in your preferred API (OpenAI, vLLM, etc.). No network calls are hardcoded.
- **Browser driver**: `BrowserGymRunner` wraps the open-ended task; `PlaywrightLikeDriver` ABC can be implemented with other drivers if needed.
- **Auth/Proxies**: Both drivers can reuse Playwright `storage_state` (BrowserGym via `pw_context_kwargs`, HTTP via cookie injection); `httpx[socks]` installed by default for proxy-friendly requests. Use `python -m outward_tree_explorer.scripts.prepare_storage_state` to auto-login via WebArenaInstance and save cookies.

## Layout
- `pyproject.toml` — uv-managed isolated project definition.
- `src/outward_tree_explorer/` — core library (graph builder, dedup, click extraction, policy, runner).
- `scripts/run_outward_search.py` — CLI entry to launch a crawl from a base URL.

## Notes on limits
- The search is purposely budgeted; increase `--max-nodes`, `--max-depth`, or `--per-page` for wider coverage.
- If your model or driver needs credentials, implement `LLMPolicy` and `TextProvider` hooks in `policy.py` to inject them safely.
- BrowserGym must already be set up locally (see `/Users/hzy/Documents/codes/remote/3128/new/BrowserGym/README.md`).
