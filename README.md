# WebTraverse (Outward Tree Explorer)

Base-URL-only outward tree search that builds a replay-oriented graph of clickable and fillable elements on HTML pages. It is designed to run with BrowserGym's free exploration task (or any Playwright-backed driver) and keeps the environment isolated via `uv`.

## Why
- Start from a single base URL and fan out with a bounded tree search.
- Deduplicate pages by URL normalization and DOM fingerprints instead of attempting to exhaust the whole site.
- Extract actionable UI elements (clicks, type targets) with heuristics plus optional LLM ranking.
- Produce a replay graph that records how to reach each page and the actions taken.

## Quickstart
```bash
cd /Users/hzy/Documents/codes/agent/WebTraverse

# 1) create an isolated env
uv venv .venv
source .venv/bin/activate

# 2) install base deps
uv sync

# 3) optionally enable BrowserGym (uses local clone to avoid network fetches)
uv pip install browsergym-core "gymnasium>=0.29" "playwright>=1.44"
playwright install chromium  # if not already installed

# 4) (optional) generate storage_state with WebArena auto-login
uv run python -m webtraverse.scripts.prepare_storage_state \
  --site shopping_admin \
  --output auth/shopping_admin_state.json \
  --export /Users/hzy/Documents/codes/export.sh

# 5) run a bounded outward search
uv run webtraverse-search --base-url "http://52.15.66.76:4399" --max-depth 2 --per-page 4
```

By default, each run is saved under `outputs/<site>_<timestamp>/outward_graph.json` with node artifacts in `outputs/<site>_<timestamp>/node_library/`.

## Usage
- 运行探索（HTTP 驱动 + cookies，自动输出路径）：
  ```bash
  uv run webtraverse-search \
    --base-url "http://52.15.66.76:7770/" \
    --driver http \
    --storage-state /Users/hzy/Documents/codes/test/.auth/shopping_state.json \
    --max-depth 2 --max-nodes 32 --per-page 5 \
    --dedup-mode both
  ```
  - 默认输出目录：`outputs/<host>_<timestamp>/outward_graph.json`，节点库在同级 `node_library/`，节点包含 `meta.json` 与 `page.html`。
  - 如需运行前清理自动目录，可加 `--clean-output`（仅作用于自动路径）。

- 图和节点落盘位置：
  - 图：`outputs/outward_graph.json`（包含 root_url/nodes/edges）。
  - 节点库：`outputs/node_library/node_<id>/meta.json` 与 `page.html`。

- 切换驱动：
  - `--driver http`：快速 GET 导航（需 `--storage-state` 以注入 cookies）。
  - `--driver playwright`：真实点击/输入；可用 `--storage-state` 复用登录态。
  - `--driver browsergym`：基于 BrowserGym 环境。
  - `--driver scriptenv`：基于 SynthAgent 的 ScriptBrowserEnv，返回更丰富的 AXTree（包含 union_bound 等）。

- 使用 LLM 分类限流（减少同类元素）：
  ```bash
  uv run webtraverse-search \
    --base-url "http://52.15.66.76:7770/" \
    --driver http \
    --storage-state /Users/hzy/Documents/codes/test/.auth/shopping_state.json \
    --policy category-llm \
    --llm-model gpt-4o-mini \
    --max-per-category 2 \
    --per-page 6 \
    --max-depth 3 --max-nodes 100 \
    --dedup-mode both
  ```
  需要设置 `OPENAI_API_KEY` 环境变量。`--policy category-llm` 会调用 OpenAI 分类并对每个语义类别截断至 `--max-per-category`，缓解同质商品/按钮重复。

- 常用站点示例命令（可直接粘贴运行）：
  - Shopping（用户站）：同上示例。
  - Shopping Admin（后台，需要 admin cookie）：
    ```bash
    uv run webtraverse-search \
      --base-url "http://52.15.66.76:7780/admin" \
      --driver http \
      --storage-state /Users/hzy/Documents/codes/test/.auth/shopping_admin_state.json \
      --policy category-llm \
      --llm-model gpt-4o-mini \
      --max-per-category 2 \
      --per-page 6 \
      --max-depth 3 --max-nodes 100
    ```
  - Reddit：
    ```bash
    uv run webtraverse-search \
      --base-url "http://52.15.66.76:9999" \
      --driver http \
      --storage-state /Users/hzy/Documents/codes/test/.auth/reddit_state.json \
      --policy category-llm \
      --llm-model gpt-4o-mini \
      --max-per-category 2 \
      --per-page 6 \
      --max-depth 2 --max-nodes 32
    ```
  - GitLab：
    ```bash
    uv run webtraverse-search \
      --base-url "http://52.15.66.76:8023" \
      --driver http \
      --storage-state /Users/hzy/Documents/codes/test/.auth/gitlab_state.json \
      --policy category-llm \
      --llm-model gpt-4o-mini \
      --max-per-category 2 \
      --per-page 6 \
      --max-depth 2 --max-nodes 32
    ```
  - 其他无需登录的站（如地图/百科），去掉 `--storage-state` 即可：
    ```bash
    uv run webtraverse-search \
      --base-url "http://52.15.66.76:3000" \
      --driver http \
      --policy category-llm \
      --llm-model gpt-4o-mini \
      --max-per-category 2 \
      --per-page 6 \
      --max-depth 2 --max-nodes 32
    ```

- 重要参数（主要用于调探索规模）：
  - `--max-depth`、`--max-nodes`、`--per-page` 控制探索广度/深度。
  - `--storage-state` 指向 Playwright storage_state JSON，用于登录 cookie 注入。
  - `--dedup-mode` 选择去重策略：`dom`（默认，仅 DOM 指纹）、`url`、`both`（两者任一重复即跳过）。

## Design Notes
- **Dedup**: URLs normalized (strip query fragments) + DOM hash after removing scripts/styles. This avoids re-exploring templated pages or loops.
- **Clickable detection**: anchors, buttons, role=button, inputs of button-like types, elements with handlers, and elements with `tabindex>=0`. Fill targets include text-like inputs, textareas, and contenteditable nodes.
- **Tree policy**: frontier-based BFS with caps on depth, total nodes, and per-page actions. Optional LLM hook can rank actions using the surrounding text and visible labels.
- **Model API hook**: `LLMPolicy` accepts a callable so you can plug in your preferred API (OpenAI, vLLM, etc.). No network calls are hardcoded.
- **Browser driver**: `BrowserGymRunner` wraps the open-ended task; `PlaywrightLikeDriver` ABC can be implemented with other drivers if needed.
- **Auth/Proxies**: Both drivers can reuse Playwright `storage_state` (BrowserGym via `pw_context_kwargs`, HTTP via cookie injection); `httpx[socks]` installed by default for proxy-friendly requests. Use `python -m webtraverse.scripts.prepare_storage_state` to auto-login via WebArenaInstance and save cookies.

## Layout
- `pyproject.toml` — uv-managed isolated project definition.
- `src/webtraverse/core/` — shared primitives (observation, dedup, fingerprint, selectors, graph).
- `src/webtraverse/drivers/` — BrowserGym/Playwright/HTTP drivers that emit normalized observations.
- `src/webtraverse/extractors/` — DOM & WebArena action extraction (`Interaction`).
- `src/webtraverse/policy/` — heuristic + LLM-based ranking policies.
- `src/webtraverse/pipeline/` — explorer loop and annotation pipeline.
- `src/webtraverse/io/` — persistence helpers for node artifacts.
- `src/webtraverse/cli/` — CLI entrypoints (e.g., `cli/search.py`); legacy `scripts/run_outward_search.py` shims to this.
- `src/webtraverse/prompts/templates/` — prompt templates for QA/action semantics/task synthesis; override via `PromptManager`.

## Notes on limits
- The search is purposely budgeted; increase `--max-nodes`, `--max-depth`, or `--per-page` for wider coverage.
- If your model or driver needs credentials, implement `LLMPolicy` and `TextProvider` hooks in `policy.py` to inject them safely.
- BrowserGym must already be set up locally (see `/Users/hzy/Documents/codes/remote/3128/new/BrowserGym/README.md`).
