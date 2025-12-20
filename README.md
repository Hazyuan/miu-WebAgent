# WebTraverse

Parallel, outward tree exploration from a single base URL that produces a replayable graph of UI states. The pipeline runs in two stages (base + fine-grained), deduplicates pages via DOM/AXTree fingerprints, and can use LLMs to rank actions when desired.

## Highlights
- Parallel-only expansion for both stages; set `concurrency` to scale workers.
- Dedup strategies: `dom`, `url`, `both`, or `axtree` (fine-grained).
- Click/type/navigation extraction with optional LLM ranking (`category-llm` or `llm_action`).
- Artifacts on disk: replay graph JSON, per-node snapshots, prompts, selection state, stats.
- Staged or iterative runs: base (URL-level) followed by fine-grained (AXTree-state) expansion.

## Install
```bash
uv venv .venv
source .venv/bin/activate
uv sync
```
Optional: copy `.env.example` to `.env` and set credentials (e.g., `OPENAI_API_KEY`, proxy, base URLs). All CLIs load `.env` automatically.

## Quickstart: single-stage base search
Runs outward exploration from one URL using the parallel explorer.
```bash
uv run webtraverse-search \
  --base-url "http://52.15.66.76:7770/" \
  --driver scriptenv \
  --storage-state /path/to/auth.json \
  --max-depth 3 --max-nodes 64 --per-page 8 \
  --dedup-mode both \
  --concurrency 4
```
Artifacts land under `outputs/<site_timestamp>/`.

## Staged run (base + fine-grained)
Edit `run_staged.yaml` (or any YAML in `configs/`) and run:
```bash
uv run webtraverse-search --config run_staged.yaml
```
Override config keys inline:
```bash
uv run webtraverse-search --config run_staged.yaml \
  --set run.run_id="shopping_$(date +%Y%m%d_%H%M%S)" \
  --set run.driver.storage_state="/path/to/auth.json" \
  --set run.stages.0.explore.concurrency=8 \
  --set run.stages.1.explore.concurrency=8
```

## Iterative base + fine loops
Use the iterative runner to alternate stages for multiple rounds (example config already parallel):
```bash
python -m webtraverse.scripts.run_iterative \
  --config configs/shopping_scriptenv_iter.yaml \
  --set run.driver.storage_state="/path/to/auth.json"
```

## Outputs
Each stage directory (e.g., `outputs/<run_id>/<stage_name>/`) contains:
- `outward_graph.json`: replay graph (nodes + edges).
- `nodes.jsonl` / `edges.jsonl`: flattened records.
- `node_library/`: per-node HTML/AXTree/metadata.
- `stats.json`: token usage, depth, counts, stage stats.
- `selection_state.json`: visit/explored/unclickable hashes.
- `prompts.jsonl` (fine-grained): LLM prompts/responses.
- `graph.html`: optional visualization if generated.

## Config anatomy (YAML)
Root `run` keys:
- `base_url`, `output_root`, `run_id`
- `driver`: `mode` (`http`|`playwright`|`browsergym`|`scriptenv`), `storage_state`, `timeout_ms`
- `prompts`: `prompts_dir`, `prompt_overrides`, `prompt_site`
- `annotate`: enable QA/semantics (requires LLM)
- `stages`: list of stage blocks:
  - `name`
  - `seed_graph` (only for fine-grained stage)
  - `seed_selector` (`frontier_diverse`, `all_diverse`, etc.), `seed_limit`
  - `explore`: `max_depth`, `max_nodes`, `per_page` or `per_node`, `dedup_mode`, `concurrency`
  - `policy`: `name` (`heuristic`, `category-llm`, `llm_action`), `model`, `max_per_category`

## How exploration works
- **Base stage**: URL-level expansion with DOM fingerprint dedup. Actions per page capped by `per_page`. Only targets within the allowed host are kept.
- **Fine-grained stage**: Seeds come from a prior graph; AXTree fingerprint dedup treats each accessibility state as a node. Actions per node capped by `per_node`. Reused states create edges instead of duplicate nodes.
- Both stages run a parallel worker pool and stop on `max_depth` or `max_nodes`.

## Useful scripts
- `webtraverse-search` (or `outward-search`): single run from CLI or YAML.
- `webtraverse-base`, `webtraverse-fine`: stage-specific shims.
- `python -m webtraverse.scripts.run_iterative`: multi-iteration loops.
- `python -m webtraverse.scripts.auto_login`: capture auth cookies.
- `python -m webtraverse.scripts.rebuild_from_node_library`: rebuild graph from saved nodes.
- `python -m webtraverse.scripts.visualize_graph`: emit `graph.html` for an existing graph.
- `python -m webtraverse.scripts.synthesize_tasks`: generate tasks from a graph/node library.

## Driver and policy notes
- Drivers: `http` (lightweight), `playwright`, `browsergym`, `scriptenv` (ScriptBrowserEnv with rich AX trees). For Playwright/script env, pass `storage_state` to reuse login.
- Policies: `heuristic` (no LLM), `category-llm` (LLM groups actions by semantic category), `llm_action` (LLM scores actions directly). Set `OPENAI_API_KEY` for LLM policies.

## Repo layout
- `src/webtraverse/core`: graph, dedup, fingerprints.
- `src/webtraverse/pipeline`: explorers (base + fine-grained), staged/iterative runners.
- `src/webtraverse/policy`: action ranking strategies.
- `src/webtraverse/extractors`: interaction extraction from HTML/AXTree.
- `src/webtraverse/drivers`: HTTP/Playwright/BrowserGym/ScriptEnv backends.
- `src/webtraverse/prompts`: prompt templates and builders.
- `src/webtraverse/scripts`: CLIs for login, runs, visualization, dataset synthesis.

## Tips
- Always set `concurrency` > 1 for speed; explorers are parallel-only.
- Keep `max_nodes` modest when debugging; use `--clean-output` only with auto paths.
- For fine-grained runs, ensure AXTree data is available (ScriptEnv/Playwright with accessibility).
