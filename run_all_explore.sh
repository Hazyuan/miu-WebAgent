#!/usr/bin/env bash
set -euo pipefail

cd /Users/hzy/Documents/codes/agent/WebTraverse

BASE="http://52.15.66.76"
PROMPTS="src/webtraverse/prompts/templates"
TIMEOUT=120000
DEPTH=5
NODES=150
PER=10
MODEL="gpt-4o-mini"

# entries: name|full_url|storage_state (empty if none)
declare -a SITES=(
  "shopping|${BASE}:7770|../../test/.auth/shopping_state.json"
  "shopping_admin|${BASE}:7780/admin|../../test/.auth/shopping_admin_state.json"
  "reddit|${BASE}:9999|../../test/.auth/reddit_state.json"
  "gitlab|${BASE}:8023|../../test/.auth/gitlab_state.json"
  "map|${BASE}:3000|"
)

for entry in "${SITES[@]}"; do
  IFS='|' read -r NAME URL STATE <<<"$entry"
  echo "=== Exploring $NAME ($URL) ==="
  CMD=(uv run webtraverse-search
    --driver playwright
    --base-url "$URL"
    --timeout-ms "$TIMEOUT"
    --max-depth "$DEPTH"
    --max-nodes "$NODES"
    --per-page "$PER"
    --annotate
    --annotator-model "$MODEL"
    --prompts-dir "$PROMPTS"
  )
  if [[ -n "$STATE" ]]; then
    CMD+=(--storage-state "$STATE")
  fi
  "${CMD[@]}"
  OUTDIR=$(command ls -1dt --color=never outputs/*/ | head -n1 | sed 's:/*$::')
  uv run python -m webtraverse.scripts.visualize_graph \
    --graph "$OUTDIR/outward_graph.json" \
    --output "$OUTDIR/outward_graph.html"
done
