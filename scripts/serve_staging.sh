#!/usr/bin/env bash
# Staging launcher — run a COPY of the repo next to production without the two
# instances fighting over ports, indexes, chats, or each other's processes.
#
#   cp -a /workspace/IITH_GST/Giridhar/rag-chatbot /workspace/IITH_GST/Giridhar/rag-chatbot-staging
#   cd /workspace/IITH_GST/Giridhar/rag-chatbot-staging
#   bash scripts/serve_staging.sh                                     # quick tunnel
#   TUNNEL_CONFIG=$HOME/.cloudflared-staging/config.yml bash scripts/serve_staging.sh
#
# Safety rails vs the production instance (do NOT use serve_demo.sh for a copy —
# its pkill kills production's uvicorn and it re-binds :8011):
#   - own PORT (default 8012); kills only a previous instance of THIS port
#   - exports $PWD-absolute store paths so a stale .env cannot point the copy at
#     production's embedded qdrant (single-writer — opening it from two processes
#     is how indexes get corrupted)
#   - own data/chats.json — staging testers don't write into production history
#   - RERANK_DEVICE defaults to cpu: the H100 is ~90/95 GB full with vLLM +
#     production's models; a second GPU copy risks OOM (RERANK_DEVICE=cuda to override)
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PORT="${PORT:-8012}"
if [ "$PORT" = "8011" ]; then
  echo "ERROR: 8011 is production's port. Pick another (default 8012)."; exit 1
fi
pkill -f "uvicorn.*--port $PORT" 2>/dev/null || true
sleep 1

# optional: rebuild the UI for the code under test (new deps need install)
if [ "${BUILD:-0}" = "1" ]; then
  (cd frontend && npm install --no-audit --no-fund && npm run build) || exit 1
fi

# pin EVERY store to THIS copy — env exports beat .env (load_dotenv never overrides)
export QDRANT_PATH="$PWD/qdrant_data"
export GST_DATA_DIR="$PWD/data"
export CHATS_PATH="$PWD/data/chats.json"
if [ -d "$PWD/qdrant_data_cases" ]; then
  export QDRANT_PATH_REF="$PWD/qdrant_data_cases"
else
  export QDRANT_PATH_REF=""
fi
if [ -f "$PWD/case_graph.json" ]; then export CASE_GRAPH_PATH="$PWD/case_graph.json"; fi
unset QDRANT_URL
export RERANK_DEVICE="${RERANK_DEVICE:-cpu}"

# login gate, same convention as serve_demo.sh
export APP_USERNAME="${APP_USERNAME:-admin}"
export APP_SECRET="${APP_SECRET:-staging-$(hostname)-$(date +%s)}"
if [ -z "${APP_PASSWORD:-}" ]; then
  echo "!! WARNING: APP_PASSWORD not set -> login gate OFF on the staging URL."
fi

# the COPY's venv, via `python -m`: the copied .venv/bin/uvicorn keeps a shebang
# pointing at the ORIGINAL clone's path and would silently run production's
# site-packages — `python -m uvicorn` resolves against this copy.
PY="$PWD/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "ERROR: no .venv in $PWD — run scripts/server_setup.sh here first."; exit 1
fi

echo "starting staging uvicorn on :$PORT ..."
"$PY" -m uvicorn gst_rag.api.main:app --host 0.0.0.0 --port "$PORT" \
  > "$PWD/uvicorn-staging.log" 2>&1 &
UVI=$!

echo "waiting for health ..."
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  [ "$code" = "200" ] && break
  if ! kill -0 "$UVI" 2>/dev/null; then
    echo "uvicorn died — log:"; tail -20 "$PWD/uvicorn-staging.log"; exit 1
  fi
  sleep 2
done
chunks=$(curl -s "http://127.0.0.1:$PORT/health" \
  | "$PY" -c "import sys,json;print(json.load(sys.stdin)['indexed_chunks'])" 2>/dev/null || echo "?")
echo "staging healthy on 127.0.0.1:$PORT  (indexed_chunks=$chunks)"

export PATH="$HOME/bin:$PATH"
if [ -n "${TUNNEL_CONFIG:-}" ]; then
  echo "starting NAMED tunnel from $TUNNEL_CONFIG (Ctrl-C stops everything) ..."
  cloudflared tunnel --config "$TUNNEL_CONFIG" run
elif command -v cloudflared >/dev/null 2>&1; then
  echo "no TUNNEL_CONFIG set — starting a QUICK tunnel (random trycloudflare.com URL) ..."
  cloudflared tunnel --url "http://127.0.0.1:$PORT"
else
  echo "cloudflared not found — staging stays local on :$PORT (Ctrl-C to stop)."
  wait "$UVI"
fi

echo "stopping staging uvicorn ..."
kill "$UVI" 2>/dev/null || true
