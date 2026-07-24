#!/usr/bin/env bash
# All-in-one launcher for the IITH H100 box: git pull (code only) -> serve API+UI on :8011
# -> form the cloudflared tunnel. One script, one terminal. Ctrl-C stops everything.
#
#   bash scripts/serve_h100.sh                     # pull, serve, named tunnel (gst.jaypokale.me)
#   TUNNEL="" bash scripts/serve_h100.sh           # quick ephemeral trycloudflare URL instead
#   GIT_PULL=0 bash scripts/serve_h100.sh          # don't pull, just serve
#
# One-time prerequisites:
#   bash scripts/setup_env.sh                       # builds .venv with a REAL embedder
#   cp deploy/env.server.example .env               # and set APP_USERNAME / APP_PASSWORD in it
#   named tunnel: paste creds into ~/.cloudflared/  (cert.pem, <tunnel-id>.json, config.yml)
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---------------- config (override via env, or set APP_* in .env) ----------------
PORT="${PORT:-8011}"
TUNNEL="${TUNNEL-gst-demo}"       # named tunnel for gst.jaypokale.me; set TUNNEL="" for a quick URL
GIT_PULL="${GIT_PULL:-1}"
# cloudflared creds live NEXT TO the repo (in /Giridhar), not in ~/. Put cert.pem,
# <tunnel-id>.json and config.yml here. Override with CF_CONFIG_DIR.
CF_CONFIG_DIR="${CF_CONFIG_DIR:-$(dirname "$PWD")/.cloudflared}"

# read a var from the environment, else from .env — so APP_* work whether exported or in .env
envget() {
  local k="$1" v=""
  v="$(printenv "$k" 2>/dev/null || true)"
  if [ -z "$v" ] && [ -f .env ]; then
    v="$(grep -E "^${k}=" .env | tail -1 | cut -d= -f2- | tr -d '\r')"
  fi
  printf '%s' "$v"
}
export APP_USERNAME="$(envget APP_USERNAME)"; export APP_USERNAME="${APP_USERNAME:-admin}"
export APP_PASSWORD="$(envget APP_PASSWORD)"
export APP_SECRET="$(envget APP_SECRET)"; export APP_SECRET="${APP_SECRET:-gst-$(hostname)-change-me}"

# ---------------- git pull (CODE ONLY — never touches qdrant_data / .env / data) ----------------
if [ "$GIT_PULL" = "1" ] && [ -d .git ]; then
  echo "==> updating code from origin/main (index + .env left alone) ..."
  git fetch --quiet origin 2>/dev/null && \
    git checkout origin/main -- scripts gst_rag frontend/src frontend/package.json \
      deploy docs configs requirements.txt requirements-ml.txt pyproject.toml Makefile 2>/dev/null \
    && echo "   code updated." || echo "   (git update skipped — offline or paths diverged; using current code)"
fi

# ---------------- venv + .env ----------------
[ -x .venv/bin/python ] || { echo "!! no .venv — run once:  bash scripts/setup_env.sh"; exit 1; }
# shellcheck disable=SC1091
source .venv/bin/activate
[ -f .env ] || { echo "!! no .env — cp deploy/env.server.example .env  (then set APP_PASSWORD)"; exit 1; }

# ---------------- GPU + vLLM checks ----------------
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "==> GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
  echo "!! no GPU visible — models on CPU (slow)."
fi
echo "==> checking vLLM at 127.0.0.1:8001 ..."
if curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8001/v1/models 2>/dev/null | grep -qE "200|401"; then
  echo "==> vLLM up."
else
  echo "!! WARNING: vLLM not answering on 127.0.0.1:8001 — answers will be STUBBED until it's up."
  echo "   start it:  source /workspace/IITH_GST/Subbareddy/mayank/vllm_qwen36/.venv/bin/activate && \\"
  echo "              bash /workspace/IITH_GST/Subbareddy/mayank/vllm_qwen36/serve.sh"
fi

# ---------------- login gate ----------------
if [ -z "${APP_PASSWORD:-}" ]; then
  echo "!! APP_PASSWORD empty -> login gate OFF (public URL is OPEN). Set APP_PASSWORD in .env."
else
  echo "==> login gate ON (user=$APP_USERNAME)"
fi

# ---------------- frontend build if missing ----------------
if [ ! -f frontend/dist/index.html ] && command -v npm >/dev/null 2>&1; then
  echo "==> building frontend ..."
  (cd frontend && npm install && npm run build) || echo "   (frontend build failed — API still serves)"
fi

# ---------------- uvicorn ----------------
pkill -f "uvicorn gst_rag.api" 2>/dev/null || true
sleep 1
echo "==> starting uvicorn on 0.0.0.0:$PORT ..."
uvicorn gst_rag.api.main:app --host 0.0.0.0 --port "$PORT" > uvicorn.log 2>&1 &
UVI=$!
# make sure uvicorn dies when this script does (Ctrl-C, or the tunnel exiting)
trap 'echo; echo "==> stopping uvicorn (pid $UVI) ..."; kill "$UVI" 2>/dev/null || true' INT TERM EXIT

echo "==> waiting for health ..."
for i in $(seq 1 90); do
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  [ "$code" = "200" ] && break
  kill -0 "$UVI" 2>/dev/null || { echo "uvicorn died — log:"; tail -30 uvicorn.log; exit 1; }
  sleep 2
done
chunks=$(curl -s "http://127.0.0.1:$PORT/health" | python -c "import sys,json;print(json.load(sys.stdin).get('indexed_chunks','?'))" 2>/dev/null || echo "?")
echo "==> healthy on 127.0.0.1:$PORT  (indexed_chunks=$chunks)"
[ "$chunks" = "0" ] && echo "!! 0 chunks — run scripts/ingest_all.sh or check QDRANT_PATH in .env."

# ---------------- cloudflared (foreground) ----------------
# find the binary: PATH, repo dir, parent dir, or the Giridhar workspace
CF=""
for c in cloudflared "$CF_CONFIG_DIR/cloudflared" ./cloudflared ../cloudflared \
         "$HOME/.cloudflared/cloudflared" /workspace/IITH_GST/Giridhar/cloudflared; do
  if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then CF="$c"; break; fi
done
if [ -z "$CF" ]; then
  echo "!! cloudflared not found. Download it once:"
  echo "   curl -L -o /workspace/IITH_GST/Giridhar/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /workspace/IITH_GST/Giridhar/cloudflared"
  echo "   API is running on :$PORT (pid $UVI). Waiting — Ctrl-C to stop."
  wait "$UVI"; exit 0
fi
echo "==> cloudflared: $CF   (creds dir: $CF_CONFIG_DIR)"

if [ -n "$TUNNEL" ] && ls "$CF_CONFIG_DIR/"*.json >/dev/null 2>&1; then
  echo "==> named tunnel '$TUNNEL' (gst.jaypokale.me). Ingress must route to http://localhost:$PORT."
  # --config keeps everything in /Giridhar; TUNNEL_ORIGIN_CERT points cert.pem there too.
  export TUNNEL_ORIGIN_CERT="$CF_CONFIG_DIR/cert.pem"
  "$CF" tunnel --config "$CF_CONFIG_DIR/config.yml" run --protocol http2 "$TUNNEL"
else
  [ -n "$TUNNEL" ] && echo "!! no tunnel creds (*.json) in $CF_CONFIG_DIR — falling back to a quick URL."
  echo "==> quick ephemeral tunnel -> a https://<random>.trycloudflare.com URL ..."
  "$CF" tunnel --url "http://localhost:$PORT"
fi
