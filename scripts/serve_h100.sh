#!/usr/bin/env bash
# Single-box launcher for the IITH H100 server (no Slurm, no /dev/shm gymnastics).
#
#   Box: 128 vCPU · 708 GB RAM · 1x H100 NVL (95 GB) · Ubuntu 22.04 · root, no sudo
#   LLM: on-box vLLM at http://127.0.0.1:8001/v1 (Qwen/Qwen3.6-27B-FP8) — start it first.
#   Index: embedded Qdrant on disk (./qdrant_data); /dev/shm here is tiny, so we DON'T
#          copy the index into RAM. Disk on this box is fast + huge.
#   Models: bge-m3 + reranker + NLI all on the H100 (RERANK_DEVICE=cuda via .env).
#
# Usage:
#   cp deploy/env.server.example .env      # once (edit if needed)
#   bash scripts/serve_h100.sh             # uvicorn on :8011, then cloudflared if set
#
# Env you may set:
#   PORT=8011            uvicorn port (must differ from vLLM's 8001)
#   TUNNEL=gst-demo      cloudflared named tunnel to run in the foreground (optional)
#   APP_PASSWORD=...     enable the login gate on the public URL (recommended)
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PORT="${PORT:-8011}"

# --- venv: repo .venv (persistent on this box). Build it once if missing. ---
if [ ! -x .venv/bin/python ]; then
  echo "==> building .venv (first run) ..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 .venv
  else
    python3 -m venv .venv
  fi
  source .venv/bin/activate
  pip install -U pip
  pip install -r requirements.txt -r requirements-ml.txt
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install -e .
else
  source .venv/bin/activate
fi

# --- .env sanity ---
if [ ! -f .env ]; then
  echo "!! no .env — copy the template:  cp deploy/env.server.example .env"; exit 1
fi

# --- GPU visible for embeddings/reranker/NLI (do NOT blank CUDA here) ---
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "==> GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
  echo "!! no GPU visible — models will run on CPU (slow)."
fi

# --- LLM (vLLM) preflight: the answer engine must be up ---
echo "==> checking vLLM at 127.0.0.1:8001 ..."
if curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8001/v1/models 2>/dev/null | grep -q 200; then
  echo "==> vLLM up."
else
  echo "!! WARNING: vLLM not answering on 127.0.0.1:8001 — answers will be stubbed until it's up."
  echo "   Start it, e.g.:  vllm serve Qwen/Qwen3.6-27B-FP8 --port 8001"
fi

# --- login gate (public URL) ---
export APP_USERNAME="${APP_USERNAME:-admin}"
export APP_SECRET="${APP_SECRET:-$(hostname)-$(date +%s)-gstsecret}"
if [ -z "${APP_PASSWORD:-}" ]; then
  echo "!! APP_PASSWORD not set -> login gate OFF (public URL is OPEN). export APP_PASSWORD=... to protect it."
else
  echo "==> login gate ON (user=$APP_USERNAME)"
fi

# --- build the frontend if dist/ is missing (make app also does this) ---
if [ ! -f frontend/dist/index.html ] && command -v npm >/dev/null 2>&1; then
  echo "==> building frontend ..."
  (cd frontend && npm install && npm run build) || echo "   (frontend build failed — API still serves)"
fi

# --- kill stale, start uvicorn ---
pkill -f "uvicorn gst_rag.api" 2>/dev/null || true
sleep 1
echo "==> starting uvicorn on 0.0.0.0:$PORT ..."
uvicorn gst_rag.api.main:app --host 0.0.0.0 --port "$PORT" > uvicorn.log 2>&1 &
UVI=$!

echo "==> waiting for health ..."
for i in $(seq 1 90); do
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  [ "$code" = "200" ] && break
  if ! kill -0 "$UVI" 2>/dev/null; then echo "uvicorn died — log:"; tail -30 uvicorn.log; exit 1; fi
  sleep 2
done
chunks=$(curl -s "http://127.0.0.1:$PORT/health" | python -c "import sys,json;print(json.load(sys.stdin).get('indexed_chunks','?'))" 2>/dev/null || echo "?")
echo "==> healthy on 127.0.0.1:$PORT  (indexed_chunks=$chunks)"
[ "$chunks" = "0" ] && echo "!! 0 chunks — run scripts/ingest_all.sh, or check QDRANT_PATH in .env."

# --- cloudflared (optional, foreground). Copy your tunnel creds to ~/.cloudflared/ first. ---
if [ -n "${TUNNEL:-}" ] && command -v cloudflared >/dev/null 2>&1; then
  echo "==> starting cloudflared tunnel '$TUNNEL' (Ctrl-C stops everything) ..."
  echo "    (tunnel ingress must map your hostname -> http://localhost:$PORT)"
  cloudflared tunnel run --protocol http2 "$TUNNEL"
  echo "==> cloudflared exited; stopping uvicorn ..."
  kill "$UVI" 2>/dev/null || true
else
  echo "==> uvicorn running (pid $UVI). No TUNNEL set — run cloudflared yourself, e.g.:"
  echo "     cloudflared tunnel --url http://localhost:$PORT     # quick ephemeral URL"
  echo "     # or, with your named tunnel creds in ~/.cloudflared/:"
  echo "     TUNNEL=gst-demo bash scripts/serve_h100.sh"
  echo "   Stop the API later with:  kill $UVI"
  wait "$UVI"
fi
