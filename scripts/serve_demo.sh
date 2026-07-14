#!/usr/bin/env bash
# One-command demo launcher. Run INSIDE the single srun (compute-node) window.
# Starts uvicorn in the background, waits until it's healthy, then runs the
# cloudflared named tunnel in the foreground -> https://gst.jaypokale.me
#
# Everything lives in ONE shell on the compute node, so uvicorn + cloudflared are
# always co-located (the node-mismatch that causes 502s can't happen).
#
#   srun ... --pty bash      # get onto slurm-comp01
#   bash scripts/serve_demo.sh
set -uo pipefail

# cd to this repo's root (script lives in <repo>/scripts/), so the launcher works
# from any clone path — no hardcoded gst_serve.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

HOST=$(hostname -s)
case "$HOST" in
  *login*) echo "ERROR: on $HOST (login node). Grab a compute node with srun first."; exit 1 ;;
esac
echo "node: $HOST"

# kill any stale PROD processes from previous attempts on THIS node — scoped to
# port 8011 and the gst-demo tunnel ONLY. The old broad patterns
# ("uvicorn gst_rag.api" / "cloudflared tunnel") also killed the staging server
# (8012), its tunnel, AND the api-tunnel serving vLLM — a prod redeploy must
# never touch those (staging is live for testers, 2026-07-14).
pkill -f "uvicorn.*--port 8011" 2>/dev/null || true
pkill -f "cloudflared tunnel.*gst-demo" 2>/dev/null || true
sleep 2

# optional: rebuild the UI so frontend commits actually ship (new deps need install)
if [ "${BUILD:-0}" = "1" ]; then
  (cd frontend && npm install --no-audit --no-fund && npm run build) || exit 1
fi

# statute index into RAM — ALWAYS refresh so a stale/partial/empty copy from a
# previous run can't shadow the real index (that's the classic "indexed_chunks=0").
# It's only ~72MB into tmpfs, so re-copying every launch is instant.
echo "copying statute index to /dev/shm (fresh) ..."
rm -rf /dev/shm/qdrant_data
cp -r qdrant_data /dev/shm/
if [ -d qdrant_data_cases ] && [ ! -d /dev/shm/qdrant_data_cases ]; then
  echo "copying cases index to /dev/shm ..."
  cp -r qdrant_data_cases /dev/shm/
fi

# venv: prefer the persistent repo .venv (scripts/server_setup.sh); else build in RAM
if [ -x .venv/bin/python ]; then
  echo "using repo .venv"
  source .venv/bin/activate
elif [ -x /dev/shm/venv/bin/python ]; then
  source /dev/shm/venv/bin/activate
else
  echo "building venv in /dev/shm ..."
  python3 -m venv /dev/shm/venv
  source /dev/shm/venv/bin/activate
  export TMPDIR=/dev/shm/tmp PIP_NO_CACHE_DIR=1; mkdir -p "$TMPDIR"
  pip install -U pip
  pip install -r requirements.txt
  pip install -r requirements-ml.txt
  pip install torch --index-url https://download.pytorch.org/whl/cu124
fi

# runtime env (defaults to CPU — GPUs on the slurm node were oversubscribed/walled;
# on the H100 box export RERANK_DEVICE=cuda CUDA_VISIBLE_DEVICES=0 before running,
# the code falls back to CPU if the GPU is full)
# HF model cache: PERSISTENT by default ($HOME survives across sessions -> no
# re-download of the ~6GB of weights). Override HF_HOME before running to stage
# elsewhere (e.g. /dev/shm) for faster loads if you pre-copy the weights there.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
export QDRANT_PATH=/dev/shm/qdrant_data GST_DATA_DIR=$PWD/data
# cases index is optional — only wire it in if it was actually copied to RAM
if [ -d /dev/shm/qdrant_data_cases ]; then
  export QDRANT_PATH_REF=/dev/shm/qdrant_data_cases
else
  export QDRANT_PATH_REF=""
fi
unset QDRANT_URL
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}" RERANK_DEVICE="${RERANK_DEVICE:-cpu}"

# login gate: enabled only when APP_PASSWORD is set. Export creds BEFORE running this
# script (e.g. `export APP_USERNAME=admin APP_PASSWORD=...`) to protect the public URL.
export APP_USERNAME="${APP_USERNAME:-admin}"
export APP_SECRET="${APP_SECRET:-$(hostname)-$(date +%s)-gstsecret}"
if [ -z "${APP_PASSWORD:-}" ]; then
  echo "!! WARNING: APP_PASSWORD not set -> login gate OFF (public URL is OPEN)."
  echo "!! To protect it: export APP_PASSWORD=yourpass  (and re-run)."
else
  echo "login gate ON  (user=$APP_USERNAME)"
fi

# start uvicorn in background
echo "starting uvicorn ..."
uvicorn gst_rag.api.main:app --host 0.0.0.0 --port 8011 > /dev/shm/uvicorn.log 2>&1 &
UVI=$!

# wait until it answers locally with the real index
echo "waiting for uvicorn to be healthy ..."
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null || true)
  if [ "$code" = "200" ]; then break; fi
  if ! kill -0 "$UVI" 2>/dev/null; then echo "uvicorn died — log:"; tail -20 /dev/shm/uvicorn.log; exit 1; fi
  sleep 2
done
chunks=$(curl -s http://127.0.0.1:8011/health | python -c "import sys,json;print(json.load(sys.stdin)['indexed_chunks'])" 2>/dev/null || echo "?")
echo "uvicorn healthy on 127.0.0.1:8011  (indexed_chunks=$chunks)"
if [ "$chunks" = "0" ]; then
  echo "WARNING: 0 chunks (index not loaded). Check /dev/shm/qdrant_data + uvicorn.log."
fi

# tunnel in foreground (same node -> reaches 127.0.0.1:8011)
echo "starting cloudflared (Ctrl-C to stop everything) ..."
export PATH=$HOME/bin:$PATH
cloudflared tunnel run --protocol http2 gst-demo

# when cloudflared exits (Ctrl-C), stop uvicorn too
echo "stopping uvicorn ..."
kill "$UVI" 2>/dev/null || true
