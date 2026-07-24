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
# Copy ONLY if it fits with 20% headroom: /dev/shm can be a 64MB container default
# (observed 2026-07-14 — the ~72MB index can NEVER fit there), and even attempting
# the copy fills tmpfs to 100%, starving the neighbours that live in it (PostgreSQL
# shared segments, loky semaphores) before failing anyway. Never keep a partial
# copy: a truncated storage.sqlite still reported healthy indexed_chunks once
# (2026-07-14) — silently wrong answers.
_shm_free() { df -Pk /dev/shm | awk 'NR==2{print $4}'; }
QP="$PWD/qdrant_data"
rm -rf /dev/shm/qdrant_data
need=$(du -sk qdrant_data | cut -f1)
avail=$(_shm_free)
if [ "$avail" -gt $((need + need / 5)) ]; then
  echo "copying statute index to /dev/shm (fresh) ..."
  if cp -r qdrant_data /dev/shm/; then
    QP=/dev/shm/qdrant_data
  else
    echo "!! /dev/shm copy failed — removing the partial copy, serving from disk"
    rm -rf /dev/shm/qdrant_data
  fi
else
  echo "/dev/shm too small for the statute index (need ${need}K + headroom, free ${avail}K) — serving from disk"
fi
QPR=""
if [ -d qdrant_data_cases ]; then
  QPR="$PWD/qdrant_data_cases"
  src=$(du -sk qdrant_data_cases | cut -f1)
  have=$(du -sk /dev/shm/qdrant_data_cases 2>/dev/null | cut -f1); have=${have:-0}
  # reuse an existing RAM copy only if it's actually complete: a 20K stub left by
  # a failed copy once sat where a 337MB index should be (2026-07-14) — the old
  # bare `[ -d ]` check would have served it as the whole case-law corpus.
  if [ "$have" -ge $((src * 9 / 10)) ]; then
    QPR=/dev/shm/qdrant_data_cases
  else
    rm -rf /dev/shm/qdrant_data_cases
    avail=$(_shm_free)
    if [ "$avail" -gt $((src + src / 5)) ]; then
      echo "copying cases index to /dev/shm ..."
      if cp -r qdrant_data_cases /dev/shm/; then
        QPR=/dev/shm/qdrant_data_cases
      else
        echo "!! cases copy failed — removing the partial copy, serving cases from disk"
        rm -rf /dev/shm/qdrant_data_cases
      fi
    else
      echo "/dev/shm too small for the cases index (need ${src}K + headroom, free ${avail}K) — serving cases from disk"
    fi
  fi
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

# GPU: NO pinning — the code auto-detects (cuda when torch sees one, CPU fallback
# on OOM/load failure for both embedder and reranker). The old line here exported
# CUDA_VISIBLE_DEVICES="" (blank = torch sees ZERO GPUs) + RERANK_DEVICE=cpu — a
# slurm-era default that made PROD embed+rerank on CPU while staging (launched
# bare) auto-used the H100: same box, prod visibly slower on every docs query
# (owner report 2026-07-14). vLLM owns ~90GB of the H100; the ~3GB remainder fits
# embedder+reranker, and a spike just means the built-in CPU fallback. To force
# CPU deliberately: export RERANK_DEVICE=cpu CUDA_VISIBLE_DEVICES="" before running.
# HF model cache: PERSISTENT by default ($HOME survives across sessions -> no
# re-download of the ~6GB of weights). Override HF_HOME before running to stage
# elsewhere (e.g. /dev/shm) for faster loads if you pre-copy the weights there.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
export QDRANT_PATH="$QP" GST_DATA_DIR=$PWD/data
export QDRANT_PATH_REF="$QPR"   # empty when there's no cases index
unset QDRANT_URL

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

# start uvicorn in background (log on DISK — a full /dev/shm would eat the log
# exactly when it's needed to debug why /dev/shm is full)
LOG=/tmp/uvicorn_demo.log
echo "starting uvicorn (log: $LOG) ..."
uvicorn gst_rag.api.main:app --host 0.0.0.0 --port 8011 > "$LOG" 2>&1 &
UVI=$!

# wait until it answers locally with the real index
echo "waiting for uvicorn to be healthy ..."
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8011/health 2>/dev/null || true)
  if [ "$code" = "200" ]; then break; fi
  if ! kill -0 "$UVI" 2>/dev/null; then echo "uvicorn died — log:"; tail -20 "$LOG"; exit 1; fi
  sleep 2
done
chunks=$(curl -s http://127.0.0.1:8011/health | python -c "import sys,json;print(json.load(sys.stdin)['indexed_chunks'])" 2>/dev/null || echo "?")
echo "uvicorn healthy on 127.0.0.1:8011  (indexed_chunks=$chunks)"
if [ "$chunks" = "0" ]; then
  echo "WARNING: 0 chunks (index not loaded). Check QDRANT_PATH=$QP + $LOG."
fi

# tunnel in foreground (same node -> reaches 127.0.0.1:8011).
# cloudflared needs the account cert to resolve the tunnel NAME plus its credentials
# JSON. Both binary and cert are found by DISCOVERY so this runs on any box:
#   H100 container -> /workspace/IITH_GST/Giridhar/.cloudflared (+ binary in ~/bin)
#   A100 slurm     -> ~/jay_pokale/.cloudflared (= parent of the repo) or ~/.cloudflared
# Override with TUNNEL_ORIGIN_CERT (cert path) or TUNNEL_CONFIG (a config.yml).
echo "starting cloudflared (Ctrl-C to stop everything) ..."

# find the cloudflared BINARY: PATH, ~/bin, the .cloudflared next to/above the repo,
# ~/.cloudflared, or the old workspace path. Bare `cloudflared` alone fails on the
# slurm box, which ships the binary in ~/jay_pokale/.cloudflared/ (not on PATH).
CF=""
for c in cloudflared "$HOME/bin/cloudflared" \
         "$(dirname "$PWD")/.cloudflared/cloudflared" "$HOME/.cloudflared/cloudflared" \
         /workspace/IITH_GST/Giridhar/cloudflared; do
  if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then CF="$c"; break; fi
done
if [ -z "$CF" ]; then
  echo "!! cloudflared binary not found (PATH, ~/bin, */.cloudflared/, workspace)."
  echo "   API is up on :8011 (pid $UVI). Ctrl-C to stop."
  wait "$UVI"; exit 0
fi
echo "cloudflared: $CF"

if [ -n "${TUNNEL_CONFIG:-}" ]; then
  "$CF" tunnel --config "$TUNNEL_CONFIG" run
else
  # find the account cert.pem the same portable way (unless already set)
  if [ -z "${TUNNEL_ORIGIN_CERT:-}" ]; then
    for cert in "$(dirname "$PWD")/.cloudflared/cert.pem" "$HOME/.cloudflared/cert.pem" \
                /workspace/IITH_GST/Giridhar/.cloudflared/cert.pem; do
      [ -f "$cert" ] && { export TUNNEL_ORIGIN_CERT="$cert"; break; }
    done
  fi
  # without a config file cloudflared has NO ingress rules and 503s every request
  # (observed 2026-07-14: tunnel up, site dead) — --url supplies the single origin
  # inline so no config.yml is needed.
  "$CF" tunnel run --protocol http2 --url http://127.0.0.1:8011 gst-demo
fi

# when cloudflared exits (Ctrl-C), stop uvicorn too
echo "stopping uvicorn ..."
kill "$UVI" 2>/dev/null || true
