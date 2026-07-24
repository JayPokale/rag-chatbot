#!/usr/bin/env bash
# Server-side ingest for NEW documents — safe for the full-home-disk host.
#
# The server's $HOME is ~100% full, so the index is BUILT in /dev/shm (RAM) and only
# the finished result is copied back to the repo (needs ~100-200MB free in $HOME,
# which exists; building in-place would also fight the running uvicorn for the
# single-writer embedded Qdrant lock).
#
# Usage (on a COMPUTE node, inside the repo, venv prepared by serve_ram.sh):
#   1. put the new PDFs/.md files under data/raw/
#   2. Ctrl-C the running serve_demo/serve_ram session (single-writer lock)
#   3. bash scripts/server_ingest.sh          # FRESH=1 to rebuild from scratch
#   4. bash scripts/serve_ram.sh              # restart serving (re-copies index to RAM)
#
# !! FRESH=1 is REQUIRED the first time after a chunker/splitter code change (e.g. the
#    amendment-marker + Act-namespace fixes of 2026-07-03): old chunks were built with
#    the buggy anchors and an incremental run would keep them. Afterwards, incremental
#    runs (no flag) are fine for merely ADDING documents.
#
# NOTE on git: qdrant_data/ is tracked in git for auto-sync. After a server-side
# ingest the server's index is NEWER than the repo's — either commit+push it from
# here (recommended, keeps laptop/server in sync) or expect the next `git pull` to
# conflict on qdrant_data (resolve with `git checkout --ours qdrant_data`).
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$(hostname -s)" in
  *login*) echo "ERROR: on a login node. srun onto a compute node first."; exit 1 ;;
esac

# read a var from the environment, else from .env
envget() {
  local k="$1" v=""
  v="$(printenv "$k" 2>/dev/null || true)"
  if [ -z "$v" ] && [ -f .env ]; then
    v="$(grep -E "^${k}=" .env | tail -1 | cut -d= -f2- | tr -d '\r')"
  fi
  printf '%s' "$v"
}


if pgrep -f "uvicorn gst_rag.api" >/dev/null 2>&1; then
  echo "ERROR: uvicorn is running — embedded Qdrant is single-writer. Stop serving first."
  exit 1
fi

# venv: repo .venv if present, else the RAM venv from serve_ram.sh, else BUILD it here
# (first run on a fresh box — no need to run a serve script first).
if [ -x .venv/bin/python ]; then
  source .venv/bin/activate
elif [ -x /dev/shm/venv/bin/python ]; then
  source /dev/shm/venv/bin/activate
else
  echo "==> no venv found — building .venv (first run) ..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --seed --python 3.11 .venv   # --seed: uv omits pip/setuptools/wheel otherwise
  else
    python3 -m venv .venv
  fi
  source .venv/bin/activate
  pip install -U pip
  pip install -r requirements.txt -r requirements-ml.txt || { echo "pip install failed"; exit 1; }
  pip install torch --index-url https://download.pytorch.org/whl/cu124 || echo "(torch cu124 install skipped/failed — check GPU wheels)"
  pip install -e .
fi

# gst_rag is a plain package dir (not pip-installed): `python scripts/ingest.py` puts
# scripts/ on sys.path, not the repo root — make the root importable explicitly.
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# Model cache + scratch. On the full-home Slurm box these went to /dev/shm (RAM). On a
# containerized box /dev/shm is often TINY (e.g. 64 MB) and can't hold the ~9 GB of
# weights, so detect its free space and fall back to disk ($HOME/.cache) when it's small.
SHM_FREE_MB=$(df -Pm /dev/shm 2>/dev/null | awk 'NR==2{print $4+0}')
if [ "${SHM_FREE_MB:-0}" -ge 12000 ]; then
  export HF_HOME="${HF_HOME:-/dev/shm/hf_cache}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/dev/shm/xdg}"
  export TMPDIR="${TMPDIR:-/dev/shm/tmp}"
  echo "==> caches in /dev/shm (${SHM_FREE_MB}MB free)"
else
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
  export TMPDIR="${TMPDIR:-$PWD/.tmp_ingest}"
  echo "==> /dev/shm too small (${SHM_FREE_MB:-0}MB) — caches on disk at $HF_HOME"
fi
mkdir -p "$HF_HOME" "$TMPDIR"

# INGEST_EMBED_CPU=1: keep the embedding models OFF the GPU (CPU-only). Use this when a
# shared vLLM already owns most of the H100 — the ingest won't contend for VRAM and crash
# it. Slower but safe on a 128-core / 708 GB box.
if [ "${INGEST_EMBED_CPU:-0}" = "1" ]; then
  export CUDA_VISIBLE_DEVICES=""
  export RERANK_DEVICE=cpu EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-64}"
  echo "==> INGEST_EMBED_CPU=1 — embedding on CPU (H100 left to the vLLM)"
else
# GPU: a prior serve_demo session exports CUDA_VISIBLE_DEVICES="" in this shell (serving
# runs CPU) — that would silently force the ingest onto CPU. Re-enable the GPU here.
if [ -z "${CUDA_VISIBLE_DEVICES:-x}" ]; then
  unset CUDA_VISIBLE_DEVICES
fi
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  export EMBED_BATCH_SIZE="${EMBED_BATCH_SIZE:-256}"   # A100/H100: big batches, big speed
  echo "==> GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  (EMBED_BATCH_SIZE=$EMBED_BATCH_SIZE)"
else
  echo "==> no GPU visible — embedding on CPU (slower but fine)"
fi
fi

# --- CONTEXTUAL=1: LLM-written context line per chunk BEFORE embedding (Anthropic
# contextual retrieval — the "best embeddings" mode). One LLM call per chunk
# (disk-cached at data/.context_cache.json; re-runs are free). Strict by default:
# if the LLM dies mid-run, affected docs are marked FAILED, never half-annotated.
if [ "${CONTEXTUAL:-0}" = "1" ]; then
  export CONTEXTUAL_RETRIEVAL=true
  # 12 concurrent short calls: uvicorn is stopped during ingest, so the vLLM has the
  # GPU to itself and batches these trivially; 6 was tuned for the throttled free tier
  export CONTEXTUAL_WORKERS="${CONTEXTUAL_WORKERS:-12}"

  # --- Ingestion LLM = the on-cluster vLLM (Qwen2.5-14B-AWQ) by default ---
  # The per-chunk contextual calls run best against the local vLLM: free, fast, no cloud
  # rate limits. We BLANK the cloud keys (empty string, not unset — python-dotenv won't
  # re-populate an env var that is already present) so the client picks the LLM_BASE_URL
  # path. Override INGEST_LLM_URL / INGEST_LLM_MODEL, or set INGEST_LLM=cloud to use .env.
  if [ "${INGEST_LLM:-local}" != "cloud" ]; then
    export COEFT_API_KEY="" GROQ_API_KEY="" GROQ_API_KEY_2="" OPENROUTER_API_KEY="" GST_SINGLE_MODEL=""
    export LLM_BASE_URL="${INGEST_LLM_URL:-http://127.0.0.1:8001/v1}"
    export LLM_MODEL="${INGEST_LLM_MODEL:-Qwen/Qwen3.6-27B-FP8}"
    export LLM_MODEL_SMALL="$LLM_MODEL"
    local_key="$(envget LLM_API_KEY)"
    export LLM_API_KEY="${INGEST_LLM_KEY:-${local_key:-vllm-local}}"   # non-empty so the client is "real"
    export GST_THINKING="${GST_THINKING:-off}"           # ingest context lines: no CoT (fast)
    echo "==> ingest LLM -> $LLM_BASE_URL ($LLM_MODEL)"
  fi
  # chunks are budgeted to ~512 tokens; the prepended context line (~40 tok) would
  # silently TRUNCATE the chunk tail at encode time. bge-m3 handles 8192; 1024 is
  # ample and cheap on the A100.
  export EMBED_MAX_LENGTH="${EMBED_MAX_LENGTH:-1024}"
  echo "==> contextual retrieval ON (workers=$CONTEXTUAL_WORKERS, embed window=$EMBED_MAX_LENGTH)"
  echo "==> preflight: checking the LLM answers (one real call) ..."
  ok=$(python -c "
from gst_rag.llm.client import get_llm
try:
    out = get_llm().complete('Reply with exactly: OK', model='small', max_tokens=8)
    print('YES' if out and not out.strip().startswith('[STUB') else 'NO')
except Exception:
    print('NO')
" 2>/dev/null | tail -1)
  if [ "$ok" != "YES" ]; then
    echo "ERROR: LLM preflight failed — the model endpoint is not answering."
    echo "       Contextual ingest would fail on every chunk. Fix .env (COEFT/GROQ key"
    echo "       reachable from THIS node) or run without CONTEXTUAL=1."
    exit 1
  fi
  echo "==> LLM preflight OK"
fi

# Build target. Home is no longer full, so DISK build is the default: build straight
# into the repo (no RAM->disk copy, index survives the Slurm job). Set BUILD=ram to
# build in /dev/shm instead (use only if home is tight again).
# Either way: FRESH=1 rebuilds from scratch; otherwise the existing index is seeded so
# ingest is INCREMENTAL (only new/changed docs embed).
BUILD="${BUILD:-disk}"
unset QDRANT_URL

if [ "$BUILD" = "ram" ]; then
  export QDRANT_PATH=/dev/shm/qdrant_ingest
  rm -rf "$QDRANT_PATH"
  if [ "${FRESH:-0}" != "1" ] && [ -d qdrant_data ]; then
    echo "==> seeding RAM index from repo qdrant_data (incremental ingest)"
    cp -r qdrant_data "$QDRANT_PATH"
  fi
else
  # DISK build: work on a sibling copy so a crash can't corrupt the live index.
  export QDRANT_PATH="$PWD/qdrant_data.new"
  rm -rf "$QDRANT_PATH"
  if [ "${FRESH:-0}" != "1" ] && [ -d qdrant_data ]; then
    echo "==> seeding disk index from repo qdrant_data (incremental ingest)"
    cp -r qdrant_data "$QDRANT_PATH"
  fi
  echo "==> building on disk at $QDRANT_PATH (home has space)"
fi

# preflight: NEVER ingest on the hash-fallback embedder (a broken FlagEmbedding/torch
# stack silently degrades to hash vectors -> the whole index is garbage; hit@k=0.0).
echo "==> preflight: real-embedder check (loads bge-m3, ~1-2 min) ..."
real=$(python -c "from gst_rag.embeddings import get_embedder; print(get_embedder().is_real)" 2>/dev/null | tail -1)
if [ "$real" != "True" ]; then
  echo "ERROR: embedder is NOT real (hash fallback). Ingest would build a garbage index."
  echo "       Run the one-time setup (installs torch+FlagEmbedding, pre-downloads bge-m3,"
  echo "       and shows the REAL error if it still fails):   bash scripts/setup_env.sh"
  echo "   To see the underlying error right now:"
  echo "       python -c 'from FlagEmbedding import BGEM3FlagModel; BGEM3FlagModel(\"BAAI/bge-m3\", use_fp16=False)'"
  exit 1
fi
echo "==> embedder OK (real bge-m3)"

echo "==> ingesting data/raw into $QDRANT_PATH ..."
PARALLEL_FLAG=""
if [ "${PARALLEL:-1}" = "1" ]; then
  PARALLEL_FLAG="--parallel"
  echo "==> PARALLEL mode: CPU-parallel parse → GPU-batched embed"
fi
if [ "${FRESH:-0}" = "1" ]; then
  python scripts/ingest.py --no-resume $PARALLEL_FLAG || { echo "INGEST FAILED"; exit 1; }
else
  python scripts/ingest.py $PARALLEL_FLAG || { echo "INGEST FAILED"; exit 1; }
fi

echo "==> coverage check"
python scripts/check_corpus_coverage.py || echo "(coverage gaps above — check missing sources)"

# install the finished index into the repo (atomic-ish: build alongside, then swap)
echo "==> installing index into repo qdrant_data/"
if [ "$BUILD" = "ram" ]; then
  rm -rf qdrant_data.new
  cp -r "$QDRANT_PATH" qdrant_data.new
fi
rm -f qdrant_data.new/.lock
rm -rf qdrant_data.old
[ -d qdrant_data ] && mv qdrant_data qdrant_data.old
mv qdrant_data.new qdrant_data

chunks=$(env -u QDRANT_PATH -u QDRANT_URL python -c \
  "from gst_rag.vectorstore import get_store; print(get_store().count())" 2>/dev/null | tail -1)
echo "==> done. indexed_chunks=$chunks  (previous index kept at qdrant_data.old)"
echo "    restart serving:  bash scripts/serve_ram.sh"
echo "    sync to git:      git add qdrant_data && git commit -m 'reingest: <what changed>' && git push"
