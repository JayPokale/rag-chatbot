#!/usr/bin/env bash
# Rebuild the case-law REFERENCE index with headnote-only chunking
# (configs/pipeline.yaml: cases_summary_only=true, cases_keep_headings=[]).
#
# Result: ~2 chunks/case (~35k total) instead of ~13 (226k) -> ~6x smaller index,
# faster CPU search, less RAM. Full judgment text still stored as parent (for
# /document + /section display); only the searchable chunk shrinks.
#
# RESUMABLE: the index is built on DISK (qdrant_data_cases_build) and the manifest
# (data_cases/.ingest_manifest.json) tracks done cases. If the SLURM job is killed
# (time limit), just re-run the script in a new job -> it resumes from where it
# stopped. Re-run with FRESH=1 to wipe and start over.
#
# Run INSIDE the SLURM job with the venv active. CPU embed is the reliable path on
# this node (GPUs are oversubscribed / cgroup-walled -> CUDA context OOM). Force CPU
# with: export CUDA_VISIBLE_DEVICES=""
set -euo pipefail

# repo root = parent of this script's dir (works on any checkout path, laptop or server)
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# venv: repo .venv if present, else the RAM venv from serve_ram.sh
if [ -x .venv/bin/python ]; then
  source .venv/bin/activate
elif [ -x /dev/shm/venv/bin/python ]; then
  source /dev/shm/venv/bin/activate
else
  echo "ERROR: no venv. Run scripts/serve_ram.sh once first (it builds /dev/shm/venv)."
  exit 1
fi

# project root on the path: `python scripts/ingest.py` adds scripts/, not the root,
# so the gst_rag package (a plain dir, not pip-installed) is otherwise unimportable.
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# --- 1. locate case markdown source (17,662 .md) ---
CASES_MD="${CASES_MD:-data/raw/cases_md}"
if [ ! -d "$CASES_MD" ]; then
  echo "ERROR: case source '$CASES_MD' not found. Upload data/raw/cases_md first."
  exit 1
fi
N=$(find "$CASES_MD" -name '*.md' | wc -l)
echo "found $N case .md files in $CASES_MD"

# --- 2. caches + scratch: RAM only when /dev/shm can actually hold the ~9GB of
# model weights. A containerized box often has a TINY /dev/shm (64MB observed
# 2026-07-14) — unconditional RAM caches would fill it instantly and break the run.
SHM_FREE_MB=$(df -Pm /dev/shm 2>/dev/null | awk 'NR==2{print $4+0}')
if [ "${SHM_FREE_MB:-0}" -ge 12000 ]; then
  export HF_HOME="${HF_HOME:-/dev/shm/hf_cache}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/dev/shm/cache}"
  export TMPDIR="${TMPDIR:-/dev/shm/tmp}"
  echo "==> caches in /dev/shm (${SHM_FREE_MB}MB free)"
else
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
  export TMPDIR="${TMPDIR:-$PWD/.tmp_ingest}"
  echo "==> /dev/shm too small (${SHM_FREE_MB:-0}MB) — caches on disk at $HF_HOME"
fi
mkdir -p "$TMPDIR"

# --- 3. isolate this run ---
# Separate data dir => its OWN .ingest_manifest.json (won't touch the statute manifest).
export GST_DATA_DIR="$PWD/data_cases"
mkdir -p "$GST_DATA_DIR"

# Build into a DISK dir so partial progress survives a job kill. ingest_path writes
# the PRIMARY (QDRANT_PATH) slot, so we aim that slot at the cases build dir.
BUILD="$PWD/qdrant_data_cases_build"
export QDRANT_PATH="$BUILD"
export QDRANT_COLLECTION=gst_chunks
unset QDRANT_PATH_REF QDRANT_URL || true

# FRESH=1 -> wipe partial index + manifest and start clean. Default: resume.
if [ "${FRESH:-0}" = "1" ]; then
  echo "FRESH=1 -> wiping partial build + manifest"
  rm -rf "$BUILD" "$GST_DATA_DIR/.ingest_manifest.json"
fi

echo "CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-<unset>}'  (embedder device; CPU recommended here)"

# --- 4. ingest (RESUME from manifest; skips cases already in the disk index) ---
echo "ingesting headnote-only cases -> $BUILD  (resumable, parallel)"
time python scripts/ingest.py --parallel "$CASES_MD"

# --- 5. report chunk count ---
echo "=== cases index ==="
python - <<'PY'
import os
from gst_rag.vectorstore import VectorStore
st = VectorStore(path=os.environ["QDRANT_PATH"], collection=os.environ.get("QDRANT_COLLECTION","gst_chunks"))
print("cases index chunks:", st.count())
st.close()
PY

# --- 6. build the case-citation graph (provision -> citing cases). Without this
# file the whole case-law retrieval leg is INERT — retrieval loads it lazily on
# next restart, no reingest needed. A few minutes of scroll+regex, one-time.
echo "==> building case_graph.json (provision -> citing-cases index)"
QDRANT_PATH_REF="$BUILD" python scripts/build_case_graph.py \
  || { echo "CASE GRAPH BUILD FAILED — the cases index is fine, but the case-law"
       echo "retrieval leg stays inert. Re-run: QDRANT_PATH_REF=\$PWD/qdrant_data_cases python scripts/build_case_graph.py"
       exit 1; }

# --- 7. activate: replace the live cases index (disk); RAM copy only if it FITS
# (a 20K partial of a 337MB index once sat in a full 64MB /dev/shm ready to be
# served as the whole corpus, 2026-07-14 — never copy without a space check).
rm -rf qdrant_data_cases
cp -r "$BUILD" qdrant_data_cases
# (the graph landed at $PWD/case_graph.json = parent of $BUILD — exactly where a
# disk-served QDRANT_PATH_REF=$PWD/qdrant_data_cases run resolves default_path())
need_mb=$(du -sm qdrant_data_cases | cut -f1)
avail_mb=$(df -Pm /dev/shm 2>/dev/null | awk 'NR==2{print $4+0}')
rm -rf /dev/shm/qdrant_data_cases
if [ "${avail_mb:-0}" -gt $((need_mb + need_mb / 5)) ]; then
  cp -r "$BUILD" /dev/shm/qdrant_data_cases
  # a RAM-served ref index resolves default_path() to /dev/shm/case_graph.json
  cp case_graph.json /dev/shm/case_graph.json 2>/dev/null || true
  echo "DONE. Cases index on disk (qdrant_data_cases) + copied to /dev/shm."
else
  echo "DONE. Cases index on disk (qdrant_data_cases); /dev/shm too small (${avail_mb:-0}MB free, need ~${need_mb}MB) — serve from disk (page cache makes this fast)."
fi
echo "Restart serving (serve_demo.sh points QDRANT_PATH_REF automatically)."
