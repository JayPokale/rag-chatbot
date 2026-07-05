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

# --- 2. caches + scratch in RAM ---
export HF_HOME=/dev/shm/hf_cache
export XDG_CACHE_HOME=/dev/shm/cache
export TMPDIR=/dev/shm/tmp; mkdir -p "$TMPDIR"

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

# --- 6. activate: replace the live cases index (disk) + load into RAM for serving ---
rm -rf qdrant_data_cases
cp -r "$BUILD" qdrant_data_cases
rm -rf /dev/shm/qdrant_data_cases
cp -r "$BUILD" /dev/shm/qdrant_data_cases
echo
echo "DONE. Slim cases index persisted to disk (qdrant_data_cases) + loaded into /dev/shm."
echo "Restart uvicorn (QDRANT_PATH_REF=/dev/shm/qdrant_data_cases) to serve it."
