#!/usr/bin/env bash
# ONE-TIME environment setup. Builds .venv with a REAL bge-m3 embedder (the whole point),
# installs the package, pre-downloads the models, and VERIFIES the embedder is real —
# failing LOUDLY if it isn't, instead of silently degrading to the hash fallback that
# builds a garbage index.
#
#   bash scripts/setup_env.sh           # build / repair .venv
#   FRESH=1 bash scripts/setup_env.sh   # wipe .venv and rebuild clean
#
# After this succeeds, running the project is just:
#   source .venv/bin/activate
#   FRESH=1 bash scripts/ingest_all.sh          # build the index (INGEST_EMBED_CPU=1 if the vLLM owns the GPU)
#   bash scripts/serve_h100.sh                  # serve
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Isolate from a surrounding conda/base env: a different torch/transformers on the
# inherited path is the classic cause of the FlagEmbedding import failure -> hash fallback.
export PYTHONNOUSERSITE=1

PYBIN="${PYBIN:-python3}"
[ "${FRESH:-0}" = "1" ] && { echo "==> FRESH: removing .venv"; rm -rf .venv; }

if [ ! -x .venv/bin/python ]; then
  echo "==> creating .venv ..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --seed --python 3.11 .venv   # --seed: uv omits pip/setuptools/wheel otherwise
  else
    "$PYBIN" -m venv .venv
  fi
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -U pip wheel setuptools

# torch FIRST (CUDA 12.4 wheels — work with the box's 12.9 driver), so FlagEmbedding /
# sentence-transformers bind to this build instead of pulling a mismatched one.
echo "==> installing torch (cu124) ..."
pip install torch --index-url https://download.pytorch.org/whl/cu124

echo "==> installing project deps (core + ML) ..."
pip install -r requirements.txt
pip install -r requirements-ml.txt
pip install -e .

echo "==> checking FlagEmbedding imports (surfaces the REAL error, unlike the ingest preflight) ..."
python - <<'PY'
import sys
try:
    import torch
    from FlagEmbedding import BGEM3FlagModel   # noqa: F401
    print(f"   torch {torch.__version__} | cuda_available={torch.cuda.is_available()} | FlagEmbedding import OK")
except Exception as e:
    print("FLAGEMBEDDING / TORCH IMPORT FAILED:", repr(e), file=sys.stderr)
    print("   -> fix: pip install -r requirements-ml.txt  (and check the traceback above)", file=sys.stderr)
    sys.exit(1)
PY

echo "==> pre-downloading models (bge-m3 + reranker) — surfaces any HuggingFace access issue NOW ..."
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python - <<'PY'
import sys
try:
    from huggingface_hub import snapshot_download
    for repo in ["BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"]:
        print("   downloading", repo, "...")
        snapshot_download(repo)
    print("   model download OK")
except Exception as e:
    print("MODEL DOWNLOAD FAILED:", repr(e), file=sys.stderr)
    print("   -> the box may not reach huggingface.co. Set HF_ENDPOINT to a mirror, or"
          " pre-copy the model snapshots into $HF_HOME/hub.", file=sys.stderr)
    sys.exit(1)
PY

echo "==> VERIFYING the embedder is REAL (on CPU so it doesn't fight the vLLM for VRAM) ..."
EMBED_DEVICE=cpu python - <<'PY'
import sys
from gst_rag.embeddings import get_embedder
e = get_embedder()
if not e.is_real:
    print("EMBEDDER IS HASH FALLBACK — see the warning above for why.", file=sys.stderr)
    sys.exit(1)
dense, sparse = e.encode(["conditions for input tax credit under section 16"])
assert len(dense[0]) == 1024, f"unexpected dim {len(dense[0])}"
print(f"   EMBEDDER REAL ✓  ({e.model_name}, dim={len(dense[0])})")
PY

echo
echo "============================================================"
echo "SETUP COMPLETE — embedder is real. From now on, just:"
echo "  source .venv/bin/activate"
echo "  INGEST_EMBED_CPU=1 FRESH=1 bash scripts/ingest_all.sh   # index (CPU embed; vLLM owns the GPU)"
echo "  bash scripts/serve_h100.sh                              # serve"
echo "============================================================"
