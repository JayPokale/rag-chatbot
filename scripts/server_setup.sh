#!/usr/bin/env bash
# One-time server bootstrap for the GST RAG app.
# Run this ONCE on the server after cloning the repo. Idempotent — safe to re-run.
#
#   ssh -i ~/ssh_key_coeft sobhan@103.42.201.28
#   cd ~/jay_pokale/rag-chatbot        # <- your checkout
#   bash scripts/server_setup.sh
#
# It does NOT create .env or the vector index — those are gitignored and must be
# supplied out-of-band (scp from your laptop, see the deploy notes). This script
# fails loudly if they're missing so you can't half-deploy.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
echo "==> repo: $REPO_DIR"

# --- pick a venv-capable python --------------------------------------------
# Priority: explicit $PYTHON  ->  system python3 (if it can build venvs)  ->
# uv's standalone CPython 3.12 (no conda, no sudo). This makes `.venv` creation
# work even on a locked-down node whose python3 has no ensurepip.
PY="${PYTHON:-}"
if [ -z "$PY" ] && python3 -c "import ensurepip, venv" >/dev/null 2>&1; then
  PY="python3"
fi
if [ -z "$PY" ]; then
  echo "==> system python3 can't build venvs (no ensurepip) — bootstrapping uv (no conda, no sudo)"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -f "$HOME/.local/bin/env" ] && source "$HOME/.local/bin/env"
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv python install 3.12
  PY="$(uv python find 3.12)"
fi

if [ ! -d .venv ]; then
  echo "==> creating .venv in $REPO_DIR (seed: $PY, $("$PY" --version 2>&1))"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel >/dev/null
# Mirrors scripts/serve_demo.sh — the proven install path. Unpinned requirements.txt
# (NOT the 3.14-only requirements.lock) so it runs on the node's base python3.
echo "==> installing core deps (requirements.txt)"
pip install -r requirements.txt
echo "==> installing ML extras (transformers etc — big, be patient)"
pip install -r requirements-ml.txt
echo "==> installing torch (CUDA 12.4 build)"
pip install torch --index-url https://download.pytorch.org/whl/cu124
echo "==> installing project (editable)"
pip install -e .

# --- guard: env + index must exist ------------------------------------------
missing=0
if [ ! -f .env ]; then
  echo "!! .env MISSING — copy it from your laptop:"
  echo "     scp -i ~/ssh_key_coeft .env sobhan@103.42.201.28:$REPO_DIR/"
  echo "   (or: cp .env.example .env && edit it)"
  missing=1
fi
if [ ! -d qdrant_data ] || [ -z "$(ls -A qdrant_data 2>/dev/null || true)" ]; then
  echo "!! qdrant_data/ MISSING or empty — copy the vector index from your laptop:"
  echo "     scp -i ~/ssh_key_coeft -r qdrant_data sobhan@103.42.201.28:$REPO_DIR/"
  missing=1
fi

# --- frontend build (optional — only if node is present) --------------------
if command -v npm >/dev/null 2>&1; then
  echo "==> building frontend (npm ci && npm run build)"
  ( cd frontend && npm ci && npm run build )
else
  echo "== npm not found — skipping frontend build. API will run headless (JSON only)."
  echo "   Install node + rerun, or just hit the /query API directly."
fi

if [ "$missing" -eq 1 ]; then
  echo ""
  echo "==> Setup incomplete: supply the missing file(s) above, then run:"
  echo "     bash scripts/deploy.sh"
  exit 1
fi

echo ""
echo "==> Bootstrap complete. Start it with:"
echo "     bash scripts/deploy.sh          # pull + build + (re)start"
echo "   or install the systemd unit (see deploy/gst-rag.service)."
