#!/usr/bin/env bash
# All-in-RAM launcher for a host whose $HOME disk is FULL.
#
# Builds the venv + HF model cache + pip temp entirely in /dev/shm (RAM), then
# hands off to serve_demo.sh for the uvicorn + cloudflared tunnel. Nothing is
# written to $HOME (which is 100% full), so no "No space left on device".
#
# EVERYTHING IN /dev/shm IS EPHEMERAL: when the Slurm job ends the RAM is wiped
# and the next run rebuilds the venv (~5 min) + re-downloads ~9.4GB of weights
# (~few min). To avoid the re-download, free ~12GB in $HOME and point HF_HOME
# there instead (see the note at the bottom).
#
#   srun --partition=gpu-a100 --gres=gpu:1 --cpus-per-task=8 --mem=128G --time=03:00:00 --pty bash
#   export APP_USERNAME=admin APP_PASSWORD=yourpass
#   bash scripts/serve_ram.sh
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$(hostname -s)" in
  *login*) echo "ERROR: on a login node. srun onto a compute node first."; exit 1 ;;
esac
echo "node: $(hostname -s)"

# --- RAM workspace (override HF_HOME before running to persist weights elsewhere) ---
export HF_HOME="${HF_HOME:-/dev/shm/hf_cache}"
export XDG_CACHE_HOME=/dev/shm/xdg
export TMPDIR=/dev/shm/piptmp UV_CACHE_DIR=/dev/shm/uvcache PIP_NO_CACHE_DIR=1
mkdir -p "$HF_HOME" "$TMPDIR" "$UV_CACHE_DIR"

# --- uv on PATH (installed at ~/.local/bin; the box's python3 has no ensurepip) ---
[ -f "$HOME/.local/bin/env" ] && source "$HOME/.local/bin/env"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || { echo "uv not found — install it: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

# --- venv in RAM (rebuild only if this session doesn't have it yet) ---
if [ ! -x /dev/shm/venv/bin/python ]; then
  echo "==> building RAM venv (uv, python 3.12) — first run of this session, be patient ..."
  uv venv --python 3.12 /dev/shm/venv
  source /dev/shm/venv/bin/activate
  uv pip install -r requirements.txt
  uv pip install -r requirements-ml.txt
  uv pip install torch --index-url https://download.pytorch.org/whl/cu124
else
  echo "==> reusing RAM venv"
  source /dev/shm/venv/bin/activate
fi

# --- hand off to the serving script: copies index to RAM, starts uvicorn + tunnel ---
# serve_demo finds /dev/shm/venv, keeps our HF_HOME, and serves gst.jaypokale.me.
exec bash scripts/serve_demo.sh
