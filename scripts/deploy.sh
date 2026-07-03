#!/usr/bin/env bash
# Pull the latest code and (re)start the app. Run this on the SERVER after every
# push, or let cron/systemd-timer run it for you (see deploy notes at the bottom).
#
#   bash scripts/deploy.sh
#
# What it does:
#   1. git pull --ff-only         (code only — .env / qdrant_data are untouched)
#   2. reinstall deps IFF requirements changed
#   3. rebuild frontend IFF frontend/ changed
#   4. restart uvicorn (systemd if available, else a managed nohup process)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PORT="${GST_PORT:-8000}"
PIDFILE="$REPO_DIR/.uvicorn.pid"

before="$(git rev-parse HEAD)"
echo "==> git pull --ff-only"
git pull --ff-only
after="$(git rev-parse HEAD)"

if [ "$before" = "$after" ]; then
  echo "==> already up to date ($after) — restarting anyway to pick up any local changes"
else
  echo "==> updated $before -> $after"
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# --- reinstall deps only if the lock/pyproject changed ----------------------
if git diff --name-only "$before" "$after" | grep -qE 'requirements\.lock|requirements-ml\.txt|pyproject\.toml'; then
  echo "==> dependencies changed — reinstalling"
  pip install -r requirements.lock && pip install -e .
fi

# --- rebuild frontend only if it changed ------------------------------------
if command -v npm >/dev/null 2>&1 && git diff --name-only "$before" "$after" | grep -q '^frontend/'; then
  echo "==> frontend changed — rebuilding"
  ( cd frontend && npm ci && npm run build )
fi

# --- restart --------------------------------------------------------------
# Prefer systemd if the unit is installed (survives logout, auto-restarts).
if systemctl --user status gst-rag >/dev/null 2>&1; then
  echo "==> restarting via systemd (user unit)"
  systemctl --user restart gst-rag
elif systemctl status gst-rag >/dev/null 2>&1; then
  echo "==> restarting via systemd (system unit)"
  sudo systemctl restart gst-rag
else
  # Fallback: managed background process. Single-writer Qdrant => kill old first.
  echo "==> restarting uvicorn (nohup fallback) on :$PORT"
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")" && sleep 2
  fi
  pkill -f "uvicorn gst_rag.api.main:app" 2>/dev/null || true
  sleep 1
  nohup uvicorn gst_rag.api.main:app --host 0.0.0.0 --port "$PORT" \
      > "$REPO_DIR/uvicorn_gst.log" 2>&1 &
  echo $! > "$PIDFILE"
  sleep 3
  if kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "==> uvicorn up (pid $(cat "$PIDFILE")). tail -f uvicorn_gst.log for logs."
  else
    echo "!! uvicorn died on boot — last log lines:"; tail -20 "$REPO_DIR/uvicorn_gst.log"; exit 1
  fi
fi

# --- health check ----------------------------------------------------------
sleep 2
if command -v curl >/dev/null 2>&1; then
  echo "==> health:"
  curl -fsS "http://127.0.0.1:$PORT/health" && echo "" || echo "(no /health yet — check uvicorn_gst.log)"
fi
echo "==> deploy done."
