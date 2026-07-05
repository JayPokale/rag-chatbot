#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# data-download.sh — Download data/ from a GitHub Release asset
#
# Use this on the server after `git pull` to fetch the data corpus.
#
# Prerequisites: curl (usually pre-installed)
#   Optional: gh CLI for private repos
#
# Usage:
#   ./scripts/data-download.sh              # downloads release "data-v1"
#   ./scripts/data-download.sh data-v2      # custom tag name
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

TAG="${1:-data-v1}"
REPO="JayPokale/rag-chatbot"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARBALL="$REPO_ROOT/data.tar.gz"

echo "📥 Downloading data.tar.gz from release '$TAG' ..."

if command -v gh &>/dev/null; then
  # Use gh CLI (works for both public and private repos)
  gh release download "$TAG" \
    --repo "$REPO" \
    --pattern "data.tar.gz" \
    --dir "$REPO_ROOT" \
    --clobber
else
  # Fallback: direct curl download (public repos only)
  URL="https://github.com/$REPO/releases/download/$TAG/data.tar.gz"
  curl -L --fail -o "$TARBALL" "$URL"
fi

echo "📦 Extracting data/ ..."
tar -xzf "$TARBALL" -C "$REPO_ROOT"

rm -f "$TARBALL"

echo "✅ Done! data/ directory is ready."
echo "   Files: $(find "$REPO_ROOT/data" -type f | wc -l)"
echo "   Size:  $(du -sh "$REPO_ROOT/data" | cut -f1)"
