#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# data-download.sh — Download data/ from a GitHub Release asset
#
# Use this on the server after `git pull` to fetch the data corpus.
#
# Authentication (required for PRIVATE repos — pick one):
#   Option A: Install gh CLI  →  sudo apt install gh && gh auth login
#   Option B: Export a token  →  export GITHUB_TOKEN="ghp_xxxx..."
#             Create one at https://github.com/settings/tokens
#             with "repo" scope (or fine-grained with Contents read).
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
  # ── Method 1: gh CLI (best — handles auth automatically) ──
  rm -f "$TARBALL"
  gh release download "$TAG" \
    --repo "$REPO" \
    --pattern "data.tar.gz" \
    --dir "$REPO_ROOT"

elif [ -n "${GITHUB_TOKEN:-}" ]; then
  # ── Method 2: curl + GitHub API with token (for private repos) ──
  echo "   Using GITHUB_TOKEN for authentication..."

  # Step 1: Get the asset download URL from the API
  ASSET_URL=$(curl -sL \
    -H "Authorization: Bearer $GITHUB_TOKEN" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$REPO/releases/tags/$TAG" \
    | grep -o '"url": *"https://api.github.com/repos/[^"]*assets/[0-9]*"' \
    | head -1 \
    | grep -o 'https://[^"]*')

  if [ -z "$ASSET_URL" ]; then
    echo "❌ Could not find release '$TAG' or asset 'data.tar.gz'."
    echo "   Make sure you've run: ./scripts/data-upload.sh $TAG"
    exit 1
  fi

  # Step 2: Download the actual binary asset
  curl -L --fail \
    -H "Authorization: Bearer $GITHUB_TOKEN" \
    -H "Accept: application/octet-stream" \
    -o "$TARBALL" \
    "$ASSET_URL"

else
  # ── Method 3: Unauthenticated curl (public repos only) ──
  URL="https://github.com/$REPO/releases/download/$TAG/data.tar.gz"
  HTTP_CODE=$(curl -sL --fail -o "$TARBALL" -w "%{http_code}" "$URL" 2>/dev/null || true)

  if [ "${HTTP_CODE:-0}" != "200" ] || [ ! -s "$TARBALL" ]; then
    rm -f "$TARBALL"
    echo ""
    echo "❌ Download failed (HTTP $HTTP_CODE). This repo appears to be PRIVATE."
    echo ""
    echo "   Fix: provide authentication using ONE of these methods:"
    echo ""
    echo "   Option A — Install GitHub CLI:"
    echo "     sudo apt install gh"
    echo "     gh auth login"
    echo "     ./scripts/data-download.sh $TAG"
    echo ""
    echo "   Option B — Use a Personal Access Token:"
    echo "     1. Go to: https://github.com/settings/tokens"
    echo "     2. Create token with 'repo' scope"
    echo "     3. Run:   GITHUB_TOKEN=ghp_xxxx ./scripts/data-download.sh $TAG"
    echo ""
    exit 1
  fi
fi

echo "📦 Extracting data/ ..."
tar -xzf "$TARBALL" -C "$REPO_ROOT"

rm -f "$TARBALL"

echo "✅ Done! data/ directory is ready."
echo "   Files: $(find "$REPO_ROOT/data" -type f | wc -l)"
echo "   Size:  $(du -sh "$REPO_ROOT/data" | cut -f1)"
