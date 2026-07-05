#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# data-upload.sh — Pack data/ into a tarball and upload as a GitHub Release asset
#
# Prerequisites: Install GitHub CLI → https://cli.github.com
#   sudo apt install gh   OR   brew install gh
#   gh auth login
#
# Usage:
#   ./scripts/data-upload.sh              # creates/updates release "data-v1"
#   ./scripts/data-upload.sh data-v2      # custom tag name
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

TAG="${1:-data-v1}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARBALL="$REPO_ROOT/data.tar.gz"

echo "📦 Compressing data/ → data.tar.gz ..."
tar -czf "$TARBALL" -C "$REPO_ROOT" data/

SIZE=$(du -sh "$TARBALL" | cut -f1)
echo "   Archive size: $SIZE"

# Ensure gh is available
if ! command -v gh &>/dev/null; then
  echo "❌ GitHub CLI (gh) is not installed."
  echo "   Install: sudo apt install gh  OR  brew install gh"
  echo "   Then:    gh auth login"
  echo ""
  echo "   Alternatively, upload manually:"
  echo "   1. Go to https://github.com/JayPokale/rag-chatbot/releases/new"
  echo "   2. Create tag: $TAG"
  echo "   3. Attach file: $TARBALL"
  exit 1
fi

# Delete old release if it exists (to update the asset)
if gh release view "$TAG" --repo JayPokale/rag-chatbot &>/dev/null; then
  echo "🗑️  Deleting existing release '$TAG' ..."
  gh release delete "$TAG" --repo JayPokale/rag-chatbot --yes --cleanup-tag
fi

echo "🚀 Creating release '$TAG' and uploading data.tar.gz ..."
gh release create "$TAG" "$TARBALL" \
  --repo JayPokale/rag-chatbot \
  --title "Data corpus ($TAG)" \
  --notes "Auto-generated data archive. Download with: ./scripts/data-download.sh $TAG"

# Clean up local tarball
rm -f "$TARBALL"

echo "✅ Done! Release '$TAG' created with data.tar.gz"
echo "   On the server, run: ./scripts/data-download.sh $TAG"
