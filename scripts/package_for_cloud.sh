#!/usr/bin/env bash
# Package repo source + generated v1 dataset into a compact tarball for Colab H100 upload.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT="${1:-${REPO_DIR}/gemma_decide_h100_bundle.tar.gz}"
cd "${REPO_DIR}"
echo "Packaging gemma-decide repo + data/generated/gemma_decide_v1.jsonl + images -> $OUT"

tar -czf "$OUT" \
  pyproject.toml \
  README.md \
  src \
  scripts \
  tests \
  data/generated/gemma_decide_v1.jsonl \
  data/generated/images

ls -lh "$OUT"
