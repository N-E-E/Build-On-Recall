#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT="$(dirname "${ROOT}")"
NAME="$(basename "${ROOT}")"
OUTPUT="${1:-${PARENT}/jit-memory-portable.tar.gz}"

tar \
  --exclude="${NAME}/.env" \
  --exclude="${NAME}/runs" \
  --exclude="${NAME}/*/__pycache__" \
  --exclude="${NAME}/*/*/__pycache__" \
  --exclude="${NAME}/*/*/*/__pycache__" \
  --exclude="${NAME}/.git" \
  --exclude="${NAME}/benchmark/*/.git" \
  --exclude="${NAME}/benchmark/*/.DS_Store" \
  -C "${PARENT}" \
  -czf "${OUTPUT}" \
  "${NAME}"

echo "Portable archive written to: ${OUTPUT}"
echo "Excluded: .env, runs, caches, and Git metadata."
