#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${1:-$ROOT/VISION/dataset/dec04_clean}"
PORT="${PORT:-8765}"

exec python3 "$ROOT/VISION/review_gallery.py" \
  --dataset "$DATASET" \
  --host 127.0.0.1 \
  --port "$PORT"
