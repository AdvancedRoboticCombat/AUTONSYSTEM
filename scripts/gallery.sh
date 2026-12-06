#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/arc-lab-pc/ZAC_AUTON"
DATASET="${1:-$ROOT/ZACVISIONQUEST/dataset/dec04_clean}"
PORT="${PORT:-8765}"

exec python3 "$ROOT/ZACVISIONQUEST/review_gallery.py" \
  --dataset "$DATASET" \
  --host 127.0.0.1 \
  --port "$PORT"
