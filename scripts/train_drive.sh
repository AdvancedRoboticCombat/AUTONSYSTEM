#!/usr/bin/env bash
# Train a drive-only RL policy (DriveEnv: 2-action driving against 100%
# horizontal spinners with virtual human co-driver reward shaping + self-play).
#
# Usage:
#   scripts/train_drive.sh                                  # train drive_v1/DRIVE
#   scripts/train_drive.sh --updates 2000                   # run for 2000 PPO updates
#   scripts/train_drive.sh --name drive_v2/DRIVE            # custom checkpoint prefix
#   scripts/train_drive.sh --resume auton_training/ppo_models/drive_v1/DRIVE_latest.pt
#   scripts/train_drive.sh --n-envs 8192 --compile          # forward any train_ppo.py flags
set -eo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1

NAME="drive_v1/DRIVE"
UPDATES=""
RESUME=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)
            [[ $# -ge 2 ]] || { echo "ERROR: --name requires an argument" >&2; exit 1; }
            NAME="$2"; shift 2 ;;
        --updates)
            [[ $# -ge 2 ]] || { echo "ERROR: --updates requires an argument" >&2; exit 1; }
            UPDATES="$2"; shift 2 ;;
        --resume)
            [[ $# -ge 2 ]] || { echo "ERROR: --resume requires an argument" >&2; exit 1; }
            RESUME="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *)
            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY=("$ROOT/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
    PY=(uv run --project "$ROOT/auton_training" python)
else
    PY=(python3)
fi

CMD=(
    "${PY[@]}" "$ROOT/auton_training/train_ppo.py"
    --rules drive
    --p-range 0.3 1.0
    --traves-share 0.25
    --selfplay-frac 0.20
    --epochs 2
    --target-kl 0.02
    --lr 1e-4
    --save-every 25
)

if [[ -n "$RESUME" ]]; then
    CMD+=(--resume "$RESUME")
    if [[ "$NAME" != "drive_v1/DRIVE" ]]; then
        CMD+=(--name "$NAME")
    fi
else
    CMD+=(--name "$NAME")
fi

if [[ -n "$UPDATES" ]]; then
    CMD+=(--updates "$UPDATES")
fi

CMD+=("${EXTRA_ARGS[@]}")

echo ">>> Running: ${CMD[*]}"
cd "$ROOT/auton_training"
exec "${CMD[@]}"
