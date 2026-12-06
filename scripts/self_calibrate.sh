#!/usr/bin/env bash
# Center-of-BattleBox self-calibration for Nemesis.
# Assumes Nemesis starts in the middle facing the RIGHT side of the camera picture
# (arena -x = 180 deg CCW from +x). Override with `--facing <deg_or_dir>` if needed.
#
#   scripts/self_calibrate.sh                 # default: --facing 180
#   scripts/self_calibrate.sh --dry-run
#   scripts/self_calibrate.sh --no-drive-test
#   scripts/self_calibrate.sh --facing +x --throttle 0.30
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

HAS_FACING=0
for arg in "$@"; do
    case "$arg" in
        --facing|--facing=*) HAS_FACING=1 ;;
    esac
done

if [[ $HAS_FACING == 1 ]]; then
    exec python SIM2REAL/self_calibrate.py "$@"
else
    exec python SIM2REAL/self_calibrate.py --facing 180 "$@"
fi
