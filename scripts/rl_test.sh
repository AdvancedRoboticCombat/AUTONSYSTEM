#!/usr/bin/env bash
# Solo RL policy & simple-pursuit test runner (no enemy robot needed).
#
# Tests either:
#   --mode simple   Dead-simple proportional pursuit controller (zero NN) to
#                   verify camera homography, y_down, IMU/gyro signs & drive
#                   wiring before trusting the RL policy.
#   --mode rl       Real ROS 2 saw_policy_node (default checkpoint from
#                   saw_policy.yaml: ppo_models/saw_v11_run1/SAW_latest.pt)
#                   against a virtual phantom target (weapon output ALWAYS
#                   locked off, SafetyShield max_throttle/max_turn capped).
#
# Dry-run examples (zero hardware, isolated ROS_DOMAIN_ID=89):
#   scripts/rl_test.sh --dry --mode simple --pattern static --seconds 8
#   scripts/rl_test.sh --dry --mode rl --pattern orbit --seconds 10
#   scripts/rl_test.sh --dry --mode simple --pattern waypoints --floor 24x24 --seconds 15
#
# Real-floor examples (with scripts/all.sh -real --no-policy already running):
#   scripts/rl_test.sh --mode simple --floor 20x20 --drive-scale 0.25 --pattern static --seconds 15
#   scripts/rl_test.sh --mode rl --floor 20x20 --drive-scale 0.30 --pattern orbit --seconds 20
#   scripts/rl_test.sh --mode rl --checkpoint ppo_models/saw_v11_run1/SAW_latest.pt --drive-scale 0.3
#
# Pass --help for all options from scripts/tools/rl_solo_test.py.
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

DRY=0
MODE="rl"
SHOW_HELP=0
PREV=""
for arg in "$@"; do
    case "$arg" in
        --dry) DRY=1 ;;
        -h|--help) SHOW_HELP=1 ;;
    esac
    if [[ "$PREV" == "--mode" ]]; then
        MODE="$arg"
    fi
    PREV="$arg"
done

if [[ $SHOW_HELP == 1 ]]; then
    sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    echo
    exec python -u "$ROOT/scripts/tools/rl_solo_test.py" --help
fi

if [[ "$MODE" == "rl" ]]; then
    need_build
fi

if [[ $DRY == 1 ]]; then
    export ROS_DOMAIN_ID="${RL_TEST_DOMAIN_ID:-89}"
    export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    export DODGE_DEVICE="${DODGE_DEVICE:-cpu}"
fi

mkdir -p "$ROOT/logs"
export NEMESIS_LOG_DIR="${NEMESIS_LOG_DIR:-$ROOT/logs}"
exec python -u "$ROOT/scripts/tools/rl_solo_test.py" "$@"
