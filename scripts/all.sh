#!/usr/bin/env bash
# Launch the whole robot stack at once:
#   - ROS autonomy nodes (policy engine, channel mux, radio reader, IMU
#     receiver, PPM output)                      -> background, logged to logs/
#   - camera setup window, then the dashboard (vision backend + web UI)
#
# Safety defaults:
#   - Drive only: human controls all weapon functions (CH3 locked stopped).
#   - Always starts in MANUAL override: press OVERRIDE in the dashboard to
#     hand drive control to the autonomous policy.
#   - Requires -real to arm live PPM output to the transmitter.
#
#   scripts/all.sh                 safe dry run (NO PPM sent to the transmitter)
#   scripts/all.sh -real           LIVE ROBOT: send drive-only PPM to transmitter
#   scripts/all.sh --no-policy     everything except the policy (dry run)
#   scripts/all.sh --no-ppm        nothing is sent to the transmitter
#   scripts/all.sh --checkpoint ppo_models/my_run/SAW_upd100.pt
#                                  another saw policy (path from auton_training/)
#   scripts/all.sh --no-imu  --no-radio  --plotter
#
# The policy's settings (arena, robot sizes, opponent card) are in
# nemesis_policy_engine/config/saw_policy.yaml.
#
# Ctrl-C (or closing the dashboard) stops everything.
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
need_build
build_frontend_if_stale

REAL=0
IMU=1
launch_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -real|--real)    REAL=1 ;;
        --manual)        ;;  # always enabled unconditionally; kept as harmless flag
        --no-policy)     launch_args+=(policy:=false) ;;
        --no-ppm)        launch_args+=(ppm:=false) ;;
        --weapon)        launch_args+=(weapon:=true) ;;
        --checkpoint)    [[ $# -ge 2 ]] || die "--checkpoint needs a path"; launch_args+=("checkpoint:=$2"); shift ;;
        --imu)           IMU=1 ;;
        --no-imu)        IMU=0 ;;
        --no-radio)      launch_args+=(radio:=false) ;;
        --plotter)       launch_args+=(plotter:=true) ;;
        -h|--help)       sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)               die "Unknown option: $1 (see --help)" ;;
    esac
    shift
done

if [[ $IMU == 1 ]]; then
    launch_args+=(imu:=true)
else
    launch_args+=(imu:=false)
fi

if [[ $REAL == 1 ]]; then
    launch_args+=(real:=true)
    echo ">>> LIVE ROBOT MODE (-real): drive-only PPM commands WILL be sent to the transmitter."
else
    launch_args+=(real:=false)
    echo ">>> SAFE MODE (no -real): PPM output disabled. Pass -real to send commands to the robot."
fi

export NEMESIS_START_MANUAL=1
echo ">>> Starting in MANUAL override (autonomy is NEVER on at startup)."
echo ">>> Press OVERRIDE in the dashboard to go autonomous."

LOG="logs/autonomy_$(date +%Y%m%d_%H%M%S).log"
run_in_background "$LOG" ros2 launch nemesis_gazebo nemesis.launch.py "${launch_args[@]}"
AUTONOMY_PID=$BG_PID
trap 'stop_background "$AUTONOMY_PID"' EXIT
trap 'exit 130' INT TERM
echo ">>> Autonomy nodes starting (log: $LOG)"

cd nemesis_dashboard
python camera_setup.py

